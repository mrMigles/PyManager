"""Lifecycle and reconciliation shared by the two control surfaces."""
import asyncio
import json
import logging
import re
import secrets
import shutil
import sqlite3
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .accounts import Accounts, Problem
from .engine import PG_ALIAS, Engine, check_staged, network, parse_git, validate, validate_settings
from .sources import download_github, extract_github

KEEP_REVISIONS = 5
# Variable names an app reads, as the 1.x bot detected them in source.
ENV_PATTERNS = [re.compile(p) for p in (
    r"(?:getenv|environ\.get)\(\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]",
    r"environ\[\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s*\]",
    r"process\.env\.([A-Za-z_][A-Za-z0-9_]*)",
    r"process\.env\[\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s*\]")]

PIP_SPEC = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}(\[[A-Za-z0-9._,-]{1,100}\])?"
                      r"(\s*(==|>=|<=|~=|!=|<|>)\s*[A-Za-z0-9.*+!_-]{1,50}"
                      r"(\s*,\s*(==|>=|<=|~=|!=|<|>)\s*[A-Za-z0-9.*+!_-]{1,50}){0,3})?")
SECRET_NAME = re.compile(r"TOKEN|KEY|SECRET|PASS|PWD|CREDENTIAL|AUTH", re.I)

log = logging.getLogger(__name__)


def env_preview(name: str, value: str | None) -> str | None:
    """Show a value to its owner, masking names that look like secrets."""
    if value is None or not SECRET_NAME.search(name):
        return value
    return value[:2] + "•" * 6 + f" ({len(value)} chars)" if len(value) > 4 else "•" * 6


class EntryChoice(Problem):
    """Several top-level scripts could be the entry file; the caller asks which one."""

    def __init__(self, choices: list[str]):
        super().__init__("Which file starts the app? " + (", ".join(choices[:8]) if choices
                                                          else "No .py file found at the top level."))
        self.choices = choices


NOT_ENTRY = re.compile(r"(test_.*|.*_test|conftest|setup|__init__)\.py")


def pick_entry(directory: Path, previous: str | None = None, hint: str = "") -> str:
    """main.py, the previous entry, <folder or app name>.py, else the only non-test script."""
    if (directory / "main.py").is_file():
        return "main.py"
    if previous and previous != "main.py" and (directory / previous).is_file():
        return previous
    scripts = sorted(p.name for p in directory.glob("*.py") if p.is_file())
    named = [s for s in scripts if hint and s[:-3].replace("_", "-").lower() == hint.replace("_", "-").lower()]
    if named:
        return named[0]
    candidates = [s for s in scripts if not NOT_ENTRY.fullmatch(s)]
    if len(candidates) == 1:
        return candidates[0]
    raise EntryChoice(candidates or scripts)


class Service:
    """One control process per dedicated worker and SQLite database."""

    def __init__(self, accounts: Accounts, engine: Engine, domain: str = "",
                 api_host: str = "", capacity: int = 32, clock=time.time,
                 caddy_admin: str = "http://127.0.0.1:2019", caddy_listen: str = "",
                 postgres=None, fetch=download_github, api_port: int = 8080,
                 dashboard_url: str = ""):
        self.api_port = api_port
        if dashboard_url and not re.fullmatch(r"https://[a-z0-9.-]+(?::\d{1,5})?(?:/[A-Za-z0-9._~/-]*)?", dashboard_url):
            raise ValueError("DASHBOARD_URL must be an https:// URL without query or fragment")
        self.dashboard_url = dashboard_url
        self.accounts, self.engine, self.clock = accounts, engine, clock
        self.postgres, self.fetch = postgres, fetch
        self.caddy_admin, self.caddy_listen = caddy_admin.rstrip("/"), caddy_listen
        if caddy_listen and not re.fullmatch(r"127\.0\.0\.1:\d{2,5}", caddy_listen):
            raise ValueError("CADDY_LISTEN must be a loopback address such as 127.0.0.1:8081")
        self.db = accounts.db
        self.domain, self.api_host, self.capacity = domain, api_host, capacity
        for host in (domain, api_host):
            if host and not re.fullmatch(r"(?:[a-z0-9][a-z0-9-]{0,62}\.)+[a-z]{2,63}", host):
                raise ValueError("Invalid DNS name")
        if domain and (not api_host or api_host == domain or api_host.endswith("." + domain)):
            raise ValueError("Keep the API outside the app domain")
        self.lock = asyncio.Lock()
        self.last_ok = None
        self.last_routes = None
        self.last_sync = 0
        self.samples = {}
        self.history = deque(maxlen=360)
        self.failed_checks = 0

    def view(self, row) -> dict:
        """Render a cabinet entry without exposing secrets or source code."""
        spec = json.loads(row["spec"])
        url = f"https://{row['id']}.{self.domain}" if spec.get("port") and self.domain else None
        return dict(id=row["id"], name=row["name"], kind=spec["kind"], image=spec.get("image"),
                    state=row["state"], started=row["started"], tier=row["tier"], url=url,
                    entry=spec.get("entry", "main.py" if spec["kind"] == "python" else None),
                    port=spec.get("port"), env_keys=sorted(spec.get("env", {})),
                    postgres=bool(spec.get("postgres")), git=spec.get("git"), revision=spec.get("_revision"))

    def cabinet(self, uid: int) -> dict:
        """Build a tenant-only overview."""
        return dict(account=self.accounts.profile(uid, self.clock()),
                    apps=[self.view(a) for a in self.accounts.apps(uid)],
                    images=sorted(self.engine.images), egress=self.engine.egress)

    @staticmethod
    def stage_source(directory: Path, files: dict[str, str] | None) -> None:
        """Write validated UTF-8 files into a fresh revision directory."""
        if files:
            directory.mkdir(mode=0o755, parents=True)
            for name, text in files.items():
                path = directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")

    def _stage(self, directory: Path, spec: dict, archive: bytes | None) -> None:
        if archive is not None:
            extract_github(archive, spec["git"]["path"], directory)
            if spec["kind"] == "python" and "entry" not in spec:
                path = spec["git"]["path"]
                spec["entry"] = pick_entry(directory, None, path.rsplit("/", 1)[-1] if path else spec["name"])
            check_staged(directory, spec)
        else:
            self.stage_source(directory, spec.get("files"))

    def _record(self, key: str, spec: dict, note: str) -> None:
        """Remember a revision for rollback. Call inside the caller's transaction."""
        self.db.execute("INSERT INTO revisions(app_id,revision,created,entry,note) VALUES(?,?,?,?,?)",
                        (key, spec["_revision"], self.clock(), spec.get("entry"), note))

    def _prune(self, key: str) -> list[Path]:
        """Forget all but the newest revisions and the selected one; return folders to delete."""
        current = json.loads(self.db.execute("SELECT spec FROM apps WHERE id=?", (key,)).fetchone()[0])
        rows = self.db.execute("SELECT revision FROM revisions WHERE app_id=? ORDER BY created DESC, rowid DESC",
                               (key,)).fetchall()
        old = [r[0] for r in rows[KEEP_REVISIONS:] if r[0] != current.get("_revision")]
        with self.db:
            self.db.executemany("DELETE FROM revisions WHERE app_id=? AND revision=?", [(key, r) for r in old])
        return [self.engine.root / key / r for r in old]

    @staticmethod
    def _remove_dirs(paths: list[Path]) -> None:
        for path in paths:
            shutil.rmtree(path, True)

    async def create(self, uid: int, spec: dict, replace: str | None = None) -> dict:
        """Stage a revision, then switch the pointer in a single transaction."""
        validate(spec, self.engine.images)
        if spec.get("port") and not self.domain:
            raise Problem("Public URLs are disabled")
        archive = await self.fetch(spec["git"]) if "git" in spec else None
        async with self.lock:
            old = None
            if replace is not None:
                old = self.accounts.app(uid, replace)
                if old["started"] is not None or old["state"] == "stopping":
                    raise Problem("Stop the app before replacing it", 409)
            elif len(self.accounts.apps(uid)) >= self.accounts.profile(uid, self.clock())["slots"]:
                raise Problem("App limit reached", 409)
            key = replace if old is not None else secrets.token_hex(10)
            data = {k: v for k, v in spec.items() if k != "files"}
            data["_revision"] = secrets.token_hex(12)
            directory = self.engine.root / key / data["_revision"]
            try:
                if archive is not None:
                    await asyncio.to_thread(self._stage, directory, data, archive)
                else:
                    await asyncio.to_thread(self._stage, directory, data | {"files": spec.get("files")}, archive)
                if old is not None and old["state"] == "exited":
                    await self.engine.remove(key)
                with self.db:
                    if old is None:
                        cursor = self.db.execute("INSERT INTO apps(id,uid,name,spec) VALUES(?,?,?,?)",
                                                 (key, uid, spec["name"], json.dumps(data)))
                        if cursor.lastrowid >= 65536:
                            raise Problem("Network pool exhausted", 503)
                    else:
                        self.db.execute("UPDATE apps SET name=?,spec=?,state='stopped' WHERE id=? AND uid=?",
                                        (spec["name"], json.dumps(data), key, uid))
                    self._record(key, data, "git" if archive is not None else "upload")
            except Exception as exc:
                await asyncio.to_thread(shutil.rmtree, directory if old is not None else directory.parent, True)
                if isinstance(exc, sqlite3.IntegrityError):
                    raise Problem("Name already in use", 409) from exc
                raise
            if old is not None:
                await asyncio.to_thread(self._remove_dirs, self._prune(key))
            return self.view(self.accounts.app(uid, key))

    async def _switch(self, uid: int, key: str, spec: dict, directory: Path | None, note: str | None) -> dict:
        """Select another revision under the lock and restart a running app on it."""
        app = self.accounts.app(uid, key)
        running = app["started"] is not None
        if app["state"] == "stopping":
            raise Problem("App is stopping, try again", 409)
        try:
            with self.db:
                self.db.execute("UPDATE apps SET spec=? WHERE id=? AND uid=?", (json.dumps(spec), key, uid))
                if note:
                    self._record(key, spec, note)
        except Exception:
            if directory is not None:
                await asyncio.to_thread(shutil.rmtree, directory, True)
            raise
        await asyncio.to_thread(self._remove_dirs, self._prune(key))
        if running:
            await self._stop(self.accounts.app(uid, key))
            await self._start(self.accounts.app(uid, key))
        return self.view(self.accounts.app(uid, key))

    async def sync(self, uid: int, key: str) -> dict:
        """Fetch the Git app's branch again as a new revision. Runs no tenant code."""
        git = json.loads(self.accounts.app(uid, key)["spec"]).get("git")
        if not git:
            raise Problem("Not a Git application", 409)
        archive = await self.fetch(git)
        async with self.lock:
            spec = json.loads(self.accounts.app(uid, key)["spec"])
            if spec.get("git") != git:
                raise Problem("Repository settings changed, try again", 409)
            spec["_revision"] = secrets.token_hex(12)
            directory = self.engine.root / key / spec["_revision"]
            try:
                await asyncio.to_thread(self._stage, directory, spec, archive)
            except Exception:
                await asyncio.to_thread(shutil.rmtree, directory, True)
                raise
            return await self._switch(uid, key, spec, directory, "git")

    async def update_source(self, uid: int, key: str, *, files: dict[str, str] | None = None,
                            git=None, kind: str | None = None, entry: str | None = None,
                            overlay: bool = False) -> dict:
        """Stage new code as a revision, keeping name, env, port and database; restart if running.

        overlay=True writes the files over a copy of the current revision (one script edit
        keeps requirements.txt and data files). Otherwise files or git replace the project."""
        if (files is None) == (git is None):
            raise Problem("Send files or a Git repository")
        current = json.loads(self.accounts.app(uid, key)["spec"])
        if current["kind"] == "docker":
            raise Problem("Docker apps have no source; delete and create it again", 409)
        archive = None
        if git is not None:
            git = parse_git(git)
            archive = await self.fetch(git)
        async with self.lock:
            row = self.accounts.app(uid, key)
            spec = json.loads(row["spec"])
            if spec["_revision"] != current["_revision"]:
                raise Problem("The app changed meanwhile, try again", 409)
            old_dir = self.engine.root / key / spec["_revision"]
            new = {k: v for k, v in spec.items() if k not in ("git", "entry")}
            new["_revision"] = secrets.token_hex(12)
            new["kind"] = kind or spec["kind"]
            if entry or (overlay and "entry" in spec):
                new["entry"] = entry or spec["entry"]
            if new["kind"] != "python":
                new.pop("entry", None)
            if git is not None:
                new["git"] = git
                validate({k: v for k, v in new.items() if k != "_revision"}, self.engine.images, staged=True)
            else:
                # Paths and sizes are checked here; the entry file is checked once staged.
                validate({k: v for k, v in new.items() if k != "_revision"} | {"files": files},
                         self.engine.images, staged=True)
            directory = self.engine.root / key / new["_revision"]

            def stage():
                if overlay:
                    if old_dir.is_dir():
                        shutil.copytree(old_dir, directory, symlinks=True)
                    else:
                        directory.mkdir(mode=0o755, parents=True)
                    for name, text in files.items():
                        path = directory / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(text, encoding="utf-8")
                    check_staged(directory, new)
                else:
                    if archive is not None:
                        extract_github(archive, git["path"], directory)
                    else:
                        self.stage_source(directory, files)
                    if new["kind"] == "python" and "entry" not in new:
                        hint = git["path"].rstrip("/").rsplit("/", 1)[-1] if git and git["path"] else spec["name"]
                        new["entry"] = pick_entry(directory, spec.get("entry"), hint)
                    check_staged(directory, new)

            try:
                await asyncio.to_thread(stage)
            except Exception:
                await asyncio.to_thread(shutil.rmtree, directory, True)
                raise
            note = "git" if git is not None else ("edit" if overlay else "upload")
            return await self._switch(uid, key, new, directory, note)

    async def add_packages(self, uid: int, key: str, packages: list[str]) -> dict:
        """Append pip requirements as a new revision; the app installs them on its next start."""
        if (not isinstance(packages, list) or not 1 <= len(packages) <= 32
                or not all(isinstance(p, str) and PIP_SPEC.fullmatch(p) for p in packages)):
            raise Problem("Expected package names such as requests==2.32.3 or yt-dlp[default]")
        app = self.accounts.app(uid, key)
        spec = json.loads(app["spec"])
        if spec["kind"] != "python":
            raise Problem("Pip packages apply to Python apps", 409)
        path = self.engine.root / key / spec["_revision"] / "requirements.txt"
        text = await asyncio.to_thread(lambda: path.read_text(encoding="utf-8") if path.is_file() else "")
        have = {re.split(r"[\[<>=!~ ;]", line.strip(), maxsplit=1)[0].lower() for line in text.splitlines()}
        lines = [line for line in text.splitlines() if line.strip()]
        for package in packages:
            name = re.split(r"[\[<>=!~ ;]", package, maxsplit=1)[0].lower()
            if name in have:
                lines = [line for line in lines
                         if re.split(r"[\[<>=!~ ;]", line.strip(), maxsplit=1)[0].lower() != name]
            lines.append(package)
        return await self.update_source(uid, key, files={"requirements.txt": "\n".join(lines) + "\n"},
                                        overlay=True)

    def revisions(self, uid: int, key: str) -> list[dict]:
        """List stored revisions, newest first."""
        current = json.loads(self.accounts.app(uid, key)["spec"]).get("_revision")
        return [dict(revision=r["revision"], created=r["created"], entry=r["entry"], note=r["note"],
                     current=r["revision"] == current)
                for r in self.db.execute("SELECT * FROM revisions WHERE app_id=? ORDER BY created DESC, rowid DESC",
                                         (key,))]

    async def rollback(self, uid: int, key: str, revision) -> dict:
        """Select a stored revision; data in /app is kept."""
        if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{24}", revision):
            raise Problem("Unknown revision", 404)
        async with self.lock:
            spec = json.loads(self.accounts.app(uid, key)["spec"])
            row = self.db.execute("SELECT * FROM revisions WHERE app_id=? AND revision=?", (key, revision)).fetchone()
            if not row or spec.get("kind") == "docker" or not (self.engine.root / key / revision).is_dir():
                raise Problem("Unknown revision", 404)
            spec["_revision"] = revision
            if spec["kind"] == "python" and row["entry"]:
                spec["entry"] = row["entry"]
            with self.db:
                self.db.execute("UPDATE revisions SET created=? WHERE app_id=? AND revision=?",
                                (self.clock(), key, revision))
            return await self._switch(uid, key, spec, None, None)

    async def configure(self, uid: int, key: str, changes: dict) -> dict:
        """Patch only selected settings without returning stored values."""
        if (not isinstance(changes, dict) or not changes
                or changes.keys() - {"env", "port", "name", "postgres", "git"}):
            raise Problem("Expected environment, name, port, postgres or git")
        async with self.lock:
            row = self.accounts.app(uid, key)
            if row["started"] is not None or row["state"] == "stopping":
                raise Problem("Stop the app before changing settings", 409)
            spec = json.loads(row["spec"])
            updates = changes.get("env", {})
            if not isinstance(updates, dict):
                raise Problem("Expected a map of environment variables")
            env = spec.setdefault("env", {})
            for var, value in updates.items():
                if value is None:
                    env.pop(var, None)
                else:
                    env[var] = value
            if "port" in changes:
                if changes["port"] is not None and not self.domain:
                    raise Problem("Public URLs are disabled")
                spec["port"] = changes["port"]
            if "postgres" in changes:
                if type(changes["postgres"]) is not bool:
                    raise Problem("Expected postgres true or false")
                if changes["postgres"] and self.postgres is None:
                    raise Problem("PostgreSQL is not configured on this worker", 503)
                spec["postgres"] = changes["postgres"]
            if "git" in changes:
                if "git" not in spec:
                    raise Problem("Not a Git application", 409)
                spec["git"] = parse_git(changes["git"])
            spec["name"] = changes.get("name", spec["name"])
            validate_settings(spec)
            try:
                with self.db:
                    self.db.execute("UPDATE apps SET name=?, spec=? WHERE uid=? AND id=?",
                                    (spec["name"], json.dumps(spec), uid, key))
            except sqlite3.IntegrityError as exc:
                raise Problem("Name already in use", 409) from exc
            return self.view(self.accounts.app(uid, key))

    async def _database(self, key: str) -> dict:
        """Return PG_* variables for the app, provisioning its database on first use."""
        if self.postgres is None:
            raise Problem("PostgreSQL is not configured on this worker", 503)
        row = self.db.execute("SELECT * FROM databases WHERE app_id=?", (key,)).fetchone()
        if row is None:
            try:
                creds = await asyncio.to_thread(self.postgres.provision, key)
            except Exception as exc:
                log.exception("Provisioning failed for %s", key)
                raise Problem("Database provisioning failed", 503) from exc
            with self.db:
                self.db.execute("INSERT INTO databases(app_id,db_name,username,password,owned) VALUES(?,?,?,?,1)",
                                (key, creds["db_name"], creds["username"], creds["password"]))
            row = self.db.execute("SELECT * FROM databases WHERE app_id=?", (key,)).fetchone()
        return dict(PG_HOST=PG_ALIAS, PG_PORT="5432", PG_DATABASE=row["db_name"],
                    PG_USERNAME=row["username"], PG_PASSWORD=row["password"])

    def _state(self, key, state):
        with self.db:
            self.db.execute("UPDATE apps SET state=? WHERE id=?", (state, key))

    async def _stop(self, app, state="stopped"):
        self._state(app["id"], "stopping")
        await self.engine.remove(app["id"])
        self.accounts.close_run(app, self.clock(), state)

    async def _start(self, app):
        uid, key = app["uid"], app["id"]
        if app["started"] is not None:
            raise Problem("Already active", 409)
        profile = self.accounts.profile(uid, self.clock())
        if profile["remaining_seconds"] == 0:
            raise Problem("Daily runtime exhausted", 429)
        if key not in [a["id"] for a in self.accounts.apps(uid)[:profile["slots"]]]:
            raise Problem("Outside current plan slots", 409)
        if self.db.execute("SELECT count(*) FROM apps WHERE started IS NOT NULL").fetchone()[0] >= self.capacity:
            raise Problem("Worker at capacity", 503)
        extra = await self._database(key) if json.loads(app["spec"]).get("postgres") else None
        await self.engine.remove(key)
        with self.db:
            self.db.execute("UPDATE apps SET started=?,tier=?,state='starting' WHERE id=?",
                            (self.clock(), profile["tier"], key))
        try:
            if extra:
                await self.engine.launch(app, self.accounts.plans[profile["tier"]], extra)
            else:
                await self.engine.launch(app, self.accounts.plans[profile["tier"]])
        except Exception:
            await self._stop(self.accounts.app(uid, key), "failed")
            raise
        self._state(key, "running")

    async def logs(self, uid: int, key: str, tail: int = 60) -> str:
        """Return the tenant's own container output, newest lines last."""
        app = self.accounts.app(uid, key)
        if app["state"] not in ("running", "exited"):
            raise Problem("No live data for this app", 409)
        return await self.engine.logs(key, tail)

    async def environment(self, uid: int, key: str) -> dict[str, str | None]:
        """Stored variables plus names the current source reads (None when unset)."""
        spec = json.loads(self.accounts.app(uid, key)["spec"])
        values = dict(spec.get("env", {}))
        revision = spec.get("_revision")
        if revision:
            found = await asyncio.to_thread(self._scan_env, self.engine.root / key / revision)
            values.update({name: None for name in found if name not in values})
        return dict(sorted(values.items()))

    async def env_view(self, uid: int, key: str) -> list[dict]:
        """Variables for the Telegram and web controls; secret-looking values stay masked."""
        postgres = bool(json.loads(self.accounts.app(uid, key)["spec"]).get("postgres"))
        return [dict(name=name, set=value is not None, value=env_preview(name, value),
                     secret=bool(SECRET_NAME.search(name)),
                     auto=value is None and postgres and name.startswith("PG_"))
                for name, value in (await self.environment(uid, key)).items()]

    @staticmethod
    def _scan_env(directory: Path) -> set[str]:
        names: set[str] = set()
        if directory.is_symlink() or not directory.is_dir():
            return names
        for count, path in enumerate(directory.rglob("*")):
            if count > 5000:
                break
            if (path.suffix in (".py", ".js", ".mjs", ".cjs", ".ts") and not path.is_symlink()
                    and path.is_file() and path.stat().st_size <= 2 << 20):
                text = path.read_text(encoding="utf-8", errors="replace")
                for pattern in ENV_PATTERNS:
                    names.update(pattern.findall(text))
        return {n for n in names if not n.startswith("PYMANAGER_")}

    async def update_env(self, uid: int, key: str, updates: dict) -> tuple[dict, bool]:
        """Change variables, restarting the app when it was running. Returns (view, restarted)."""
        row = self.accounts.app(uid, key)
        was_running = row["started"] is not None or row["state"] == "queued"
        if was_running:
            await self.action(uid, key, "stop")
        app = await self.configure(uid, key, {"env": updates})
        if was_running:
            app = await self.action(uid, key, "start")
        return app, was_running

    async def action(self, uid: int, key: str, verb: str) -> dict:
        """Serialize mutations and recheck ownership inside the lock."""
        if verb in ("logs", "stats"):
            app = self.accounts.app(uid, key)
            if verb == "logs":
                return {"logs": await self.logs(uid, key)}
            if verb == "stats" and app["state"] == "running":
                return await self.engine.stats(key)
            raise Problem("No live data for this app", 409)
        async with self.lock:
            app = self.accounts.app(uid, key)
            if verb in ("stop", "restart", "delete"):
                await self._stop(app)
                app = self.accounts.app(uid, key)
            if verb == "delete":
                database = self.db.execute("SELECT * FROM databases WHERE app_id=? AND owned=1", (key,)).fetchone()
                if database and self.postgres is not None:
                    try:
                        await asyncio.to_thread(self.postgres.drop, database["db_name"], database["username"])
                    except Exception:
                        log.exception("Could not drop the database of %s", key)
                directory = self.engine.root / key
                if directory.exists():
                    await asyncio.to_thread(shutil.rmtree, directory)
                with self.db:
                    self.db.execute("DELETE FROM apps WHERE id=?", (key,))
                return {"deleted": key}
            if verb in ("start", "restart"):
                await self._start(app)
            elif verb != "stop":
                raise Problem("Unknown operation", 404)
            return self.view(self.accounts.app(uid, key))

    def _sites(self) -> list[tuple[str, str]]:
        sites = [(self.api_host, f"127.0.0.1:{self.api_port}")]
        for row in self.db.execute("SELECT * FROM apps WHERE state='running' ORDER BY slot"):
            port = json.loads(row["spec"]).get("port")
            if port:
                sites.append((f"{row['id']}.{self.domain}", f"{network(row['slot'])[2]}:{port}"))
        return sites

    def routes(self) -> str:
        """Generate a complete Caddyfile for the dedicated proxy.

        Without CADDY_LISTEN the proxy owns ports 80/443 and obtains certificates.
        With CADDY_LISTEN it is a plain-HTTP loopback router behind the host's own
        reverse proxy, which terminates TLS (see /caddy/ask)."""
        if not self.caddy_listen:
            return "\n".join(f"{host} {{\n reverse_proxy {target}\n}}" for host, target in self._sites())
        bind, _, port = self.caddy_listen.rpartition(":")
        blocks = [f"{{\n admin {urlsplit(self.caddy_admin).netloc}\n auto_https off\n}}"]
        blocks += [f"http://{host}:{port} {{\n bind {bind}\n reverse_proxy {target}\n}}"
                   for host, target in self._sites()]
        return "\n".join(blocks)

    def allows_certificate(self, name: str) -> bool:
        """Answer an on-demand TLS check: the API host or a running public app."""
        name = name.lower().rstrip(".")
        return bool(self.api_host) and (name == self.api_host or any(
            host == name for host, _ in self._sites()[1:]))

    async def _sync(self):
        if not self.api_host:
            return
        config = self.routes()
        if config == self.last_routes and self.clock() - self.last_sync < 60:
            return
        async with httpx.AsyncClient(timeout=4, trust_env=False) as client:
            result = await client.post(self.caddy_admin + "/load", content=config,
                                       headers={"Content-Type": "text/caddyfile"})
            result.raise_for_status()
        self.last_routes, self.last_sync = config, self.clock()

    async def reconcile(self) -> None:
        """Recover interrupted operations, track exits and enforce paid/free limits."""
        failed = False
        async with self.lock:
            running = await self.engine.running()
            active = self.db.execute("SELECT * FROM apps WHERE started IS NOT NULL OR state='stopping'").fetchall()
            for key in running - {row["id"] for row in active}:
                if re.fullmatch("[0-9a-f]{20}", key):
                    await self.engine.remove(key)
            for app in active:
                uid, key = app["uid"], app["id"]
                profile = self.accounts.profile(uid, self.clock())
                try:
                    if app["state"] in ("stopping", "starting"):
                        await self._stop(app, "interrupted")
                    elif key not in running:
                        self.accounts.close_run(app, self.clock(), "exited")
                    elif not self.accounts.allowed(uid):
                        await self._stop(app, "suspended")
                    elif key not in {a["id"] for a in self.accounts.apps(uid)[:profile["slots"]]}:
                        await self._stop(app, "plan_changed")
                    elif app["tier"] != profile["tier"] or profile["remaining_seconds"] == 0:
                        await self._stop(app, "plan_changed" if app["tier"] != profile["tier"] else "quota")
                except Problem:
                    failed = True
                    log.exception("Cleanup failed for %s", key)
            if self.postgres is not None:
                try:
                    await self._relink()
                except Problem:
                    failed = True
                    log.exception("PostgreSQL relink failed")
        await self._sync()
        if not failed:
            self.last_ok = self.clock()
        else:
            self.failed_checks += 1

    async def _relink(self) -> None:
        """Reattach PostgreSQL after it was recreated, for running apps that use it."""
        linked = await self.engine.linked()
        for row in self.db.execute("SELECT * FROM apps WHERE state='running'").fetchall():
            if row["id"] not in linked and json.loads(row["spec"]).get("postgres"):
                await self.engine.link_postgres(row["id"], row["slot"])

    async def start_queued(self) -> None:
        """Consume explicit migration start requests once through the normal quota checks."""
        for app in self.db.execute("SELECT * FROM apps WHERE state='queued' ORDER BY slot").fetchall():
            key, uid = app["id"], app["uid"]
            async with self.lock:
                row = self.db.execute("SELECT * FROM apps WHERE uid=? AND id=?", (uid, key)).fetchone()
                if not row or row["state"] != "queued":
                    continue
                try:
                    if not self.accounts.allowed(uid):
                        raise Problem("Account unavailable")
                    await self._start(row)
                except Problem as exc:
                    if self.accounts.app(uid, key)["state"] == "queued":
                        self._state(key, "failed")
                    log.warning("Queued launch failed for %s: %s", key, exc)

    async def watch(self) -> None:
        """Retry transient daemon and proxy failures without dropping the loop."""
        while True:
            try:
                await self.reconcile()
                await self.start_queued()
            except Exception:
                self.failed_checks += 1
                log.exception("Reconciliation failed")
            await asyncio.sleep(5)

    async def monitor(self) -> None:
        """Sample Docker independently so slow stats never delay quota enforcement."""
        limit = asyncio.Semaphore(4)

        async def sample(key):
            async with limit:
                try:
                    return key, await self.engine.stats(key)
                except Exception:
                    return key, {}

        while True:
            keys = [r[0] for r in self.db.execute("SELECT id FROM apps WHERE state='running'")]
            self.samples = dict(await asyncio.gather(*(sample(key) for key in keys)))
            self.history.append((int(self.clock()), self.samples))
            await asyncio.sleep(20)

    def metrics(self) -> str:
        """Expose worker gauges and per-app samples without tenant IDs or names."""
        values = dict(users=self.db.execute("SELECT count(*) FROM users").fetchone()[0],
                      active=self.db.execute("SELECT count(*) FROM apps WHERE started IS NOT NULL").fetchone()[0],
                      failed_checks_total=self.failed_checks,
                      capacity=self.capacity, last_success_seconds=self.last_ok or 0)
        for state, count in self.db.execute("SELECT state,count(*) FROM apps GROUP BY state"):
            values["apps_" + state] = count
        lines = [f"pymanager_{k} {v}\n" for k, v in values.items()]
        for key, sample in self.samples.items():
            for metric, value in dict(sample, sample_ok=int(bool(sample))).items():
                if value is not None:
                    lines.append(f'pymanager_app_{metric}{{app="{key}"}} {value}\n')
        return "".join(lines)
