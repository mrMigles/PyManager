"""Offline, single-owner migration from a frozen read-only legacy DATA_DIR."""
import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import string
import sys
import time
from pathlib import Path

from .accounts import Accounts, Problem, digest
from .engine import APP_UID, parse_git, validate
from .sources import copy_tree, scan_tree

PG_KEYS = {"PG_HOST", "PG_PORT", "PG_DATABASE", "PG_USERNAME", "PG_PASSWORD"}


def _check(path: Path) -> None:
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise Problem("Links and junctions are not supported")


def _read(path: Path, limit: int) -> str:
    _check(path)
    if not path.is_file():
        raise Problem("Expected a regular file in the snapshot")
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise Problem("Snapshot file exceeds the size limit")
    return raw.decode("utf-8")


def _mapping(path: Path) -> dict:
    obj = json.loads(_read(path, 8 << 20))
    if not isinstance(obj, dict):
        raise Problem("Expected a JSON object")
    return obj


def _name(sid: str) -> str:
    name = re.sub("[^a-z0-9-]+", "-", sid.lower()).strip("-")
    if not name or not name[0].isalpha():
        name = "app-" + name
    if len(name) > 32 or not re.search("[a-z0-9]", sid.lower()):
        name = name[:23] + "-" + digest(sid)[:8]
    return name


def _env(values: dict) -> dict:
    if not isinstance(values, dict) or not all(isinstance(v, str) for v in values.values()):
        raise Problem("Expected string environment variables")
    return values


class Plan:
    """Everything needed to write one app, computed without touching the destination."""

    def __init__(self, spec: dict, notes: list[str], sources: list[tuple[Path, list[str]]],
                 overlay: dict[str, str], data: tuple[Path, list[str]] | None, database: dict | None):
        self.spec, self.notes, self.sources, self.overlay = spec, notes, sources, overlay
        self.data, self.database = data, database

    def fingerprint(self) -> str:
        """Bind the import to the exact configuration and source bytes."""
        h = hashlib.sha256(json.dumps(self.spec, sort_keys=True).encode())
        for root, files in self.sources:
            for rel in files:
                h.update(rel.encode() + b"\0" + hashlib.sha256((root / rel).read_bytes()).digest())
        for rel, text in sorted(self.overlay.items()):
            h.update(rel.encode() + b"\0" + text.encode())
        return h.hexdigest()

    def files(self) -> int:
        return len({rel for _, files in self.sources for rel in files} | self.overlay.keys())

    def stage(self, revision: Path, workdir: Path) -> None:
        """Write the revision (source) and the persistent working directory (data)."""
        revision.mkdir(mode=0o755, parents=True)
        for root, files in self.sources:
            copy_tree(root, revision, files)
        for rel, text in self.overlay.items():
            (revision / rel).parent.mkdir(parents=True, exist_ok=True)
            (revision / rel).write_text(text, encoding="utf-8")
        if self.data:
            copy_tree(self.data[0], workdir, self.data[1], APP_UID)


def _convert(root: Path, sid: str, item: dict, shared: dict, extras: dict,
             packages: list, registry: dict) -> Plan:
    if (not sid or sid in (".", "..") or re.search(r"[/\\:\x00-\x1f]", sid)
            or not isinstance(item, dict) or type(item.get("autostart", False)) is not bool):
        raise Problem("Invalid legacy ID or metadata")
    kind = item.get("type", "script")
    if kind not in ("script", "project", "git"):
        raise Problem("Unknown legacy app type")
    script = kind == "script"
    directory = "scripts" if script else "apps"
    filename = sid + ".py" if script else sid
    # Rebase only the conventional layout. Never open an absolute metadata path.
    recorded = item.get("file" if script else "root_dir")
    if recorded is not None:
        if not isinstance(recorded, str):
            raise Problem("Invalid recorded path")
        parts = recorded.replace("\\", "/").rstrip("/").split("/")
        if ".." in parts or parts[-2:] != [directory, filename]:
            raise Problem("Unexpected recorded path")
    _check(root / directory)
    notes, sources, overlay, data = [], [], {}, None
    spec_git = None
    if script:
        entry = "main.py"
        overlay["main.py"] = _read(root / directory / filename, 8 << 20)
        notes.append("standalone script: only its own file is copied")
    else:
        entry = item.get("entry")
        if not isinstance(entry, str):
            raise Problem("Choose the legacy entry point first")
        entry = entry.replace("\\", "/")
        app_dir = root / directory / filename
        app_files = scan_tree(app_dir)
        source_dir, source_files = app_dir, app_files
        if kind == "git":
            git = item.get("git") if isinstance(item.get("git"), dict) else {}
            try:
                spec_git = parse_git(dict(url=f"https://github.com/{git.get('owner')}/{git.get('repo')}",
                                          branch=git.get("branch") or "", path=git.get("path") or ""))
                notes.append("Git sync enabled: " + spec_git["url"])
            except Problem:
                notes.append("Git origin unknown: imported as a plain project")
            _check(root / "gitrepos")
            clone = root / "gitrepos" / sid
            if spec_git and clone.is_dir() and not clone.is_symlink():
                tree = clone / spec_git["path"] if spec_git["path"] else clone
                if tree.is_dir():
                    source_dir, source_files = tree, scan_tree(tree)
                    notes.append("source from the Git checkout, other files kept as app data")
        sources.append((source_dir, source_files))
        if source_dir != app_dir:
            data = (app_dir, app_files)
            notes.append(f"{len(app_files)} files copied into persistent /app")
        _check(root / "mounts")
        mounted = root / "mounts" / sid
        _check(mounted)
        if mounted.exists():
            sources.append((mounted, scan_tree(mounted)))
            notes.append("mounts copied into revision")
    deps = root / "requirements.txt"
    _check(deps)
    global_reqs = _read(deps, 1 << 20) if deps.exists() else ""
    if not isinstance(packages, list) or not all(isinstance(p, str) for p in packages):
        raise Problem("Invalid legacy pip_packages")
    local = next((r / "requirements.txt" for r, files in sources if "requirements.txt" in files), None)
    local_reqs = _read(local, 1 << 20) if local else ""
    missing = [p for p in packages if p not in global_reqs.splitlines()]
    # 1.x installed an app's own requirements.txt into its own virtual environment,
    # so mixing in the shared list only adds conflicting pins (python-telegram-bot
    # 21.5 vs 21.6) and test-only wheels. Apps without one used the shared list.
    if local_reqs:
        requirements = [local_reqs]
        notes.append("own requirements.txt only; shared 1.x packages are not added")
    else:
        requirements = [s for s in (global_reqs, *missing) if s]
    if requirements:
        overlay["requirements.txt"] = "\n".join(requirements)
        notes.append("check pip dependencies and egress")
    database = registry.get(sid)
    pg_env = {}
    if database is not None:
        if (not isinstance(database, dict) or not all(
                isinstance(database.get(k), str) and database[k] for k in ("db_name", "username", "password"))):
            raise Problem("Invalid PostgreSQL registry entry")
        # Same names the legacy bot injected; the controller supplies them at runtime.
        pg_env = dict(PG_HOST="postgres", PG_PORT="5432", PG_DATABASE=database["db_name"],
                      PG_USERNAME=database["username"], PG_PASSWORD=database["password"])
        notes.append("existing PostgreSQL database attached")
    base = {**shared, **_env(extras)}
    substitutions = {**base, **pg_env}
    overrides = {}
    for key, value in _env(item.get("env", {})).items():
        template = string.Template(value)
        if set(template.get_identifiers()) - substitutions.keys():
            raise Problem("Missing environment reference; supply app-specific values")
        overrides[key] = template.safe_substitute(substitutions)
    env = {k: v for k, v in {**base, **overrides}.items() if not (pg_env and k in PG_KEYS)}
    if "PORT" in env:
        raise Problem("PORT is reserved; review private versus public routing before importing")
    spec = dict(name=_name(sid), kind="python", entry=entry, env=env)
    if database is not None:
        spec["postgres"] = True
    if spec_git:
        spec["git"] = spec_git
    validate(spec, {}, staged=True)
    if not script and not any(entry in files for _, files in sources):
        raise Problem(f"Entry file {entry} not found")
    return Plan(spec, notes, sources, overlay, data, database)


def migrate(accounts: Accounts, root: Path, uid: int, *, apply: bool = False,
            only: set[str] | None = None, include_globals: bool = False,
            extras: dict | None = None, queue: set[str] | None = None,
            autostart: bool = False, legacy_stopped: bool = False,
            registry: dict | None = None) -> list[dict]:
    """Preflight a whole batch, then commit source revisions and mappings atomically."""
    if not 0 < uid < 2**63 or not accounts.allowed(uid):
        raise Problem("Invalid or disallowed destination owner")
    if (queue or autostart) and apply and not legacy_stopped:
        raise Problem("Stop the old processes and confirm --legacy-stopped before queuing")
    _check(root)
    source, target = root.resolve(), accounts.root.resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise Problem("Legacy and SaaS directories must be separate")
    meta = _mapping(root / "meta.json")
    scripts = meta.get("scripts")
    if not isinstance(scripts, dict) or not scripts:
        raise Problem("No scripts in legacy metadata")
    ids = only or set(scripts)
    registry = registry or {}
    if (ids - scripts.keys() or (queue or set()) - ids or (extras or {}).keys() - scripts.keys()
            or registry.keys() - scripts.keys()):
        raise Problem("Unknown app selection or override")
    if meta.get("global_env") and not include_globals:
        raise Problem("Review global_env and confirm --include-global-env or remove it from the snapshot")
    shared = _env(meta.get("global_env", {}))
    db = accounts.db
    names = {r["name"] for r in accounts.apps(uid)}
    tier = accounts.tier(uid, time.time()) if accounts.user(uid) else ("full" if uid in accounts.full else "free")
    slots = accounts.plans[tier].slots
    report, pending, failures = [], [], []
    for sid in sorted(ids):
        try:
            item = scripts[sid]
            plan = _convert(root, sid, item, shared, (extras or {}).get(sid, {}),
                            meta.get("pip_packages", []), registry)
            spec = plan.spec
            fingerprint = plan.fingerprint()
            prior = db.execute("""SELECT a.*,m.fingerprint FROM legacy_imports m
                JOIN apps a ON a.id=m.app_id WHERE m.legacy_id=?""", (sid,)).fetchone()
            auto = item.get("autostart", False)
            start = sid in (queue or set()) or (autostart and auto)
            if prior:
                if prior["uid"] != uid or prior["fingerprint"] != fingerprint:
                    raise Problem("Owner or snapshot differs from previous import; no overwrite")
                key, name, status = prior["id"], prior["name"], "unchanged"
                if start and prior["state"] == "imported":
                    pending.append((sid, key, None, fingerprint, auto, True))
                    status = "queue"
            else:
                name = spec["name"]
                if name in names:
                    name = spec["name"] = name[:23] + "-" + digest(sid)[:8]
                if name in names:
                    raise Problem("Destination name collision")
                names.add(name)
                if len(names) > slots:
                    raise Problem("Plan slot limit reached; select fewer apps or increase the owner plan")
                key, status = secrets.token_hex(10), "queue" if start else "import"
                pending.append((sid, key, plan, fingerprint, auto, start))
            report.append(dict(legacy=sid, name=name, action=status, autostart=auto,
                               entry=spec["entry"], files=plan.files(), postgres=bool(plan.database),
                               git=bool(spec.get("git")), data_files=len(plan.data[1]) if plan.data else 0,
                               notes=plan.notes))
        except Problem as exc:
            failures.append(f"{json.dumps(sid)}: {exc}")
        except (OSError, UnicodeError, ValueError):
            failures.append(f"{json.dumps(sid)}: missing, unreadable or non-UTF-8 metadata")
    if failures:
        raise Problem("\n".join(failures))
    if not apply or not pending:
        return report
    created = []
    try:
        # CLI owns the worker lock. No await or partially committed app is allowed here.
        with db:
            db.execute("INSERT OR IGNORE INTO users(uid) VALUES(?)", (uid,))
            now = time.time()
            for sid, key, plan, fingerprint, auto, start in pending:
                if plan is None:
                    db.execute("UPDATE apps SET state='queued' WHERE id=? AND state='imported'", (key,))
                    continue
                folder = accounts.root / key
                folder.mkdir()
                created.append(folder)
                spec = dict(plan.spec, _revision=secrets.token_hex(12))
                plan.stage(folder / spec["_revision"], folder / "app")
                result = db.execute("INSERT INTO apps(id,uid,name,spec,state) VALUES(?,?,?,?,?)",
                                    (key, uid, spec["name"], json.dumps(spec), "queued" if start else "imported"))
                if result.lastrowid >= 65536:
                    raise Problem("Network pool exhausted")
                db.execute("INSERT INTO legacy_imports VALUES(?,?,?,?)", (sid, key, fingerprint, auto))
                db.execute("INSERT INTO revisions(app_id,revision,created,entry,note) VALUES(?,?,?,?,?)",
                           (key, spec["_revision"], now, spec.get("entry"), "import"))
                if plan.database:
                    d = plan.database
                    db.execute("INSERT INTO databases(app_id,db_name,username,password,owned) VALUES(?,?,?,?,0)",
                               (key, d["db_name"], d["username"], d["password"]))
    except BaseException:
        for folder in created:
            shutil.rmtree(folder, ignore_errors=True)
        raise
    return report


def main(argv: list[str] | None = None) -> int:
    """Preview by default. Apply only under the controller's exclusive Linux lock."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/legacy"))
    parser.add_argument("--owner", required=True, type=int, help="Legacy owner's Telegram user ID")
    parser.add_argument("--only", action="append", metavar="ID", help="Limit to these legacy IDs (repeatable)")
    parser.add_argument("--include-global-env", action="store_true")
    parser.add_argument("--app-env", type=Path, help="Optional JSON file keyed by legacy ID")
    parser.add_argument("--pg-registry", type=Path,
                        help="JSON {legacy ID: {db_name, username, password}} exported from pymanager.registry")
    parser.add_argument("--apply", action="store_true", help="Write the reviewed import")
    parser.add_argument("--queue", action="append", metavar="ID", help="Queue this ID for first launch (repeatable)")
    parser.add_argument("--running-file", type=Path, help="Capture from deploy/legacy_running.py")
    parser.add_argument("--queue-autostart", action="store_true", help="Queue legacy autostart apps")
    parser.add_argument("--legacy-stopped", action="store_true", help="Confirm old copies have stopped")
    args = parser.parse_args(argv)
    target = Path(os.getenv("DATA_DIR", "/srv/pymanager"))
    lock = accounts = None
    try:
        if (not target.is_absolute() or target.resolve().is_relative_to(args.source.resolve())
                or args.source.resolve().is_relative_to(target.resolve())):
            raise Problem("Use an absolute, separate DATA_DIR")
        full = {int(v) for v in os.getenv("FULL_ACCESS_IDS", "").split(",") if v.strip()}
        pilot = {int(v) for v in os.getenv("PILOT_IDS", "").split(",") if v.strip()}
        extras = _mapping(args.app_env) if args.app_env else {}
        registry = _mapping(args.pg_registry) if args.pg_registry else {}
        queue = set(args.queue or [])
        if args.running_file:
            captured = _mapping(args.running_file)
            running = captured.get("running")
            _check(args.source)
            fingerprint = digest(str(args.owner) + ":" + _read(args.source / "meta.json", 8 << 20))
            if (captured.get("snapshot") != fingerprint or not isinstance(running, list)
                    or not all(isinstance(s, str) for s in running)):
                raise Problem("Running list does not match the owner and snapshot; capture it again")
            queue.update(s for s in running if not args.only or s in args.only)
        if args.apply:
            if not sys.platform.startswith("linux"):
                raise Problem("Apply using the Linux worker image")
            import fcntl
            target.mkdir(parents=True, exist_ok=True)
            lock = (target / "service.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise Problem("Stop the controller before applying") from exc
        accounts = Accounts(target, full, (250, 650), pilot, preview=not args.apply)
        report = migrate(accounts, args.source, args.owner, apply=args.apply, only=set(args.only or []),
                         include_globals=args.include_global_env, extras=extras, queue=queue,
                         autostart=args.queue_autostart, legacy_stopped=args.legacy_stopped,
                         registry=registry)
        print(json.dumps({"mode": "applied" if args.apply else "preview", "owner": args.owner,
                          "apps": report}, indent=2))
        return 0
    except Problem as exc:
        print(f"Migration refused: {exc}", file=sys.stderr)
    except (OSError, sqlite3.Error, ValueError, RecursionError) as exc:
        print(f"Migration failed ({type(exc).__name__}). Check JSON, permissions and storage.", file=sys.stderr)
    finally:
        if accounts:
            accounts.db.close()
        if lock:
            lock.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
