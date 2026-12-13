"""Offline, single-owner migration from a frozen read-only legacy DATA_DIR."""
import argparse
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
from .engine import MAX_SOURCE, validate
from .service import Service

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}


def _check(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise Problem("Links and junctions are not supported")


def _read(path: Path, limit: int = MAX_SOURCE) -> str:
    _check(path)
    if not path.is_file() or path.stat().st_nlink != 1:
        raise Problem("Expected a regular, unlinked file in the snapshot")
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise Problem("Snapshot file exceeds the size limit")
    if b"\0" in raw:
        raise Problem("Binary files require manual migration")
    return raw.decode("utf-8")


def _mapping(path: Path) -> dict:
    obj = json.loads(_read(path, 8 << 20))
    if not isinstance(obj, dict):
        raise Problem("Expected a JSON object")
    return obj


def _walk(root: Path, files: dict, prefix: str = "", *, mounts: bool = False) -> None:
    _check(root)
    if not root.is_dir():
        raise Problem("Missing app directory")
    for path in root.iterdir():
        name = prefix + path.name
        _check(path)
        if len(name) > 200:
            raise Problem("Source path too long")
        if path.is_dir():
            if mounts:
                raise Problem("Expected flat mounted files")
            if path.name not in SKIP_DIRS:
                _walk(path, files, name + "/")
        elif mounts or path.suffix not in {".pyc", ".pyo"}:
            files[name] = _read(path)
            if len(files) > 128 or sum(len(s) for s in files.values()) > MAX_SOURCE:
                raise Problem("Project exceeds SaaS limits")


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


def _convert(root: Path, sid: str, item: dict, shared: dict, extras: dict,
             packages: list) -> tuple[dict, list[str]]:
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
    source = root / directory / filename
    files, notes = {}, []
    if script:
        entry = "main.py"
        files[entry] = _read(source)
        notes.append("shared scripts directory excluded")
    else:
        entry = item.get("entry")
        if not isinstance(entry, str):
            raise Problem("Choose the legacy entry point first")
        entry = entry.replace("\\", "/")
        _walk(source, files)
        _check(root / "mounts")
        mounted = root / "mounts" / sid
        _check(mounted)
        if mounted.exists():
            _walk(mounted, files, mounts=True)
            notes.append("mounts copied into revision")
        if kind == "git":
            notes.append("Git snapshot only")
    deps = root / "requirements.txt"
    _check(deps)
    global_reqs = _read(deps) if deps.exists() else ""
    if not isinstance(packages, list) or not all(isinstance(p, str) for p in packages):
        raise Problem("Invalid legacy pip_packages")
    missing = [p for p in packages if p not in global_reqs.splitlines()]
    requirements = [s for s in (global_reqs, *missing, files.get("requirements.txt")) if s]
    if requirements:
        files["requirements.txt"] = "\n".join(requirements)
        notes.append("check pip dependencies and egress")
    base = {**shared, **_env(extras)}
    overrides = {}
    for key, value in _env(item.get("env", {})).items():
        template = string.Template(value)
        if set(template.get_identifiers()) - base.keys():
            raise Problem("Missing environment reference; supply app-specific values")
        overrides[key] = template.safe_substitute(base)
    env = {**base, **overrides}
    if "PORT" in env:
        raise Problem("PORT is reserved; review private versus public routing before importing")
    spec = dict(name=_name(sid), kind="python", entry=entry, files=files, env=env)
    validate(spec, {})
    return spec, notes


def migrate(accounts: Accounts, root: Path, uid: int, *, apply: bool = False,
            only: set[str] | None = None, include_globals: bool = False,
            extras: dict | None = None, queue: set[str] | None = None,
            autostart: bool = False, legacy_stopped: bool = False) -> list[dict]:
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
    if ids - scripts.keys() or (queue or set()) - ids or (extras or {}).keys() - scripts.keys():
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
            spec, notes = _convert(root, sid, item, shared, (extras or {}).get(sid, {}),
                                   meta.get("pip_packages", []))
            fingerprint = digest(json.dumps(spec, sort_keys=True))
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
                pending.append((sid, key, spec, fingerprint, auto, start))
            report.append(dict(legacy=sid, name=name, action=status, autostart=auto,
                               entry=spec["entry"], files=len(spec["files"]), notes=notes))
        except Problem as exc:
            failures.append(f"{json.dumps(sid)}: {exc}")
        except (OSError, UnicodeError, ValueError):
            failures.append(f"{json.dumps(sid)}: missing, unreadable or non-UTF-8 source")
    if failures:
        raise Problem("\n".join(failures))
    if not apply or not pending:
        return report
    created = []
    try:
        # CLI owns the worker lock. No await or partially committed app is allowed here.
        with db:
            db.execute("INSERT OR IGNORE INTO users(uid) VALUES(?)", (uid,))
            for sid, key, spec, fingerprint, auto, start in pending:
                if spec is None:
                    db.execute("UPDATE apps SET state='queued' WHERE id=? AND state='imported'", (key,))
                    continue
                folder = accounts.root / key
                folder.mkdir()
                created.append(folder)
                revision = secrets.token_hex(12)
                Service.stage_source(folder / revision, spec.pop("files"))
                spec["_revision"] = revision
                result = db.execute("INSERT INTO apps(id,uid,name,spec,state) VALUES(?,?,?,?,?)",
                                    (key, uid, spec["name"], json.dumps(spec), "queued" if start else "imported"))
                if result.lastrowid >= 65536:
                    raise Problem("Network pool exhausted")
                db.execute("INSERT INTO legacy_imports VALUES(?,?,?,?)", (sid, key, fingerprint, auto))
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
                raise Problem("Stop the SaaS controller before applying") from exc
        accounts = Accounts(target, full, (250, 650), pilot, preview=not args.apply)
        report = migrate(accounts, args.source, args.owner, apply=args.apply, only=set(args.only or []),
                         include_globals=args.include_global_env, extras=extras, queue=queue,
                         autostart=args.queue_autostart, legacy_stopped=args.legacy_stopped)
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
