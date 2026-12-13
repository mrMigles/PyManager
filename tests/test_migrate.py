"""Migration uses inert source fixtures and a fake Docker worker."""
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from deploy.legacy_running import capture
from saas.accounts import Accounts, Problem
from saas.engine import Engine, validate
from saas.migrate import PG_KEYS, main, migrate
from saas.service import Service


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "legacy"
    for directory in ("scripts", "apps/Bot_1/pkg", "apps/Bot_1/.git", "mounts/Bot_1"):
        (root / directory).mkdir(parents=True)
    for name, value in {
        "scripts/bot-1.py": "raise RuntimeError('never execute on host')",
        "scripts/other.py": "other", "apps/Bot_1/pkg/job.py": "print('entry')",
        "apps/Bot_1/main.py": "print('other entry')", "apps/Bot_1/.git/config": "git-secret",
        "apps/Bot_1/requirements.txt": "local-dep", "apps/Bot_1/settings.json": "old",
        "mounts/Bot_1/settings.json": "mounted", "requirements.txt": "shared-dep",
    }.items():
        (root / name).write_text(value)
    (root / "meta.json").write_text(json.dumps({
        "global_env": {"BASE": "hidden"},
        "scripts": {
            "bot-1": {"file": "/data/scripts/bot-1.py", "env": {"BASE": "override", "URL": "$BASE/path"}},
            "Bot_1": {"type": "git", "root_dir": "/data/apps/Bot_1", "entry": "pkg/job.py",
                      "git": {"url": "secret-url"}, "autostart": True},
        },
    }))
    return root


@pytest.fixture
def accounts(tmp_path):
    db = Accounts(tmp_path / "saas", {11, 12}, (250, 650))
    yield db
    db.db.close()


def run(db, source, **kwargs):
    return migrate(db, source, 11, apply=True, include_globals=True, **kwargs)


def test_preview_never_writes_or_discloses_secrets(snapshot, tmp_path, monkeypatch, capsys):
    dest = tmp_path / "unused"
    monkeypatch.setenv("DATA_DIR", str(dest))
    monkeypatch.setenv("FULL_ACCESS_IDS", "11")
    args = ["--owner", "11", "--source", str(snapshot)]
    assert main(args) == 1
    assert main(args + ["--include-global-env"]) == 0
    out = capsys.readouterr()
    assert "preview" in out.out and "hidden" not in out.out + out.err
    assert "secret-url" not in out.out and not dest.exists()


def test_import_and_retry(accounts, snapshot):
    before = (snapshot / "meta.json").read_bytes()
    run(accounts, snapshot)
    git, script = accounts.apps(11)
    assert git["name"] != script["name"] and git["state"] == "imported"
    assert not accounts.apps(12)
    spec = json.loads(git["spec"])
    root = accounts.root / git["id"] / spec["_revision"]
    assert spec["entry"] == "pkg/job.py"
    assert (root / "main.py").read_text() == "print('other entry')"
    assert (root / "settings.json").read_text() == "mounted"
    assert (root / "requirements.txt").read_text().splitlines() == ["shared-dep", "local-dep"]
    assert not (root / ".git").exists() and "secret-url" not in git["spec"]
    data = json.loads(script["spec"])
    assert data["env"] == {"BASE": "override", "URL": "hidden/path"}
    assert not (accounts.root / script["id"] / data["_revision"] / "other.py").exists()
    assert all(r["action"] == "unchanged" for r in run(accounts, snapshot))
    assert len(accounts.apps(11)) == 2 and (snapshot / "meta.json").read_bytes() == before
    with pytest.raises(Problem, match="Owner"):
        migrate(accounts, snapshot, 12, apply=True, include_globals=True)
    (snapshot / "scripts/bot-1.py").write_text("changed")
    with pytest.raises(Problem, match="snapshot differs"):
        run(accounts, snapshot)
    assert len(accounts.apps(11)) == 2


def test_preflight_limits_and_path_safety(accounts, snapshot):
    with pytest.raises(Problem, match="slot"):
        migrate(accounts, snapshot, 21, include_globals=True, apply=True)
    assert accounts.user(21) is None
    meta = json.loads((snapshot / "meta.json").read_text())
    meta["scripts"]["bot-1"]["file"] = "/etc/passwd"
    meta["scripts"]["../escape"] = {}
    (snapshot / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(Problem, match="recorded path"):
        run(accounts, snapshot)
    assert not accounts.apps(11)


def test_binary_allowed_links_rejected(accounts, snapshot):
    (snapshot / "apps/Bot_1/state.db").write_bytes(b"\x00data")
    run(accounts, snapshot, only={"Bot_1"})
    spec = json.loads(accounts.apps(11)[0]["spec"])
    assert (accounts.root / accounts.apps(11)[0]["id"] / spec["_revision"] / "state.db").read_bytes() == b"\x00data"
    link = snapshot / "apps/Bot_1/link"
    try:
        link.symlink_to(snapshot / "scripts/other.py")
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(Problem, match="Links"):
        migrate(accounts, snapshot, 12, apply=True, include_globals=True, only={"Bot_1"})


def test_batch_rollback(accounts, snapshot, monkeypatch):
    from saas.migrate import Plan
    stage = Plan.stage

    def fail(self, revision, workdir):
        stage(self, revision, workdir)
        if self.spec["entry"] != "pkg/job.py":
            raise OSError("out of space")

    monkeypatch.setattr(Plan, "stage", fail)
    with pytest.raises(OSError):
        run(accounts, snapshot)
    assert not accounts.apps(11) and accounts.user(11) is None
    assert not [p for p in accounts.root.iterdir() if p.is_dir()]
    assert not accounts.db.execute("SELECT * FROM legacy_imports").fetchall()


def test_git_checkout_data_and_database(accounts, snapshot):
    meta_path = snapshot / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["scripts"]["Bot_1"].update(git={"owner": "me", "repo": "bot", "branch": "main", "path": "pkg"},
                                    entry="job.py", env={"DSN": "postgres://$PG_USERNAME:$PG_PASSWORD@$PG_HOST"})
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(Problem, match="environment reference"):
        run(accounts, snapshot, only={"Bot_1"})
    clone = snapshot / "gitrepos/Bot_1/pkg"
    clone.mkdir(parents=True)
    (clone / "job.py").write_text("print('from git')")
    (snapshot / "apps/Bot_1/job.py").write_text("print('from git')")
    (snapshot / "apps/Bot_1/state.db").write_bytes(b"\x00rows")
    registry = {"Bot_1": {"db_name": "bot_1", "username": "bot_1", "password": "pw"}}
    report = run(accounts, snapshot, only={"Bot_1"}, registry=registry)
    assert report[0]["postgres"] and report[0]["git"] and report[0]["data_files"] > 0
    app = accounts.apps(11)[0]
    spec = json.loads(app["spec"])
    assert spec["git"] == {"url": "https://github.com/me/bot", "branch": "main", "path": "pkg"}
    assert spec["postgres"] and spec["env"]["DSN"] == "postgres://bot_1:pw@postgres"
    assert not PG_KEYS & spec["env"].keys()
    revision = accounts.root / app["id"] / spec["_revision"]
    assert (revision / "job.py").read_text() == "print('from git')" and not (revision / "state.db").exists()
    assert (accounts.root / app["id"] / "app/state.db").read_bytes() == b"\x00rows"
    row = accounts.db.execute("SELECT * FROM databases").fetchone()
    assert row["owned"] == 0 and row["db_name"] == "bot_1"
    assert accounts.db.execute("SELECT note FROM revisions").fetchone()[0] == "import"
    with pytest.raises(Problem, match="Unknown"):
        run(accounts, snapshot, only={"Bot_1"}, registry={"nope": {}})


async def test_cutover_once_under_normal_limits(accounts, snapshot):
    with pytest.raises(Problem, match="legacy-stopped"):
        run(accounts, snapshot, autostart=True)
    run(accounts, snapshot)
    run(accounts, snapshot, autostart=True, legacy_stopped=True)
    engine = Mock(launch=AsyncMock(), remove=AsyncMock())
    svc = Service(accounts, engine)
    await svc.start_queued()
    run(accounts, snapshot, autostart=True, legacy_stopped=True)
    await svc.start_queued()
    engine.launch.assert_awaited_once()
    assert [a["state"] for a in accounts.apps(11)] == ["running", "imported"]
    run(accounts, snapshot, queue={"bot-1"}, legacy_stopped=True)
    svc.capacity = 1
    await svc.start_queued()
    assert accounts.apps(11)[1]["state"] == "failed"
    engine.launch.assert_awaited_once()


def test_pg_overrides_and_project_entry(accounts, snapshot):
    path = snapshot / "meta.json"
    meta = json.loads(path.read_text())
    meta["scripts"]["Bot_1"].update(type="project", env={"DSN": "postgres://$PG_USERNAME@$PG_HOST"})
    path.write_text(json.dumps(meta))
    with pytest.raises(Problem, match="environment reference"):
        run(accounts, snapshot)
    run(accounts, snapshot, only={"Bot_1"}, extras={"Bot_1": {"PG_USERNAME": "app", "PG_HOST": "db"}})
    spec = json.loads(accounts.apps(11)[0]["spec"])
    assert spec["env"]["DSN"] == "postgres://app@db"
    engine = Mock(root=accounts.root, runtime="runc")
    config = Engine.config(engine, "app", spec, accounts.plans["full"], 1)
    assert config["Cmd"][-1] == "pkg/job.py" and "pkg/job.py" not in config["Cmd"][0]
    with pytest.raises(Problem):
        validate(dict(name="app", kind="python", files={"../bad.py": ""}, entry="../bad.py"), {})


def test_live_capture_binds_owner_and_snapshot(snapshot, tmp_path, monkeypatch, capsys):
    manager = Mock()
    manager.cmdline.return_value = ["/usr/bin/python", "main.py"]
    children = [Mock() for _ in range(3)]
    children[0].cmdline.return_value = ["python", str(snapshot / "scripts/bot-1.py")]
    children[1].cmdline.return_value = ["python", str(snapshot / "scripts/other.py")]
    children[2].cmdline.return_value = ["python", "-c", "private"]
    manager.children.return_value = children
    result = capture(snapshot, 11, manager)
    assert result["running"] == ["bot-1"]
    assert "private" not in json.dumps(result)
    path = snapshot / "running.json"
    path.write_text(json.dumps(result))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "dest"))
    monkeypatch.setenv("FULL_ACCESS_IDS", "11,12")
    args = ["--source", str(snapshot), "--include-global-env", "--running-file", str(path), "--owner"]
    assert main(args + ["11"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [r["legacy"] for r in report["apps"] if r["action"] == "queue"] == ["bot-1"]
    assert main(args + ["12"]) == 1
    with (snapshot / "meta.json").open("a") as out:
        out.write(" ")
    assert main(args + ["11"]) == 1
