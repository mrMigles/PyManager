"""Exercise both surfaces with a private SQLite database and a fake Docker worker."""
import asyncio
import io
import json
import tarfile
import zipfile
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from saas.accounts import Accounts, DAY, Problem
from saas.api import API
from saas.bot import Cabinet, application
from saas.engine import Engine, network, unpack, validate
from saas.service import Service

SPEC = {"name": "hello", "kind": "python", "files": {"main.py": "print(1)"}}


class Fake:
    images = {"demo": "example:test"}
    egress = False

    def __init__(self, root):
        self.root, self.active, self.env, self.links = root, set(), {}, set()

    async def launch(self, app, plan, extra_env=None):
        self.active.add(app["id"])
        self.env[app["id"]] = extra_env

    async def linked(self):
        return self.links.copy()

    async def link_postgres(self, key, slot):
        self.links.add(key)

    async def remove(self, key):
        self.active.discard(key)

    async def running(self):
        return self.active.copy()

    async def logs(self, key, tail=60):
        return "private"

    async def stats(self, key):
        return {"pids": 1}


@pytest.fixture
def svc(tmp_path):
    db = Accounts(tmp_path, {3}, (250, 650))
    for uid in range(1, 4):
        db.register(uid)
    service = Service(db, Fake(tmp_path), "apps.example.org", "api.example.net")
    service.now = 20000 * DAY + 100
    service.clock = lambda: service.now
    service._sync = AsyncMock()
    yield service
    db.db.close()


async def test_tenant_api(svc):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=API(svc, "scrape")),
                                base_url="http://test") as client:
        assert (await client.get("/v1/me")).status_code == 401
        assert (await client.get("/healthz")).status_code == 503
        await svc.reconcile()
        assert (await client.get("/healthz")).status_code == 200
        client.headers["Authorization"] = "Bearer " + svc.accounts.rotate(1)
        assert (await client.post("/v1/apps", json=dict(SPEC, uid=3))).status_code == 400
        response = await client.post("/v1/apps", json=dict(SPEC, env={"KEY": "sensitive"}))
        assert response.status_code == 201
        key = response.json()["id"]
        path = "/v1/apps/" + key
        assert (await client.post(path + "/start")).status_code == 200
        assert (await client.get(path + "/logs")).json() == {"logs": "private"}
        assert "sensitive" not in (await client.get("/v1/me")).text
        assert (await client.get("/metrics")).status_code == 401
        svc.accounts.rotate(1)
        assert (await client.get(path)).status_code == 401
        client.headers["Authorization"] = "Bearer " + svc.accounts.rotate(3)
        assert (await client.get("/v1/apps")).json() == []
        for method, suffix in [("GET", ""), ("GET", "/logs"), ("GET", "/stats"),
                               ("POST", "/stop"), ("POST", "/restart"), ("DELETE", "")]:
            assert (await client.request(method, path + suffix)).status_code == 404
        assert key in svc.engine.active
        assert (await client.post("/v1/apps", json=SPEC)).status_code == 201
        client.headers["Authorization"] = "Bearer scrape"
        assert "pymanager_active 1" in (await client.get("/metrics")).text


async def test_aggregate_quota_across_deletion_and_midnight(svc):
    svc.accounts.plans["free"] = replace(svc.accounts.plans["free"], slots=2)
    a, b = [await svc.create(1, dict(SPEC, name=name)) for name in ("one", "two")]
    for app in (a, b):
        await svc.action(1, app["id"], "start")
    svc.now += 3600
    await svc.action(1, a["id"], "delete")
    assert not (svc.engine.root / a["id"]).exists()
    assert svc.cabinet(1)["account"]["remaining_seconds"] == 3600
    svc.now += 3600
    await svc.reconcile()
    assert not svc.engine.active
    with pytest.raises(Problem, match="exhausted"):
        await svc.action(1, b["id"], "start")
    svc.now = (svc.now // DAY + 1) * DAY
    await svc.action(1, b["id"], "start")
    assert svc.cabinet(1)["account"]["remaining_seconds"] == 10800


async def test_limits_concurrent_create_and_restart(svc):
    results = await asyncio.gather(*(svc.create(1, dict(SPEC, name=f"a{i}")) for i in range(2)),
                                   return_exceptions=True)
    assert sum(isinstance(r, Problem) for r in results) == 1
    key = results[0]["id"]
    await svc.action(1, key, "start")
    svc.now += 10
    await svc.action(1, key, "restart")
    svc.engine.active.clear()
    svc.now += 15
    await svc.reconcile()
    assert svc.accounts.app(1, key)["state"] == "exited"
    assert svc.cabinet(1)["account"]["free_used_seconds"] == 25
    await svc.reconcile()
    assert svc.cabinet(1)["account"]["free_used_seconds"] == 25


async def test_rollback_and_cleanup_retry(svc):
    key = (await svc.create(1, SPEC))["id"]
    launch = svc.engine.launch
    svc.engine.launch = AsyncMock(side_effect=Problem("boom"))
    with pytest.raises(Problem, match="boom"):
        await svc.action(1, key, "start")
    assert svc.accounts.app(1, key)["state"] == "failed"
    svc.engine.launch = launch
    await svc.action(1, key, "start")
    remove = svc.engine.remove
    svc.engine.remove = AsyncMock(side_effect=Problem("offline"))
    with pytest.raises(Problem):
        await svc.action(1, key, "stop")
    assert svc.accounts.app(1, key)["started"] is not None
    svc.engine.remove = remove
    await svc.reconcile()
    assert not svc.engine.active


async def test_payments_and_expiry(svc):
    db = svc.accounts
    payload = db.invoice(1, "pro", svc.now)
    for uid, currency, amount in [(2, "XTR", 250), (1, "USD", 250), (1, "XTR", 1)]:
        with pytest.raises(Problem):
            db.payment(uid, payload, currency, amount, svc.now)
    with pytest.raises(Problem):
        db.payment(1, payload, "XTR", 250, svc.now, "early")
    assert db.payment(1, payload, "XTR", 250, svc.now)
    assert db.tier(1, svc.now) == "free"
    assert db.payment(1, payload, "XTR", 250, svc.now, "charge")
    assert not db.payment(1, payload, "XTR", 250, svc.now, "charge")
    assert db.user(1)["expires"] == svc.now + 30 * DAY
    second = db.invoice(1, "pro", svc.now)
    db.payment(1, second, "XTR", 250, svc.now)
    with pytest.raises(Problem):
        db.payment(1, second, "XTR", 250, svc.now, "charge")
    db.payment(1, second, "XTR", 250, svc.now, "other")
    assert db.user(1)["expires"] == svc.now + 60 * DAY
    for uid in (1, 3):
        key = (await svc.create(uid, SPEC))["id"]
        await svc.action(uid, key, "start")
    svc.now += 60 * DAY
    await svc.reconcile()
    assert svc.engine.active == {key}
    assert db.tier(1, svc.now) == "free"


@pytest.mark.parametrize("bad", [
    {"files": {"main.py": "", "../bad": ""}}, {"files": {"main.py": "", "/bad": ""}},
    {"files": {"main.py": "", "a\\b": ""}}, {"files": {"main.py": "", "a": "", "a/b": ""}},
    {"files": {"main.py": "x" * 524289}}, {"port": True}, {"port": "8080\n}"}, {"privileged": True},
    {"env": {"X=1": ""}}, {"kind": "docker", "image": "random", "files": {}},
])
def test_untrusted_options_rejected(bad):
    with pytest.raises(Problem):
        validate(dict(SPEC, **bad), {})


def test_zip_never_extracts_paths():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("package.json", "{}")
        z.writestr("../escape", "bad")
    with pytest.raises(Problem):
        validate(dict(kind="npm", name="demo", files=unpack(buf.getvalue())), {})


async def test_docker_requests_and_caddy(svc):
    engine = Engine(svc.engine.root, Fake.images, False, "runc")
    await engine.client.aclose()
    requests = []

    def respond(request):
        requests.append(request)
        if "/images/" in request.url.path:
            return httpx.Response(200, json={"Config": {}, "Id": "sha256:demo"})
        return httpx.Response(204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://test/") as client:
        engine.client = client
        svc.engine = engine
        key = (await svc.create(1, dict(SPEC, port=8081)))["id"]
        await svc.action(1, key, "start")
        cfg = json.loads(requests[-2].content)
        host = cfg["HostConfig"]
        assert host["ReadonlyRootfs"] and host["CapDrop"] == ["ALL"] and host["PidsLimit"] == 96
        assert host["Memory"] == 256 << 20 and host["NanoCpus"] == 250000000
        assert host["Mounts"][0]["ReadOnly"] and cfg["User"] == "10001:10001"
        assert "PortBindings" not in host and json.loads(requests[-3].content)["Internal"]
        assert f"{key}.apps.example.org" in svc.routes()
        assert f"{network(1)[2]}:8081" in svc.routes()
        await svc.action(1, key, "stop")
        assert key not in svc.routes()


async def test_loopback_router_and_certificate_ask(svc):
    svc.caddy_admin, svc.caddy_listen = "http://127.0.0.1:2020", "127.0.0.1:8081"
    key = (await svc.create(1, dict(SPEC, port=8081)))["id"]
    other = (await svc.create(2, SPEC))["id"]
    with svc.db:
        svc.db.execute("UPDATE apps SET state='running' WHERE id IN (?,?)", (key, other))
    config = svc.routes()
    assert "admin 127.0.0.1:2020" in config and "auto_https off" in config
    assert f"http://{key}.apps.example.org:8081 {{\n bind 127.0.0.1\n" in config
    assert "http://api.example.net:8081" in config and other not in config
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=API(svc, "scrape")),
                                 base_url="http://test") as client:
        for domain, status in [(f"{key}.apps.example.org", 200), ("api.example.net", 200),
                               (f"{other}.apps.example.org", 404), ("evil.example.com", 404),
                               (f"{key.upper()}.APPS.EXAMPLE.ORG", 200), ("", 404)]:
            response = await client.get("/caddy/ask", params={"domain": domain})
            assert response.status_code == status, domain
    with pytest.raises(ValueError):
        Service(svc.accounts, svc.engine, caddy_listen="0.0.0.0:8081")


async def test_private_cabinet_and_invoice(svc):
    cabinet = Cabinet(svc, "@support", "https://example.org/terms")
    assert application("123456:TEST", cabinet).handlers
    msg = SimpleNamespace(reply_text=AsyncMock(), text="/menu", document=None, successful_payment=None)
    update = SimpleNamespace(effective_user=SimpleNamespace(id=1), effective_message=msg,
                             effective_chat=SimpleNamespace(type="group", id=-1),
                             pre_checkout_query=None, callback_query=None, edited_message=None)
    context = SimpleNamespace(bot=AsyncMock())
    await cabinet.handle(update, context)
    msg.reply_text.assert_not_awaited()
    update.effective_chat = SimpleNamespace(type="private", id=1)
    await cabinet.handle(update, context)
    assert "Free" in msg.reply_text.await_args.args[0]
    msg.text = "/buy pro"
    await cabinet.handle(update, context)
    context.bot.send_invoice.assert_not_awaited()
    update.callback_query = SimpleNamespace(answer=AsyncMock(), edit_message_text=AsyncMock(),
                                           data="agree pro " + cabinet.version)
    await cabinet.handle(update, context)
    update.callback_query = None
    quote = context.bot.send_invoice.await_args.kwargs
    assert quote["currency"] == "XTR" and quote["prices"][0].amount == 250
    pay = SimpleNamespace(invoice_payload=quote["payload"], total_amount=250, currency="XTR",
                          answer=AsyncMock(), telegram_payment_charge_id="success")
    update.pre_checkout_query = pay
    await cabinet.handle(update, context)
    pay.answer.assert_awaited_once_with(ok=True)
    update.pre_checkout_query = None
    msg.successful_payment = pay
    await cabinet.handle(update, context)
    assert svc.accounts.tier(1, svc.now) == "pro"


async def test_replacement_rollback_and_stable_url(svc):
    svc.accounts.plans["free"] = replace(svc.accounts.plans["free"], slots=2)
    spec = dict(SPEC, port=8000)
    original = await svc.create(1, spec)
    key = original["id"]
    await svc.create(1, dict(SPEC, name="other"))
    source = svc.engine.root / key
    with pytest.raises(Problem, match="not found"):
        await svc.create(2, spec, replace=key)
    with pytest.raises(Problem, match="Name"):
        await svc.create(1, dict(spec, name="other"), replace=key)
    assert next(source.glob("*/main.py")).read_text() == "print(1)"
    await svc.action(1, key, "start")
    with pytest.raises(Problem, match="Stop"):
        await svc.create(1, spec, replace=key)
    await svc.action(1, key, "stop")
    changed = await svc.create(1, dict(spec, files={"main.py": "print(2)"}), replace=key)
    assert original["url"] == changed["url"]
    current = source / svc.accounts.app(1, key)["spec"].split('"_revision": "')[1][:24]
    assert (current / "main.py").read_text() == "print(2)"
    assert sorted(p.read_text() for p in source.glob("*/main.py")) == ["print(1)", "print(2)"]


async def test_watchdog_recovers_after_control_restart(svc):
    key = (await svc.create(1, SPEC))["id"]
    await svc.action(1, key, "start")
    svc.accounts.db.close()
    accounts = Accounts(svc.engine.root, set(), (250, 650))
    try:
        restored = Service(accounts, svc.engine, clock=lambda: svc.now + 10801)
        await restored.reconcile()
        assert not svc.engine.active
        assert accounts.app(1, key)["state"] == "quota"
    finally:
        accounts.db.close()


async def test_stats_sampling_and_catalog(svc):
    key = (await svc.create(1, dict(name="demo", kind="docker", image="demo")))["id"]
    await svc.action(1, key, "start")
    task = asyncio.create_task(svc.monitor())
    try:
        async with asyncio.timeout(2):
            while not svc.samples:
                await asyncio.sleep(0.01)
        assert f'pymanager_app_pids{{app="{key}"}} 1' in svc.metrics()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_pilot_removal_revokes_api_and_stops_app(svc):
    key = (await svc.create(1, SPEC))["id"]
    await svc.action(1, key, "start")
    token = svc.accounts.rotate(1)
    svc.accounts.pilot = {2}
    assert svc.accounts.allowed(3)
    with pytest.raises(Problem, match="Invalid bearer"):
        svc.accounts.authenticate("Bearer " + token)
    await svc.reconcile()
    assert svc.accounts.app(1, key)["state"] == "suspended"
    assert not svc.engine.active


async def test_capacity_releases_on_stop(svc):
    svc.capacity = 1
    one = (await svc.create(1, SPEC))["id"]
    two = (await svc.create(2, SPEC))["id"]
    await svc.action(1, one, "start")
    with pytest.raises(Problem, match="capacity"):
        await svc.action(2, two, "start")
    await svc.action(1, one, "stop")
    await svc.action(2, two, "start")
    assert svc.engine.active == {two}


async def test_billing_requires_configured_terms(svc):
    cabinet = Cabinet(svc, "@support")
    msg = SimpleNamespace(reply_text=AsyncMock(), text="/buy pro", document=None, successful_payment=None)
    update = SimpleNamespace(effective_user=SimpleNamespace(id=1), effective_message=msg,
                             effective_chat=SimpleNamespace(type="private", id=1),
                             pre_checkout_query=None, callback_query=None, edited_message=None)
    context = SimpleNamespace(bot=AsyncMock())
    await cabinet.handle(update, context)
    context.bot.send_invoice.assert_not_awaited()
    assert svc.db.execute("SELECT count(*) FROM invoices").fetchone()[0] == 0


async def test_web_assets_and_session_lifecycle(svc):
    db = svc.accounts
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=API(svc, "")),
                                base_url="http://test") as client:
        for path in ("/", "/app.css", "/app.js"):
            result = await client.get(path)
            assert result.status_code == 200 and result.content
            assert "frame-ancestors 'none'" in result.headers["content-security-policy"]
        assert (await client.get("/v1/dashboard")).status_code == 401
        assert (await client.get("/service.sqlite")).status_code == 401
        ticket = db.ticket(1, svc.now)
        signed = await client.post("/v1/session", json={"ticket": ticket})
        cookie = signed.headers["set-cookie"]
        assert "token" not in signed.json() and "HttpOnly" in cookie and "SameSite=Strict" in cookie
        assert "Max-Age=2592000" in cookie
        secret = cookie.split(";")[0].split("=", 1)[1]
        assert (await client.post("/v1/session", json={"ticket": ticket})).status_code == 401
        jar = {"cookie": "pm_session=" + secret}
        assert (await client.get("/v1/dashboard", headers=jar)).json()["account"]["slots"] == 1
        # Cookie-authenticated writes need the header a cross-site form cannot send.
        assert (await client.post("/v1/apps", headers=jar, json=SPEC)).status_code == 403
        assert (await client.post("/v1/apps", headers=dict(jar, **{"x-pymanager": "1"}),
                                  json=SPEC)).status_code == 201
        # Sessions live in SQLite: a restarted controller still knows them.
        restarted = Accounts(db.root, {3}, (250, 650))
        assert restarted.authenticate("Bearer " + secret, svc.now + 29 * DAY) == 1
        with pytest.raises(Problem):
            restarted.authenticate("Bearer " + secret, svc.now + 30 * DAY)
        out = await client.delete("/v1/session", headers=dict(jar, **{"x-pymanager": "1"}))
        assert out.status_code == 200 and "Max-Age=0" in out.headers["set-cookie"]
        assert (await client.get("/v1/dashboard", headers=jar)).status_code == 401
        with pytest.raises(Problem):
            db.exchange(db.ticket(1, svc.now), svc.now + 121)
        header = "Bearer " + db.exchange(db.ticket(1, svc.now), svc.now)
        db.rotate(1, revoke=True)
        with pytest.raises(Problem):
            db.authenticate(header, svc.now)


async def test_dashboard_history_scoped_and_operator_separate(svc):
    first, other = [(await svc.create(uid, SPEC))["id"] for uid in (1, 3)]
    svc.history.append((svc.now - 8000, {first: {"cpu_cores": 7}}))
    svc.history.append((svc.now, {first: {"cpu_cores": 0.1}, other: {"cpu_cores": 0.3}}))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=API(svc, "secret", {2})),
                                base_url="http://test") as client:
        client.headers["Authorization"] = "Bearer " + svc.accounts.rotate(3)
        response = await client.get("/v1/dashboard")
        assert first not in response.text and response.json()["history"] == [[svc.now, {other: {"cpu_cores": 0.3}}]]
        assert (await client.get("/v1/worker")).status_code == 403
        client.headers["Authorization"] = "Bearer " + svc.accounts.rotate(2)
        worker = await client.get("/v1/worker")
        assert worker.json()["history"][0][3] == pytest.approx(0.4)
        assert all(v not in worker.text for v in ("secret", first, other))
        assert not (await client.get("/v1/dashboard")).json()["apps"]


async def test_patch_preserves_source_and_unmodified_secrets(svc):
    key = (await svc.create(1, dict(SPEC, env={"KEEP": "sentinel", "REMOVE": "gone"})))["id"]
    path = "/v1/apps/" + key
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=API(svc, "")),
                                base_url="http://test") as client:
        client.headers["Authorization"] = "Bearer " + svc.accounts.rotate(2)
        assert (await client.patch(path, json={"port": 8000})).status_code == 404
        client.headers["Authorization"] = "Bearer " + svc.accounts.rotate(1)
        for bad in [{"files": {}}, {"port": "88"}, {"env": {"PORT": "bad"}}, {"env": []}]:
            assert (await client.patch(path, json=bad)).status_code == 400
        result = await client.patch(path, json={"env": {"REMOVE": None, "A": "new"}, "port": 8080})
        assert "sentinel" not in result.text and result.json()["env_keys"] == ["A", "KEEP"]
        assert json.loads(svc.accounts.app(1, key)["spec"])["env"]["KEEP"] == "sentinel"
        assert next((svc.engine.root / key).glob("*/main.py")).read_text() == "print(1)"
        await svc.action(1, key, "start")
        assert (await client.patch(path, json={"port": None})).status_code == 409


async def test_existing_free_apps_over_limit_are_stopped_without_deletion(svc):
    free = svc.accounts.plans["free"]
    svc.accounts.plans["free"] = replace(free, slots=10)
    keys = [(await svc.create(1, dict(SPEC, name=n)))["id"] for n in ("old", "new")]
    for key in keys:
        await svc.action(1, key, "start")
    svc.accounts.plans["free"] = free
    await svc.reconcile()
    assert svc.engine.active == {keys[0]}
    assert svc.accounts.app(1, keys[1])["state"] == "plan_changed"
    assert (svc.engine.root / keys[1]).exists()
    with pytest.raises(Problem, match="slots"):
        await svc.action(1, keys[1], "start")


def tarball(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo("repo-abc123/" + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("repo-abc123/bots/evil")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tar.addfile(link)
    return buf.getvalue()


class FakePostgres:
    def __init__(self):
        self.created, self.dropped = [], []

    def provision(self, key):
        self.created.append(key)
        return dict(db_name="pm_" + key, username="pm_" + key, password="secret-pw")

    def drop(self, db_name, username):
        self.dropped.append(db_name)


async def test_git_sync_revisions_and_rollback(svc):
    repo = {"bots/main.py": "print('v1')", "bots/.git/config": "x", "README.md": "skip"}
    fetched = []

    async def fetch(git):
        fetched.append(git)
        return tarball(repo)

    svc.fetch = fetch
    spec = dict(name="gitbot", kind="python", git={"url": "https://github.com/me/repo.git", "path": "/bots/"})
    app = await svc.create(1, spec)
    key = app["id"]
    assert app["git"] == {"url": "https://github.com/me/repo", "branch": "", "path": "bots"}
    first = app["revision"]
    folder = svc.engine.root / key / first
    assert (folder / "main.py").read_text() == "print('v1')"
    assert not (folder / ".git").exists() and not (folder / "README.md").exists()
    assert not (folder / "evil").exists()
    await svc.action(1, key, "start")
    repo["bots/main.py"] = "print('v2')"
    synced = await svc.sync(1, key)
    assert synced["revision"] != first and synced["state"] == "running"
    assert (svc.engine.root / key / synced["revision"] / "main.py").read_text() == "print('v2')"
    with pytest.raises(Problem, match="not found"):
        await svc.sync(2, key)
    svc.accounts.plans["free"] = replace(svc.accounts.plans["free"], slots=2)
    with pytest.raises(Problem, match="Not a Git"):
        await svc.sync(1, (await svc.create(1, dict(SPEC, name="plain")))["id"])
    history = svc.revisions(1, key)
    assert [r["current"] for r in history] == [True, False]
    back = await svc.rollback(1, key, first)
    assert back["revision"] == first and back["state"] == "running"
    with pytest.raises(Problem, match="not found"):
        await svc.rollback(2, key, first)
    with pytest.raises(Problem, match="Unknown revision"):
        await svc.rollback(1, key, "../../etc")
    for _ in range(7):
        await svc.sync(1, key)
    assert len(svc.revisions(1, key)) == 5
    assert len([p for p in (svc.engine.root / key).iterdir() if p.name != "app"]) == 5
    repo["bots/other.py"] = "x"
    del repo["bots/main.py"]
    with pytest.raises(Problem, match="Entry file"):
        await svc.sync(1, key)
    assert len(svc.revisions(1, key)) == 5
    for bad in ("http://github.com/a/b", "https://gitlab.com/a/b", "https://github.com/a/b/../c",
                "https://github.com/a/b?x"):
        with pytest.raises(Problem):
            await svc.create(1, dict(spec, name="bad", git={"url": bad}))


async def test_postgres_provisioning_and_relink(svc):
    svc.postgres = FakePostgres()
    key = (await svc.create(1, SPEC))["id"]
    with pytest.raises(Problem, match="postgres"):
        await svc.configure(1, key, {"postgres": "yes"})
    assert (await svc.configure(1, key, {"postgres": True}))["postgres"]
    await svc.action(1, key, "start")
    env = svc.engine.env[key]
    assert env["PG_HOST"] == "postgres" and env["PG_PASSWORD"] == "secret-pw"
    assert "secret-pw" not in json.dumps(svc.cabinet(1))
    await svc.action(1, key, "restart")
    assert svc.postgres.created == [key]
    await svc.reconcile()
    assert key in svc.engine.links
    await svc.action(1, key, "delete")
    assert svc.postgres.dropped == ["pm_" + key]
    assert not svc.db.execute("SELECT * FROM databases").fetchall()
    svc.postgres = None
    other = (await svc.create(1, SPEC))["id"]
    with pytest.raises(Problem, match="not configured"):
        await svc.configure(1, other, {"postgres": True})


def test_container_storage_and_postgres_link(tmp_path):
    engine = Engine(tmp_path, {"demo": "example:test"}, False, "runc", "py-manager-postgres")
    spec = dict(kind="python", entry="src/bot.py", _revision="a" * 24)
    accounts = Accounts(tmp_path / "db", set(), (250, 650))
    plan = accounts.plans["free"]
    accounts.db.close()
    cfg = engine.config("k" * 20, spec, plan, 3, {"PG_HOST": "postgres"})
    mounts = {m["Target"]: m for m in cfg["HostConfig"]["Mounts"]}
    assert mounts["/source"]["ReadOnly"] and not mounts["/app"]["ReadOnly"]
    assert mounts["/app"]["Source"] == str(tmp_path / ("k" * 20) / "app")
    assert cfg["WorkingDir"] == "/app" and cfg["User"] == "10001:10001"
    assert "PG_HOST=postgres" in cfg["Env"] and cfg["Cmd"][-1] == "src/bot.py"
    image = engine.config("k" * 20, dict(kind="docker", image="demo"), plan, 3)
    assert image["HostConfig"]["Mounts"][0]["Target"] == "/data"
    engine.prepare("k" * 20)
    assert (tmp_path / ("k" * 20) / "app").is_dir()



async def test_bot_git_versions_and_api_routes(svc):
    async def fetch(git):
        return tarball({"app/main.py": "print(1)", "app/requirements.txt": "requests"})

    svc.fetch = fetch
    cabinet = Cabinet(svc, "@support")
    msg = SimpleNamespace(reply_text=AsyncMock(), text="/git bot https://github.com/me/repo/tree/dev/app",
                          document=None, successful_payment=None)
    update = SimpleNamespace(effective_user=SimpleNamespace(id=1), effective_message=msg,
                             effective_chat=SimpleNamespace(type="private", id=1),
                             pre_checkout_query=None, callback_query=None, edited_message=None)
    await cabinet.handle(update, SimpleNamespace(bot=AsyncMock()))
    text = msg.reply_text.await_args.args[0]
    assert "Git: https://github.com/me/repo @ dev /app" in text and "PostgreSQL: off" in text
    key = svc.accounts.apps(1)[0]["id"]
    buttons = [b.callback_data for row in msg.reply_text.await_args.kwargs["reply_markup"].inline_keyboard
               for b in row]
    assert {"sync " + key, "versions " + key, "pg " + key} <= set(buttons)
    edit = AsyncMock()
    update.callback_query = SimpleNamespace(answer=AsyncMock(), edit_message_text=edit, data="versions " + key)
    await cabinet.handle(update, SimpleNamespace(bot=AsyncMock()))
    rollback = edit.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    assert rollback.startswith("rollback " + key) and len(rollback.encode()) <= 64
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=API(svc, "scrape")),
                                 base_url="http://test") as client:
        token = svc.accounts.rotate(1)
        auth = {"Authorization": "Bearer " + token}
        revisions = (await client.get(f"/v1/apps/{key}/revisions", headers=auth)).json()
        assert revisions[0]["current"]
        assert (await client.post(f"/v1/apps/{key}/sync", headers=auth)).status_code == 200
        back = await client.post(f"/v1/apps/{key}/rollback", headers=auth,
                                 json={"revision": revisions[0]["revision"]})
        assert back.json()["revision"] == revisions[0]["revision"]
        other = {"Authorization": "Bearer " + svc.accounts.rotate(2)}
        assert (await client.get(f"/v1/apps/{key}/revisions", headers=other)).status_code == 404
        put = await client.put(f"/v1/apps/{key}/source", headers=auth,
                               json={"files": {"main.py": "print(9)"}, "overlay": True})
        assert put.status_code == 200 and put.json()["git"] is None
        assert (await client.put(f"/v1/apps/{key}/source", headers=other,
                                 json={"files": {"main.py": ""}})).status_code == 404
        assert (await client.put(f"/v1/apps/{key}/source", headers=auth, json={"bogus": 1})).status_code == 400
        pkgs = await client.post(f"/v1/apps/{key}/packages", headers=auth, json={"packages": ["httpx"]})
        folder = svc.engine.root / key / pkgs.json()["revision"]
        assert (folder / "requirements.txt").read_text().split() == ["requests", "httpx"]


async def test_bot_env_logs_and_dashboard_button(svc):
    source = 'import os\nTOKEN = os.environ["BOT_TOKEN"]\nMODEL = os.getenv("MODEL", "x")\n'
    key = (await svc.create(1, dict(SPEC, files={"main.py": source})))["id"]
    await svc.action(1, key, "start")
    cabinet = Cabinet(svc, "@support")
    svc.dashboard_url = "https://example.org:8443/"
    msg = SimpleNamespace(reply_text=AsyncMock(), text="/env " + key, document=None, successful_payment=None)
    update = SimpleNamespace(effective_user=SimpleNamespace(id=1), effective_message=msg,
                             effective_chat=SimpleNamespace(type="private", id=1),
                             pre_checkout_query=None, callback_query=None, edited_message=None)
    bot = SimpleNamespace(bot=AsyncMock())

    async def send(text):
        msg.text = text
        update.callback_query = None
        await cabinet.handle(update, bot)
        return msg.reply_text.await_args

    menu = await send("/env " + key)
    assert "BOT_TOKEN = <not set>" in menu.args[0] and "MODEL = <not set>" in menu.args[0]
    buttons = [b.callback_data for row in menu.kwargs["reply_markup"].inline_keyboard for b in row]
    assert f"envset {key} 0" in buttons and all(len(b.encode()) <= 64 for b in buttons)
    await send(f"/envset {key} 0")
    saved = await send("123456:secret-value")
    assert "app restarted" in saved.args[0] and "secret-value" not in saved.args[0]
    assert json.loads(svc.accounts.app(1, key)["spec"])["env"]["BOT_TOKEN"] == "123456:secret-value"
    assert key in svc.engine.active
    await send(f"/envadd {key}")
    assert "Expected NAME=value" in (await send("not a pair")).args[0]
    await send("MODEL=deepseek\nEXTRA=1")
    await send(f"/envadd {key}")
    await send("EXTRA=-")
    assert json.loads(svc.accounts.app(1, key)["spec"])["env"] == {"BOT_TOKEN": "123456:secret-value",
                                                                     "MODEL": "deepseek"}
    logs = await send(f"/logs {key}")
    assert "private" in logs.args[0]
    buttons = [b.callback_data for row in logs.kwargs["reply_markup"].inline_keyboard for b in row]
    assert {"logsr " + key, "logsd " + key} <= set(buttons)
    edit = AsyncMock()
    update.callback_query = SimpleNamespace(answer=AsyncMock(), edit_message_text=edit, data="logsr " + key)
    await cabinet.handle(update, bot)
    assert "private" in edit.await_args.args[0]
    update.callback_query = SimpleNamespace(answer=AsyncMock(), edit_message_text=edit, data="logsd " + key)
    await cabinet.handle(update, bot)
    assert bot.bot.send_document.await_args.kwargs["filename"] == "hello.log"
    web = await send("/web")
    url = web.kwargs["reply_markup"].inline_keyboard[0][0].url
    assert url.startswith("https://example.org:8443/#login=")
    assert svc.accounts.exchange(url.split("=", 1)[1], svc.now)


async def test_update_source_keeps_settings_and_restarts(svc):
    files = {"bot.py": "print(1)", "requirements.txt": "requests\n", "data.json": "{}"}
    key = (await svc.create(1, dict(name="vk", kind="python", entry="bot.py", files=files,
                                    env={"BOT_TOKEN": "t"})))["id"]
    await svc.action(1, key, "start")
    # One script edits the entry file over the current version and restarts the app.
    app = await svc.update_source(1, key, files={"bot.py": "print(2)"}, overlay=True)
    folder = svc.engine.root / key / app["revision"]
    assert (folder / "bot.py").read_text() == "print(2)"
    assert (folder / "requirements.txt").read_text() == "requests\n" and (folder / "data.json").exists()
    spec = json.loads(svc.accounts.app(1, key)["spec"])
    assert spec["env"] == {"BOT_TOKEN": "t"} and spec["entry"] == "bot.py" and app["started"] is not None
    assert key in svc.engine.active and len(svc.revisions(1, key)) == 2
    # pip replaces an existing pin and keeps the other lines.
    app = await svc.add_packages(1, key, ["requests==2.32.3", "yt-dlp[default]"])
    reqs = (svc.engine.root / key / app["revision"] / "requirements.txt").read_text().split()
    assert reqs == ["requests==2.32.3", "yt-dlp[default]"]
    for bad in (["-r /etc/passwd"], ["--index-url=https://x"], ["pkg; rm -rf /"], [], "requests"):
        with pytest.raises(Problem):
            await svc.add_packages(1, key, bad)
    # A whole project replaces all files; a single other script becomes the entry.
    app = await svc.update_source(1, key, files={"worker.py": "print(3)", "lib/u.py": ""})
    folder = svc.engine.root / key / app["revision"]
    assert not (folder / "bot.py").exists() and json.loads(svc.accounts.app(1, key)["spec"])["entry"] == "worker.py"
    with pytest.raises(Problem, match="Which file starts"):
        await svc.update_source(1, key, files={"a.py": "", "b.py": ""})
    with pytest.raises(Problem):
        await svc.update_source(1, key, files={"../x.py": ""}, entry="../x.py")
    # Switching to Git keeps env; another tenant cannot touch the app.
    async def fetch(git):
        return tarball({"main.py": "print('git')"})
    svc.fetch = fetch
    app = await svc.update_source(1, key, git={"url": "https://github.com/me/repo"})
    assert app["git"]["url"] == "https://github.com/me/repo"
    assert json.loads(svc.accounts.app(1, key)["spec"])["env"] == {"BOT_TOKEN": "t"}
    with pytest.raises(Problem) as denied:
        await svc.update_source(2, key, files={"main.py": ""})
    assert denied.value.status == 404


async def test_bot_upload_updates_existing_app_and_source_button(svc):
    cabinet = Cabinet(svc, "@support")
    key = (await svc.create(1, dict(name="deadcheck-bot", kind="python", entry="deadcheck_bot.py",
                                    files={"deadcheck_bot.py": "print(1)", "requirements.txt": "x\n"})))["id"]
    msg = SimpleNamespace(reply_text=AsyncMock(), text=None, document=None, successful_payment=None, caption=None)
    update = SimpleNamespace(effective_user=SimpleNamespace(id=1), effective_message=msg,
                             effective_chat=SimpleNamespace(type="private", id=1),
                             pre_checkout_query=None, callback_query=None, edited_message=None)
    content = b"print('v2')"
    bot = SimpleNamespace(bot=AsyncMock())
    bot.bot.get_file.return_value = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(content)))

    async def send(text=None, document=None):
        msg.text, msg.document = text, document
        await cabinet.handle(update, bot)
        return msg.reply_text.await_args

    # 1.x named scripts after the file; uploading it again updates instead of "Name already in use".
    doc = SimpleNamespace(file_size=len(content), file_name="deadcheck_bot.py", file_id="f")
    done = await send(document=doc)
    assert "New version saved" in done.args[0]
    spec = json.loads(svc.accounts.app(1, key)["spec"])
    folder = svc.engine.root / key / spec["_revision"]
    assert (folder / "deadcheck_bot.py").read_text() == "print('v2')" and (folder / "requirements.txt").exists()
    assert len(svc.accounts.apps(1)) == 1
    detail = await send(f"/show {key}")
    buttons = [b.callback_data for row in detail.kwargs["reply_markup"].inline_keyboard for b in row]
    assert {"source " + key, "pip " + key} <= set(buttons)
    await send(f"/source {key}")
    assert "not valid Python" in (await send("ok thanks")).args[0]
    await send("print('pasted')")
    spec = json.loads(svc.accounts.app(1, key)["spec"])
    assert (svc.engine.root / key / spec["_revision"] / "deadcheck_bot.py").read_text() == "print('pasted')"
    await send(f"/pip {key}")
    await send("python-telegram-bot==21.6, httpx")
    spec = json.loads(svc.accounts.app(1, key)["spec"])
    assert (svc.engine.root / key / spec["_revision"] / "requirements.txt").read_text().split() == [
        "x", "python-telegram-bot==21.6", "httpx"]


async def test_bot_git_source_skips_tests_and_asks_for_entry(svc):
    repo = {"vkthief/vkthief.py": "print(1)", "vkthief/test_vkthief.py": "", "vkthief/requirements.txt": "x"}

    async def fetch(git):
        return tarball(repo)

    svc.fetch = fetch
    key = (await svc.create(1, dict(name="vkthief", kind="python", files={"main.py": "print(0)"})))["id"]
    cabinet = Cabinet(svc, "@support")
    msg = SimpleNamespace(reply_text=AsyncMock(), text=None, document=None, successful_payment=None, caption=None)
    update = SimpleNamespace(effective_user=SimpleNamespace(id=1), effective_message=msg,
                             effective_chat=SimpleNamespace(type="private", id=1),
                             pre_checkout_query=None, callback_query=None, edited_message=None)

    async def send(text):
        msg.text = text
        update.callback_query = None
        await cabinet.handle(update, SimpleNamespace(bot=AsyncMock()))
        return msg.reply_text.await_args

    # test_*.py is never the entry, so the only script is chosen without asking.
    await send(f"/source {key}")
    done = await send("https://github.com/me/py-apps/tree/main/vkthief")
    assert "New version saved" in done.args[0]
    assert json.loads(svc.accounts.app(1, key)["spec"])["entry"] == "vkthief.py"
    # Two candidates: buttons, and the typed file name finishes the update.
    repo.update({"other/bot.py": "", "other/worker.py": "", "third/a.py": "", "third/b.py": ""})
    await send(f"/source {key}")
    ask = await send("https://github.com/me/py-apps/tree/main/other")
    assert "Which file starts" in ask.args[0]
    names = [b.text for row in ask.kwargs["reply_markup"].inline_keyboard for b in row]
    assert names[:2] == ["bot.py", "worker.py"]
    assert "Choose one of" in (await send("nope.py")).args[0]
    await send("worker.py")
    spec = json.loads(svc.accounts.app(1, key)["spec"])
    assert spec["entry"] == "worker.py" and spec["git"]["path"] == "other"
    # A button works as well.
    await send(f"/source {key}")
    await send("https://github.com/me/py-apps/tree/main/third")
    edit = AsyncMock()
    update.callback_query = SimpleNamespace(answer=AsyncMock(), edit_message_text=edit, data=f"entry {key} 0")
    msg.text = None
    await cabinet.handle(update, SimpleNamespace(bot=AsyncMock()))
    assert json.loads(svc.accounts.app(1, key)["spec"])["entry"] == "a.py"
