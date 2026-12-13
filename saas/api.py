"""Small ASGI JSON API served on loopback by Uvicorn."""
import json
import logging
import secrets
from dataclasses import asdict
from pathlib import Path
from urllib.parse import parse_qs

from .accounts import Problem, digest
from .service import Service


class API:
    """Expose tenant actions with bearer auth and independent metrics credentials."""

    def __init__(self, service: Service, metrics_token: str, operators: set[int] | None = None,
                 bot_username: str = "", sales: bool = False):
        self.operators = operators or set()
        self.bot_username, self.sales = bot_username.lstrip("@"), sales
        root = Path(__file__).parent / "web"
        self.assets = {url: ((root / name).read_bytes(), mime) for url, name, mime in [
            ("/", "index.html", b"text/html; charset=utf-8"),
            ("/app.js", "app.js", b"text/javascript; charset=utf-8"),
            ("/favicon.ico", "icon.svg", b"image/svg+xml"),
            ("/app.css", "app.css", b"text/css; charset=utf-8"),
        ]}
        self.service = service
        self.metrics_token = metrics_token

    async def _body(self, receive):
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] != "http.request":
                raise Problem("Incomplete request")
            body.extend(event["body"])
            if len(body) > 1024 * 1024:
                raise Problem("Request too large", 413)
            if not event.get("more_body"):
                break
        try:
            spec = json.loads(body.decode())
            json.dumps(spec, ensure_ascii=False).encode()
        except (ValueError, RecursionError) as exc:
            raise Problem("Invalid JSON") from exc
        return spec

    async def _dispatch(self, scope, receive):
        service = self.service
        path, method = scope["path"], scope["method"]
        auth = dict(scope["headers"]).get(b"authorization", b"").decode("latin1")
        if path == "/healthz" and method == "GET":
            if service.last_ok is None or service.clock() - service.last_ok > 30:
                raise Problem("Reconciliation unavailable", 503)
            return 200, {"status": "ok"}
        if path == "/caddy/ask" and method == "GET":
            domain = parse_qs(scope.get("query_string", b"").decode("latin1")).get("domain", [""])[0]
            if not service.allows_certificate(domain):
                raise Problem("Unknown domain", 404)
            return 200, {"domain": domain}
        if path == "/metrics" and method == "GET":
            if not self.metrics_token or not secrets.compare_digest(
                    auth.encode(), ("Bearer " + self.metrics_token).encode()):
                raise Problem("Invalid metrics token", 401)
            return 200, service.metrics()
        now = service.clock()
        if path == "/v1/session" and method == "POST":
            body = await self._body(receive)
            if not isinstance(body, dict) or not isinstance(body.get("ticket"), str):
                raise Problem("Invalid sign-in request")
            return 200, {"token": service.accounts.exchange(body["ticket"], now)}
        uid = service.accounts.authenticate(auth, now)
        if path == "/v1/session" and method == "DELETE":
            service.accounts.sessions.pop(digest(auth.partition(" ")[2]), None)
            return 200, {"signed_out": True}
        if path == "/v1/dashboard" and method == "GET":
            data = service.cabinet(uid)
            keys = {a["id"] for a in data["apps"]}
            data.update(now=int(now), operator=uid in self.operators, bot=self.bot_username,
                        sales=self.sales, public=bool(service.domain),
                        healthy=service.last_ok is not None and now - service.last_ok <= 30,
                        plans={k: asdict(v) for k, v in service.accounts.plans.items() if k != "full"},
                        history=[[ts, {k: sample[k] for k in keys if k in sample}]
                                 for ts, sample in service.history if ts >= now - 7200])
            return 200, data
        if path == "/v1/worker" and method == "GET":
            if uid not in self.operators:
                raise Problem("Operator permission required", 403)
            states = dict(service.db.execute("SELECT state,count(*) FROM apps GROUP BY state"))
            return 200, dict(states=states, capacity=service.capacity, last_ok=service.last_ok,
                             active=service.db.execute("SELECT count(*) FROM apps WHERE started IS NOT NULL").fetchone()[0],
                             users=service.db.execute("SELECT count(*) FROM users").fetchone()[0],
                             failures=service.failed_checks, metrics=bool(self.metrics_token),
                             history=[[ts, len(s), sum(bool(v) for v in s.values()),
                                       sum(v.get("cpu_cores") or 0 for v in s.values()),
                                       sum(v.get("memory_bytes") or 0 for v in s.values())]
                                      for ts, s in service.history if ts >= now - 7200])
        if path == "/v1/me" and method == "GET":
            return 200, service.cabinet(uid)
        if path == "/v1/apps" and method == "GET":
            return 200, service.cabinet(uid)["apps"]
        if method == "POST" and path == "/v1/apps":
            return 201, await service.create(uid, await self._body(receive))
        match method, path.split("/"):
            case "PATCH", ["", "v1", "apps", key]:
                return 200, await service.configure(uid, key, await self._body(receive))
            case "PUT", ["", "v1", "apps", key]:
                return 200, await service.create(uid, await self._body(receive), replace=key)
            case "GET", ["", "v1", "apps", key]:
                return 200, service.view(service.accounts.app(uid, key))
            case "DELETE", ["", "v1", "apps", key]:
                return 200, await service.action(uid, key, "delete")
            case "POST", ["", "v1", "apps", key, ("start" | "stop" | "restart") as action]:
                return 200, await service.action(uid, key, action)
            case "POST", ["", "v1", "apps", key, "sync"]:
                return 200, await service.sync(uid, key)
            case "GET", ["", "v1", "apps", key, "revisions"]:
                return 200, service.revisions(uid, key)
            case "POST", ["", "v1", "apps", key, "rollback"]:
                body = await self._body(receive)
                return 200, await service.rollback(uid, key, body.get("revision") if isinstance(body, dict) else None)
            case "GET", ["", "v1", "apps", key, ("logs" | "stats") as action]:
                return 200, await service.action(uid, key, action)
        raise Problem("Route not found", 404)

    async def __call__(self, scope, receive, send):
        if scope["method"] == "GET" and scope["path"] in self.assets:
            body, mime = self.assets[scope["path"]]
            await send(dict(type="http.response.start", status=200, headers=[
                (b"content-type", mime), (b"cache-control", b"no-store"),
                (b"referrer-policy", b"no-referrer"), (b"x-content-type-options", b"nosniff"),
                (b"content-security-policy", b"default-src 'self'; frame-ancestors 'none'; "
                                             b"base-uri 'none'; object-src 'none'; form-action 'none'")]))
            await send(dict(type="http.response.body", body=body))
            return
        try:
            status, result = await self._dispatch(scope, receive)
        except Problem as exc:
            status, result = exc.status, {"error": str(exc)}
        except Exception:
            logging.exception("API request failed")
            status, result = 500, {"error": "Internal error"}
        metrics = isinstance(result, str)
        data = result.encode() if metrics else json.dumps(result).encode()
        await send(dict(type="http.response.start", status=status, headers=[
            (b"content-type", b"text/plain; version=0.0.4" if metrics else b"application/json"),
            (b"cache-control", b"no-store")]))
        await send(dict(type="http.response.body", body=data))
