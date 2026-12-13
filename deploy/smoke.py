"""Opt-in Linux CI smoke test against a disposable Docker daemon, no Telegram."""
import asyncio
import tempfile
from pathlib import Path

import httpx

from saas.accounts import Accounts
from saas.engine import Engine, network
from saas.service import Service


async def main() -> None:
    """Run real Python, npm and catalog containers, then clean up."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        accounts = Accounts(root, set(), (250, 650))
        accounts.register(1)
        engine = Engine(root, {"demo": "python:3.13-slim"}, False, "runc")
        service = Service(accounts, engine, "apps.example.org", "api.example.net")
        await engine.check()
        projects = [
            dict(name="web", kind="python", port=8082, files={
                "main.py": "from http.server import test, SimpleHTTPRequestHandler; test(SimpleHTTPRequestHandler, port=8082, bind='0.0.0.0')"}),
            dict(name="node", kind="npm", port=8082, files={
                "package.json": '{"name":"demo","version":"1.0.0","scripts":{"start":"node index.js"}}',
                "index.js": "require('http').createServer((req,res)=>res.end('OK')).listen(8082,'0.0.0.0')"}),
            dict(name="image", kind="docker", image="demo"),
        ]
        try:
            for project in projects:
                key = (await service.create(1, project))["id"]
                try:
                    await service.action(1, key, "start")
                    if "port" in project:
                        row = accounts.app(1, key)
                        url = f"http://{network(row['slot'])[2]}:8082/"
                        async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
                            for _ in range(30):
                                try:
                                    result = await client.get(url)
                                    result.raise_for_status()
                                    break
                                except httpx.TransportError:
                                    await asyncio.sleep(0.5)
                            else:
                                raise AssertionError(await engine.logs(key))
                        assert key in await engine.running()
                        assert (await engine.stats(key))["pids"] > 0
                finally:
                    await service.action(1, key, "delete")
                assert key not in await engine.running()
        finally:
            await engine.client.aclose()
            accounts.db.close()


if __name__ == "__main__":
    asyncio.run(main())
