"""Launch one worker with Telegram polling, ASGI and the quota watchdog."""
import asyncio
import fcntl
import json
import logging
import os
from pathlib import Path

import uvicorn

from .accounts import Accounts
from .api import API
from .bot import Cabinet, application
from .engine import Engine
from .service import Service


async def main() -> None:
    """Fail closed on conflicting workers or missing Docker features."""
    env = os.environ
    root = Path(env.get("DATA_DIR", "/srv/pymanager"))
    if not root.is_absolute():
        raise ValueError("DATA_DIR must be an absolute host path")
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "service.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    full = {int(uid) for uid in env.get("FULL_ACCESS_IDS", "").split(",") if uid.strip()}
    prices = int(env.get("PRO_STARS", "250")), int(env.get("SCALE_STARS", "650"))
    pilot = {int(uid) for uid in env.get("PILOT_IDS", "").split(",") if uid.strip()}
    accounts = Accounts(root, full, prices, pilot)
    api_port = int(env.get("API_PORT", "8080"))
    images = json.loads(env.get("IMAGES_JSON") or "{}")
    if not isinstance(images, dict) or not all(isinstance(v, str) for v in images.values()):
        raise ValueError("Expected IMAGES_JSON mapping aliases to image names")
    postgres = None
    if env.get("PG_ADMIN_PASSWORD"):
        from .pg import Postgres
        postgres = Postgres(env.get("PG_ADMIN_HOST", "127.0.0.1"), int(env.get("PG_ADMIN_PORT", "5432")),
                            env.get("PG_ADMIN_USER", "postgres"), env["PG_ADMIN_PASSWORD"],
                            env.get("PG_ADMIN_DB", "postgres"))
    engine = Engine(root, images, env.get("ALLOW_EGRESS") == "1", env.get("APP_RUNTIME", "runc"),
                    env.get("PG_CONTAINER", "") if postgres else "")
    service = Service(accounts, engine, env.get("APP_DOMAIN", ""), env.get("API_HOST", ""),
                      int(env.get("MAX_RUNNING", "32")),
                      caddy_admin=env.get("CADDY_ADMIN_URL") or "http://127.0.0.1:2019",
                      caddy_listen=env.get("CADDY_LISTEN", ""), postgres=postgres,
                      api_port=api_port, dashboard_url=env.get("DASHBOARD_URL", ""))
    await engine.check()
    bot = application(env["BOT_TOKEN"], Cabinet(service, env["PAYMENT_SUPPORT"], env.get("TERMS_URL", "")))
    server = uvicorn.Server(uvicorn.Config(
        API(service, env.get("METRICS_TOKEN", ""),
            {int(uid) for uid in env.get("OPERATOR_IDS", "").split(",") if uid.strip()},
            env.get("BOT_USERNAME", ""), bool(env.get("TERMS_URL"))), host="127.0.0.1", port=api_port,
        access_log=False, lifespan="off", ws="none", limit_concurrency=64))
    async with bot:
        await bot.start()
        watcher = asyncio.create_task(service.watch())
        workers = [watcher, asyncio.create_task(service.monitor())]
        try:
            await bot.updater.start_polling(allowed_updates=["message", "callback_query", "pre_checkout_query"])
            await server.serve()
        finally:
            if bot.updater.running:
                await bot.updater.stop()
            await bot.stop()
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            await engine.client.aclose()
            accounts.db.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(main())
