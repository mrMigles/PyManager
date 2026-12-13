# PyManager repository guidelines

## Architecture and ownership

PyManager 2.0 is a single deployment. The 1.x bot (`main.py`, `pgdb.py`) was removed; `saas/migrate.py` and `deploy/legacy_running.py` remain only to import its data.

- `saas/__main__.py` starts the single Linux controller, polling, HTTP server and background jobs. `saas/accounts.py` owns SQLite schema, identity, sessions, plan entitlements, the UTC runtime ledger, Stars payments, app databases and revisions.
- `saas/service.py` owns tenant-scoped lifecycle operations, limits, revision staging, Git sync, rollback, PostgreSQL provisioning, Caddy router configuration, reconciliation and metrics. Keep Docker requests and app specification validation in `saas/engine.py`, PostgreSQL administration in `saas/pg.py` and archive or tree staging in `saas/sources.py`.
- `saas/api.py` serves the ASGI API and the explicit asset list under `saas/web/`. `saas/bot.py` handles private Telegram interactions. Route both surfaces through the same service methods. Keep the browser console dependency-free and usable on mobile.
- `saas/migrate.py` imports a 1.x data directory. See `MIGRATION.md` before changing its format.
- `Dockerfile` and `docker-compose.yml` define the only image and stack: `postgres`, `pg-backup`, `control` and `router`. `deploy/worker.nft` holds the host firewall. The Portainer job in `.github/workflows/build-and-deploy.yml` deploys the stack only when the `AUTO_DEPLOY` repository variable is `true`.

## Invariants

- Obtain the tenant ID from authenticated credentials or a private Telegram update. Scope reads and mutations, including source, logs, metrics and history. Recheck ownership under the lifecycle lock. Foreign app IDs return 404. Treat pilot admission, full plan grants and operator visibility as separate permissions.
- Enforce limits in the service, including on restart and migration. Free defaults to one app and three container-hours per UTC day. Settle runtime once after confirmed shutdown. Preserve usage across deletes and restarts. Keep successful Telegram charges idempotent.
- Validate source paths and runtime options before staging files. Never run tenant code, Git, pip or npm on the controller; copy revisions into `/app` inside the app container. Never pass PostgreSQL admin credentials or the bot token to apps. Preserve generated Docker names, per-app networks, resource caps, non-root execution and read-only mounts. Keep Docker and Caddy administrative access out of tenant containers.
- Keep secrets out of logs, API responses, web storage, sample data and commits. Render user-controlled text safely. Keep the UI and Telegram controls consistent when changing plans or lifecycle behavior.
- Keep SQLite transactions short and synchronous. Never await inside a transaction. Preserve the single-controller lock and provide additive schema changes for existing databases.
- Preview migrations by default. Import only from a reviewed, read-only snapshot into an explicit owner account. Do not infer liveness from autostart, copy the host environment, modify legacy data or activate duplicate consumers. Test rollback and repeat runs.
- Store runtime state outside the repository. The controller uses `/srv/pymanager` at the same path on host and controller. Apps get only their own `/app` folder and, when enabled, their own database credentials. Never commit snapshots, real user IDs, secrets, logs, databases, virtual environments or generated data.

## Development and validation

Target Python 3.12+. Use four spaces. Use snake_case for functions and variables, PascalCase for classes, uppercase constants, and type hints and short English docstrings on public helpers. Avoid unrelated formatting changes.

- Create a development environment with `python -m venv .venv`, activate it and run `python -m pip install -r requirements-dev.txt`. Runtime requirements are in `requirements.txt`.
- Run `python -m pytest -v` before submitting. Focused checks include `python -m pytest tests/test_saas.py tests/test_migrate.py -v`.
- Use pytest-asyncio and temporary storage. Tests use the fake worker, fake PostgreSQL and HTTPX ASGI transport. Exercise cross-tenant denial, quotas, failure recovery and hostile paths without real customer data or network calls.
- For UI changes run `node tests/console.cjs` with Playwright and Chromium installed. Use `CHROME_CHANNEL=chrome` for installed Chrome. Check desktop and mobile layouts and update `SAAS.md` when controls or configuration change.
- Validate the stack with `docker compose -f docker-compose.yml config --quiet` using dummy `BOT_TOKEN`, `OWNER_ID` and `PG_ADMIN_PASSWORD`. Run `python -m deploy.smoke` as root only on a disposable Linux Docker host with the required images preloaded. Production migration, live payments and deployment are separate operational actions.

## Changes and review

Use scoped Conventional Commits such as `feat:`, `fix:` or `refactor:`. Explain affected surfaces, backward compatibility, configuration, migration and rollback in the PR. Link relevant issues and report test results and checks that could not run. Include screenshots for visible console or Telegram changes and use synthetic data. Preserve unrelated work in the checkout.
