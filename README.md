# PyManager 🤖🧰

Host Python, Node.js and approved Docker image apps from Telegram, a web console or an HTTP API. Every app runs in its own Docker container: unprivileged user, read-only root, no capabilities, CPU, memory and PID limits, and a private network. The controller never runs user code, pip or npm itself.

![PyManager](image.png)

## Features

- **Apps from Telegram or the console**: send a `.py` file or a UTF-8 `.zip` (`main.py` or `package.json` at the root), or create one in the web console.
- **GitHub apps**: `/git name https://github.com/owner/repo[/tree/branch/folder] [entry.py | npm] [port]`. **Sync from Git** downloads the branch again as a new version and restarts a running app. Public repositories only.
- **Versions and rollback**: the last five versions of every app are kept. Switching versions restarts a running app.
- **Persistent files**: each app has a working directory at `/app` (`/data` for Docker image apps) that survives restarts and updates. A new version only overwrites the files it ships. Python dependencies are cached there until `requirements.txt` changes.
- **PostgreSQL per app**: turn on **DB** and the app receives `PG_HOST`, `PG_PORT`, `PG_DATABASE`, `PG_USERNAME` and `PG_PASSWORD` for its own database. Only that app's network can reach the server, on port 5432.
- **Environment variables, logs, live CPU, memory and process charts**, a worker dashboard for operators and Prometheus metrics.
- **Accounts and plans**: the owner (`OWNER_ID`) gets the full plan. Other Telegram users can be admitted through `PILOT_IDS` and buy Pro or Scale passes with Telegram Stars when `TERMS_URL` is set.
- **Public URLs**: an app with a port gets `https://<app-id>.<APP_DOMAIN>` through your existing Caddy.

## Deploy

One Compose stack, `docker-compose.yml`, deployed by Portainer: `postgres`, `pg-backup` (nightly `pg_dumpall`), `control` (bot, console, API and Docker reconciliation) and `router` (loopback proxy for public app URLs). The image is `ghcr.io/mrmigles/py-manager`.

Host preparation, the Portainer stack, the Caddy block and moving from the 1.x bot are described step by step in [MIGRATION.md](MIGRATION.md). Day-to-day operation, limits, security notes and the HTTP API are in [SAAS.md](SAAS.md).

## Bot commands

- `/menu` — your apps with Start, Stop, Restart, Logs, Stats, Sync from Git, Versions, DB on/off and Delete
- `/git name url [entry.py | npm] [port]` — create an app from GitHub
- `/docker name image-alias [port]` — run an approved image
- `/web` — one-time sign-in link for the web console (requires `API_HOST`)
- `/token`, `/revoke` — API token
- `/plans`, `/paysupport`, `/terms`

## Development

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -v
```

`python -m deploy.smoke` starts real containers and must only run as root on a disposable Docker host, as the CI `test` job does. `node tests/console.cjs` checks the web console with Playwright.
