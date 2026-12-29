# PyManager 2.0 operations

One controller process handles Telegram polling, the web console and API, SQLite and Docker reconciliation. Every app runs in its own container. The stack is `docker-compose.yml`, deployed through Portainer; installation and the move from 1.x are in [MIGRATION.md](MIGRATION.md).

## Plans

| Plan | Saved apps | CPU per app | RAM per app | Shared daily runtime | Price per 30 days |
| --- | ---: | ---: | ---: | --- | --- |
| Free | 1 | 0.25 | 256 MiB | 3 container-hours | Free |
| Pro | 10 | 0.5 | 512 MiB | Unlimited | 250 Stars |
| Scale | 20 | 1 | 1 GiB | Unlimited | 650 Stars |
| Full access list (owner) | 50 | 1 | 1 GiB | Unlimited | Free |

Free accounts have one saved app and three hours of runtime per UTC day. Existing accounts over the limit retain their files. Only the oldest app can start until they reduce their count or upgrade. Accounting includes startup and dependency installation. Stopping, deleting or replacing a container preserves today's usage. The clock resets at 00:00 UTC. Apps remain stopped until the user starts them again. The watchdog checks approximately every five seconds. Docker delays or controller outages can extend runtime and charge time through the next observation of an exit. Host capacity is shared and limits simultaneous starts across plans.

A tier change stops affected apps to avoid retaining obsolete resource limits. Restart them to apply the new plan. After a downgrade, excess apps remain listed and can be deleted. Only the oldest slots up to the new limit can start. Keep your original source files.

## Configuration

Set these as environment variables of the Portainer stack. Only `BOT_TOKEN`, `OWNER_ID` and `PG_ADMIN_PASSWORD` are required.

| Variable | Default | Meaning |
| --- | --- | --- |
| `BOT_TOKEN` | — | Telegram bot token |
| `OWNER_ID` | — | Owner's Telegram ID. Default for the three lists below |
| `FULL_ACCESS_IDS` | `OWNER_ID` | Comma-separated IDs with the free full plan |
| `OPERATOR_IDS` | `OWNER_ID` | IDs that see the Worker dashboard |
| `PILOT_IDS` | `OWNER_ID` | IDs allowed to sign up. Empty admits **every** Telegram user |
| `PG_ADMIN_USER`, `PG_ADMIN_PASSWORD` | `postgres`, — | PostgreSQL superuser. Never passed to apps |
| `PG_HOST_PORT` | `5433` | Loopback port the controller uses to reach PostgreSQL |
| `API_PORT` | `8070` | Loopback port of the console and API (the code defaults to 8080) |
| `ALLOW_EGRESS` | `1` | Outbound HTTP/HTTPS to public addresses for apps |
| `MAX_RUNNING` | `32` | Running containers across all users |
| `API_HOST`, `APP_DOMAIN` | — | Console hostname and wildcard app domain, see below |
| `DASHBOARD_URL` | `https://mrmigles.xyz:8443/` | HTTPS address the bot's **Web dashboard** button opens. Defaults to `https://API_HOST/` in code |
| `BOT_USERNAME`, `TERMS_URL`, `PAYMENT_SUPPORT`, `PRO_STARS`, `SCALE_STARS` | — | Sales through Telegram Stars, off without `TERMS_URL` |
| `IMAGES_JSON`, `APP_RUNTIME`, `METRICS_TOKEN` | — | Approved images, container runtime, Prometheus token |

Keep ports 8070 (`API_PORT`, console and API), 8081 (router), 2020 (router admin) and the PostgreSQL port private. Send `/start` to the bot, upload a `.py` file with caption `hello`, press Start, then check Logs. In an app, **Env** lists stored variables and the names its source reads (`os.getenv`, `os.environ`, `process.env`); tap one and send a value, `-` removes it, **Add** takes `NAME=value` lines. Saving restarts a running app. Values of names containing TOKEN, KEY, SECRET, PASS or AUTH are masked. **Logs** has Refresh and Download (last 5000 lines). `/token` rotates the API secret and `/revoke` disables it.

## Browser console

Open http://127.0.0.1:8070/ locally or the HTTPS API hostname after configuring Caddy. The Python service serves the responsive console and API together. No frontend build, CDN or separate web container is needed.

- Press **Web dashboard** in the bot (or send `/web`) for a button that signs you in once within two minutes. This requires `DASHBOARD_URL` or `API_HOST`. The URL fragment is cleared before use. The browser then keeps an HttpOnly, SameSite=Strict session cookie for 30 days (stored in SQLite, so controller restarts keep it; up to five browsers per user). Requests signed by the cookie must carry `X-PyManager: 1`. Alternatively paste a token from `/token` on the sign-in page; a pasted token stays in memory and disappears on reload. Sign out ends the browser session. A pasted API key remains valid for automation until rotated or revoked. Both `/token` and `/revoke` invalidate outstanding links and sessions.
- Overview shows app slots, time left, CPU and memory. Applications supports search, filtering, code entry, multiple text files, folder import and approved images. An app page shows live logs (Pause, Refresh, Download of the last 5000 lines, Copy) and an Environment table: Set, Edit or Remove a variable at any time; a running app restarts to apply it (`GET`/`PATCH /v1/apps/{id}/env`). Use Settings on a stopped app to rename it, change its port or patch environment variables in bulk. Unlisted keys are preserved. Use `-KEY` to remove a value. **Update source** saves new code as a version at any time and keeps the name, environment, database, port and `/app`; with *Keep the other files* only the given files change, otherwise files or a GitHub repository replace the project (`PUT /v1/apps/{id}/source` with `files` or `git`, optional `kind`, `entry`, `overlay`). `POST /v1/apps/{id}/packages {"packages": [...]}` adds pip requirements as a new version.
- Monitoring charts aggregate usage over 15, 30, 60 or 120 minutes. Open an application for scoped charts, process count and logs. Sampling runs independently of the Prometheus endpoint. History is kept in memory for up to 360 samples or two hours. Refresh runs every ten seconds in an active tab. The controller does not persist logs across manual stops.
- Set BOT_USERNAME to your public bot username for a checkout link on the Plans screen. Payment confirmation remains inside Telegram.
- OPERATOR_IDS is a separate comma-separated list of Telegram IDs for the read-only Worker dashboard. It reports capacity, account counts, resource history, sampling and controller errors across tenants without exposing their app names, source or credentials. Include operators in PILOT_IDS when applicable. FULL_ACCESS_IDS alone does not grant operator access.
- Browser tests use synthetic data. With Playwright and its Chromium browser available, run `node tests/console.cjs` from the project root. Set CHROME_CHANNEL=chrome to run installed Chrome.

## Public URLs through the host's Caddy

The host's Caddy terminates TLS. The stack's `router` container maps `<app-id>.APP_DOMAIN` to app networks over plain HTTP on `127.0.0.1:8081`. The controller replaces the router's whole configuration through its admin API on `127.0.0.1:2020` (`CADDY_ADMIN_URL`, `CADDY_LISTEN`) and never touches the host Caddy. The Caddyfile block is in [MIGRATION.md](MIGRATION.md#public-urls-optional-can-be-done-later). Its `ask` endpoint only allows the API host and running apps that publish a port. A running app with a port gets `https://<app-id>.APP_DOMAIN`; it must listen on 0.0.0.0 and the injected `PORT`. The link is public, so the app must authenticate its users. Use a separate registrable domain for untrusted websites.

## Runtimes, storage and isolation

- Python uses `main.py` (or the chosen entry file) and optional `requirements.txt`. npm uses `package.json`, a start script and optional `package-lock.json`. Uploads from Telegram or the console are UTF-8 text, at most 128 files and 512 KiB. Git apps and imports may contain binary files, up to 5000 files and 100 MiB.
- **Git**: `/git name https://github.com/owner/repo[/tree/branch/folder] [entry.py | npm] [port]`, the console, or `"git": {"url": …}` in the API. The controller downloads the public repository archive over HTTPS and unpacks it without links. It never runs Git, pip, npm or app code.
- **Bot source updates**: sending a `.py` or `.zip` named like an existing app (or with its name as caption) updates that app instead of creating one. A `.py` replaces only the entry file. In an app, 🔀 Source takes a file, pasted Python code or a GitHub link with an optional entry file, and 📦 Pip adds packages to `requirements.txt`. A running app restarts on the new version. Python apps find console scripts installed by pip (for example `deno` for yt-dlp) on `PATH`.
- **Versions**: every upload, replacement, sync and import creates a version. The newest five and the selected one are kept. Switching restarts a running app.
- **Persistent storage**: each app has a folder at `/srv/pymanager/<app-id>/app`, mounted read-write at `/app` (`/data` for Docker images) and owned by UID 10001. When a container starts with a version that differs from the last one it copied, it copies the version over `/app` itself, inside the sandbox. Files the app wrote are kept; a new version overwrites only the files it ships. Python packages are cached in `/app/.pymanager` until `requirements.txt` changes. Disk usage is not limited; watch the host's free space.
- **PostgreSQL**: with DB on, the controller creates a role and database `pm_<app-id>` on first start and passes `PG_HOST=postgres`, `PG_PORT`, `PG_DATABASE`, `PG_USERNAME` and `PG_PASSWORD`. The PostgreSQL container joins only that app's network at its `.6` address, and `worker.nft` admits only TCP 5432 to it. Deleting an app drops databases the controller created; imported databases are kept.
- Outbound access follows `ALLOW_EGRESS` and `worker.nft`: public IPv4 HTTP/HTTPS and IPv4 TCP 443 on the Docker host. All apps can reach host HTTPS virtual hosts; each service must authenticate requests. Other host ports and private networks remain blocked, except the app-specific PostgreSQL connection. Restart apps to apply Docker network configuration changes; host firewall rule changes apply immediately.
- For Docker, preload a trusted image and set, for example, `IMAGES_JSON='{"web":"registry.example.net/team/web:1.0"}'`. Users select an alias with `/docker demo web 8080`. The image must run as 10001:10001 with a read-only root filesystem and no declared volumes.
- Each app has 96 PIDs, no Linux capabilities, no-new-privileges, a read-only root, a 192 MiB `/tmp` and bounded Docker logs. A manual stop or restart removes the container and its logs. A natural exit keeps logs until the next lifecycle action.
- **The controller's Docker socket grants host-level authority.** App containers never receive the socket, controller credentials or other paths. Standard containers still share the host kernel with everything else on it. Before admitting untrusted users, test a sandbox runtime such as gVisor via `APP_RUNTIME=runsc`, and verify that an app cannot reach host services other than the explicitly allowed HTTPS port, metadata, private networks or other apps (except its own PostgreSQL connection).

## HTTP API

Send `Authorization: Bearer <token>` with every tenant request. The server derives ownership from the token. The following commands use a token stored in the shell variable `TOKEN`.

```sh
BASE=http://127.0.0.1:8070
curl -fsS -H "Authorization: Bearer $TOKEN" "$BASE/v1/me"
curl -fsS -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"name":"hello","kind":"python","files":{"main.py":"print(42)"}}' "$BASE/v1/apps"
# Set ID to the returned id.
curl -fsS -X POST -H "Authorization: Bearer $TOKEN" "$BASE/v1/apps/$ID/start"
curl -fsS -H "Authorization: Bearer $TOKEN" "$BASE/v1/apps/$ID/logs"
```

| Method | Path | Result |
| --- | --- | --- |
| GET | `/v1/me` | Plan, remaining seconds, apps, image aliases and egress |
| GET, POST | `/v1/apps` | List or create a stopped app |
| GET, PUT, PATCH, DELETE | `/v1/apps/{id}` | Read metadata, replace, patch settings on a stopped app, or remove it |
| POST | `/v1/apps/{id}/start`, `/stop`, `/restart` | Control runtime |
| GET | `/v1/apps/{id}/logs`, `/stats` | Recent output or live CPU cores, memory bytes and PIDs |
| POST | `/v1/apps/{id}/sync` | Download a Git app again as a new version |
| GET | `/v1/apps/{id}/revisions` | Stored versions, newest first |
| POST | `/v1/apps/{id}/rollback` | Switch to `{"revision": "…"}` |

PATCH accepts a subset of `name`, `port`, `env`, `postgres` and `git`. A null port disables public routing. Null environment values delete keys. GET `/v1/dashboard` includes tenant history and plans. GET `/v1/worker` requires operator access.

Create and replace accept the same full JSON document. Required fields are `name`, `kind` and one of `files` (Python or npm), `git` (`{"url", "branch", "path"}`) or `image` (Docker alias). Optional fields are `entry`, `port` (1024–65535), `env` (string map) and `postgres` (boolean). PUT replaces all source and environment variables as a new version. Responses omit source and environment values. A failed write leaves the old revision selected. HTTP 401 indicates invalid credentials, 404 covers missing or foreign apps, 409 signals a state conflict, 429 means exhausted quota and 503 indicates unavailable capacity or runtime.

## Billing and monitoring

Set a versioned HTTPS `TERMS_URL` and a monitored `PAYMENT_SUPPORT` contact before selling passes. Review prices first. Users open `/plans`, accept terms and purchase using Telegram Stars. These are prepaid 30-day passes with manual renewal. Renewal extends the same plan. Switching requires waiting for expiration. Only a verified successful payment credits a pass. The invoice and Telegram charge ID are persisted together. Test checkout, duplicate delivery, renewal, expiration and support with Telegram's test environment before going live. Monitor uncredited payments. Reconcile missing updates and refunds manually with Telegram receipts and the invoices ledger. Automatic refunds and recurring billing are not implemented.

Use `/healthz` for liveness of reconciliation. Set `METRICS_TOKEN` to an independent long random secret for Prometheus scraping at `/metrics` with bearer auth. Metrics include worker capacity, active containers, users, state counts, failed checks, last successful reconciliation and per-app CPU cores, memory bytes, PIDs and sample success. Sampling runs every 20 seconds plus collection time with four concurrent requests. Suggested alerts include a stale last success over 30 seconds, failed samples and active capacity above 85%. Use external Prometheus storage for longer retention.

Back up `/srv/pymanager` (SQLite database, versions and `/app` folders) together, ideally with the controller stopped. `pg-backup` dumps PostgreSQL nightly to `/root/volumes/py-pg-backups`. The database contains plaintext app environment values and payment metadata. Protect the volume and backups. Use one controller per database. Stopping Compose does **not** stop separately managed app containers. Stop apps before maintenance or decommissioning. The controller needs to be running for quota enforcement. Audit orphaned containers and networks with the `io.pymanager.saas` label.

## Development

Run `pytest -v` with the development requirements. On a disposable Linux Docker host with the two runtime images pulled, run `sudo python -m deploy.smoke` to test all three runtimes with real containers. Never run it on the production host. `node tests/console.cjs` checks the console with Playwright.
