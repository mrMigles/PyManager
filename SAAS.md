# PyManager SaaS worker

Run this as a **private pilot on a dedicated Linux VM**. A single Python process handles Telegram polling, HTTP, SQLite and Docker reconciliation. Caddy is optional. No Kubernetes, Redis, PostgreSQL or monitoring server is required. Keep the legacy bot and its credentials on a different host.

## Plans

| Plan | Saved apps | CPU per app | RAM per app | Shared daily runtime | Price per 30 days |
| --- | ---: | ---: | ---: | --- | --- |
| Free | 1 | 0.25 | 256 MiB | 3 container-hours | Free |
| Pro | 10 | 0.5 | 512 MiB | Unlimited | 250 Stars |
| Scale | 20 | 1 | 1 GiB | Unlimited | 650 Stars |
| Full access list | 20 | 1 | 1 GiB | Unlimited | Free |

Free accounts have one saved app and three hours of runtime per UTC day. Existing accounts over the limit retain their files. Only the oldest app can start until they reduce their count or upgrade. Accounting includes startup and dependency installation. Stopping, deleting or replacing a container preserves today's usage. The clock resets at 00:00 UTC. Apps remain stopped until the user starts them again. The watchdog checks approximately every five seconds. Docker delays or controller outages can extend runtime and charge time through the next observation of an exit. Host capacity is shared and limits simultaneous starts across plans.

A tier change stops affected apps to avoid retaining obsolete resource limits. Restart them to apply the new plan. After a downgrade, excess apps remain listed and can be deleted. Only the oldest slots up to the new limit can start. Keep your original source files.

## Bring up a pilot

1. Reserve a dedicated Linux Docker Engine host with API v1.47 support, resource controllers and a local rootful Unix socket. Reserve 10.216.0.0/13 for worker bridges. Check it does not overlap existing routes. Restrict external access to SSH from your management network and optional HTTP/HTTPS. Keep ports 8080 and 2019 private.
2. Review [worker.nft](deploy/worker.nft) for your environment. Load it before starting the worker, persist it across reboots and verify the rules after Docker restarts. Add your own infrastructure and cloud-provider ranges to the deny list. The rules block connections initiated toward the host and between app bridges. Outbound IPv4 HTTP/HTTPS is possible only when Docker egress is also enabled. Docker's embedded DNS needs separate review for your environment.
3. Provision a separate Telegram bot through BotFather. Create a private `.env` next to the Compose file with mode 0600. Set `BOT_TOKEN`, `PAYMENT_SUPPORT` and `PILOT_IDS` to real values. An empty pilot list allows **all** Telegram users. Full access IDs always bypass the pilot list. Both lists contain comma-separated numeric Telegram IDs. Neither grants access to other customers.
4. Pull trusted runtime images on the host. For a small VM, start with `MAX_RUNNING=2` and leave RAM for Docker, Caddy and the controller. The default is 32 running containers, which could consume 32 GiB plus overhead at the highest tier.

```sh
sudo nft -c -f deploy/worker.nft
sudo nft -f deploy/worker.nft
sudo nft list table inet pymanager
sudo install -d -m 0700 /srv/pymanager
docker pull python:3.13-slim
docker pull node:22-bookworm-slim
docker compose -f compose.saas.yml up -d --build
docker compose -f compose.saas.yml logs -f control
curl -fsS http://127.0.0.1:8080/healthz
```

Additional settings for `.env` follow. Omit unused keys.

```dotenv
MAX_RUNNING=2
ALLOW_EGRESS=0
APP_RUNTIME=runc
FULL_ACCESS_IDS=
OPERATOR_IDS=
BOT_USERNAME=
PRO_STARS=250
SCALE_STARS=650
IMAGES_JSON='{}'
TERMS_URL=
METRICS_TOKEN=
API_HOST=
APP_DOMAIN=
```

Start a private chat with `/start`. Upload a UTF-8 Python script with caption `hello`, press Start, then check Logs. A script that immediately exits may take a watchdog cycle to show as exited. Try a second account and confirm the lists are separate. Use `/token` to rotate the API secret and `/revoke` to disable it. Telegram retains chat history, so store the key securely and delete the message.

## Browser console

Open http://127.0.0.1:8080/ locally or the HTTPS API hostname after configuring Caddy. The Python service serves the responsive console and API together. No frontend build, CDN or separate web container is needed.

- Send `/web` in the bot's private chat for a single-use link valid for two minutes. This requires API_HOST. The URL fragment is cleared before use. The resulting session lasts at most eight hours and a new sign-in invalidates the previous browser session. Alternatively paste a token from `/token` on the sign-in page. Credentials stay in memory and disappear on reload. Sign out ends the browser session. A pasted API key remains valid for automation until rotated or revoked. Both `/token` and `/revoke` invalidate outstanding links and sessions.
- Overview shows app slots, time left, CPU and memory. Applications supports search, filtering, code entry, multiple text files, folder import and approved images. Use Settings on a stopped app to rename it, change its port or patch environment variables. Unlisted keys are preserved. Use `-KEY` to remove a value. Replace overwrites the complete project and environment.
- Monitoring charts aggregate usage over 15, 30, 60 or 120 minutes. Open an application for scoped charts, process count and logs. Sampling runs independently of the Prometheus endpoint. History is kept in memory for up to 360 samples or two hours. Refresh runs every ten seconds in an active tab. The controller does not persist logs across manual stops.
- Set BOT_USERNAME to your public bot username for a checkout link on the Plans screen. Payment confirmation remains inside Telegram.
- OPERATOR_IDS is a separate comma-separated list of Telegram IDs for the read-only Worker dashboard. It reports capacity, account counts, resource history, sampling and controller errors across tenants without exposing their app names, source or credentials. Include operators in PILOT_IDS when applicable. FULL_ACCESS_IDS alone does not grant operator access.
- Browser tests use synthetic data. With Playwright and its Chromium browser available, run `node tests/console.cjs` from the project root. Set CHROME_CHANNEL=chrome to run installed Chrome.

## Public HTTPS

Use a dedicated Caddy instance. PyManager replaces its **entire** configuration through the loopback admin API. Set `API_HOST=api.example.net` and `APP_DOMAIN=apps.example.org`. Point the API DNS name and `*.apps.example.org` at the host. Use a separate registrable domain for untrusted websites. Allow inbound TCP 80/443. Run the following command.

```sh
docker compose -f compose.saas.yml --profile https up -d --build
```

Caddy obtains individual certificates. Allow for DNS, certificate issuance and reconciliation delays. A running app that specifies a port gets `https://<app-id>.apps.example.org`. Listen on 0.0.0.0 and the injected PORT. The link is public. Implement authentication in the hosted application. Omitting a port leaves an app private. No Docker host ports are published. Each app receives a dedicated /29 and the host proxy targets its fixed bridge IP. The worker supports 65,535 lifetime app allocations per database. Replacing an app retains its allocation.

## Portainer and an existing host Caddy

`compose.saas.yml` runs the published image `ghcr.io/mrmigles/py-manager-saas` and a `router` Caddy container. When the host already runs its own Caddy on 80/443, that Caddy terminates TLS and the router only maps hostnames to app bridges over plain HTTP on `127.0.0.1:8081`. PyManager replaces the router's whole configuration through its admin API on `127.0.0.1:2020` (`CADDY_ADMIN_URL`, `CADDY_LISTEN`) and never touches the host Caddy on 2019. Keep 8080, 8081 and 2020 free on the host and unreachable from outside.

Add to the host Caddyfile once and reload it. The `ask` endpoint only allows the API host and running apps that publish a port, so Caddy will not issue certificates for arbitrary names.

```caddyfile
{
	on_demand_tls {
		ask http://127.0.0.1:8080/caddy/ask
	}
}

api.example.net {
	reverse_proxy 127.0.0.1:8080
}

*.apps.example.org {
	tls {
		on_demand
	}
	reverse_proxy 127.0.0.1:8081
}
```

Create the stack once in Portainer (Stacks, Add stack, Web editor) with the contents of `compose.saas.yml` and the environment variables from above, including `API_HOST` and `APP_DOMAIN`. Then set the repository variable `SAAS_STACK_NAME` to the stack name. The `deploy-saas` job updates the Compose file on each push to `main` and keeps the stack's variables. It is skipped while the variable is unset.

## Runtimes and isolation

- Python uses `main.py` and optional `requirements.txt`. npm uses `package.json`, a start script and optional `package-lock.json`. Send a UTF-8 ZIP with files at the root and caption `app-name [port]`. Source is capped at 128 files and 512 KiB. No binary files, symlinks, custom build scripts on the host or repository checkout.
- Outbound access is disabled by default. Dependencies needing a registry, bots needing Telegram and external API calls require approved egress. Only set `ALLOW_EGRESS=1` after testing the firewall. Restart apps to apply changes. Dependencies install inside the sandbox at each start and share its memory and 192 MiB temporary filesystem.
- For Docker, preload a trusted image and set, for example, `IMAGES_JSON='{"web":"registry.example.net/team/web:1.0"}'`. Prefer a verified digest. Users select an alias with `/docker demo web 8080`. The image must run as 10001:10001 with a read-only root filesystem, no declared volumes, and its own entrypoint. No arbitrary registry pulls or Docker flags are accepted.
- Each app has 96 PIDs, no Linux capabilities, no-new-privileges, a read-only root, writable temporary storage and bounded Docker logs. Filesystem changes inside containers are ephemeral. A manual stop or restart removes the container and its logs. A natural exit retains logs until the next lifecycle action.
- **The controller's Docker socket grants host-level authority.** Tenant containers never receive the socket, controller credentials or an operator-provided filesystem path. Standard containers still share the host kernel. Before accepting hostile public code, test a sandbox runtime such as gVisor via `APP_RUNTIME=runsc`, isolate the worker from private infrastructure, and add signup, abuse, disk, traffic and certificate issuance controls. Test that a tenant cannot reach host services, metadata, private networks or other tenants. Review DNS and IPv6 separately.

## HTTP API

Send `Authorization: Bearer <token>` with every tenant request. The server derives ownership from the token. The following commands use a token stored in the shell variable `TOKEN`.

```sh
BASE=http://127.0.0.1:8080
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

PATCH accepts a subset of `name`, `port` and `env`. A null port disables public routing. Null environment values delete keys. GET `/v1/dashboard` includes tenant history and plans. GET `/v1/worker` requires operator access.

Create and replace accept the same full JSON document. Required fields are `name`, `kind` and either `files` (Python or npm) or `image` (Docker alias). Optional fields are `port` (1024–65535) and `env` (string map). PUT replaces all source and environment variables. Validate by starting the new revision. Keep your previous source for rollback. Responses omit source and environment values. A failed write leaves the old revision selected. HTTP 401 indicates invalid credentials, 404 covers missing or foreign apps, 409 signals a state conflict, 429 means exhausted quota and 503 indicates unavailable capacity or runtime.

## Billing and monitoring

Set a versioned HTTPS `TERMS_URL` and a monitored `PAYMENT_SUPPORT` contact before selling passes. Review prices first. Users open `/plans`, accept terms and purchase using Telegram Stars. These are prepaid 30-day passes with manual renewal. Renewal extends the same plan. Switching requires waiting for expiration. Only a verified successful payment credits a pass. The invoice and Telegram charge ID are persisted together. Test checkout, duplicate delivery, renewal, expiration and support with Telegram's test environment before going live. Monitor uncredited payments. Reconcile missing updates and refunds manually with Telegram receipts and the invoices ledger. Automatic refunds and recurring billing are not implemented.

Use `/healthz` for liveness of reconciliation. Set `METRICS_TOKEN` to an independent long random secret for Prometheus scraping at `/metrics` with bearer auth. Metrics include worker capacity, active containers, users, state counts, failed checks, last successful reconciliation and per-app CPU cores, memory bytes, PIDs and sample success. Sampling runs every 20 seconds plus collection time with four concurrent requests. Suggested alerts include a stale last success over 30 seconds, failed samples and active capacity above 85%. Use external Prometheus storage for longer retention.

Back up the SQLite database with SQLite's online backup facility and the revision directories together, ideally during a maintenance window. The database contains plaintext app environment values and payment metadata. Protect the volume and backups. Use one controller per database. Stopping Compose does **not** stop separately managed app containers. Stop apps before maintenance or decommissioning. The controller needs to be running for quota enforcement. Audit orphaned containers and networks with the `io.pymanager.saas` label on the dedicated daemon.

## Development and migration

Run `pytest -v` with the development requirements. On a disposable Linux Docker worker with the two images pulled, run `python -m deploy.smoke` to test all three runtimes. This uses real containers, no Telegram account and a temporary database. Never run the smoke test on an active worker.

The legacy deployment remains separate. Follow [MIGRATION.md](MIGRATION.md) to capture live app IDs, preview a read-only snapshot, import into the original owner's cabinet and queue a controlled restart. Migration is opt-in. The controller does not scan legacy files at startup.
