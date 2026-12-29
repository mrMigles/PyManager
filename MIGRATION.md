# Moving from PyManager 1.x to 2.0

2.0 replaces the old `script-bot` service in the same Portainer stack and keeps the same Telegram bot token. The owner's apps are imported into the owner's account: source, files the apps wrote, environment variables, Git origins and existing PostgreSQL databases. It is a controlled restart. Process memory and open connections are not transferred.

Throughout this guide `OWNER_ID` is your numeric Telegram ID, the old data lives in `/root/volumes/py-manager`, and the PostgreSQL container is `py-manager-postgres`. Run the shell commands as root on the Docker host.

## 0. Keep automatic deploys off

The `deploy` job runs only when the repository variable `AUTO_DEPLOY` is `true`. Leave it unset until step 5, so a push only builds `ghcr.io/mrmigles/py-manager:latest`. From that moment `latest` is 2.0: do not use "Pull and redeploy" on the old stack before the cutover. The last 1.x image is `ghcr.io/mrmigles/py-manager:d1d51cbf7d56e8f89afd2066b98dcf650a16fe1c`.

## 1. Back up

```sh
umask 077
tar -C /root/volumes -czf /root/pymanager-1x-$(date +%F).tgz py-manager
docker exec py-manager-postgres pg_dumpall -U postgres | gzip > /root/pymanager-pg-$(date +%F).sql.gz
```

## 2. Prepare the host

```sh
install -d -m 0700 /srv/pymanager /root/pm-migration
ip route | grep -E '10\.(21[6-9]|22[0-3])\.' || echo "10.216.0.0/13 is free"
ss -ltnp | grep -E ':(8070|8081|2020|5433) ' || echo "ports are free"
docker pull python:3.13-slim
docker pull node:22-bookworm-slim
docker pull caddy:2-alpine
docker pull ghcr.io/mrmigles/py-manager:latest
```

If 5433 or 8070 is taken on the host, set `PG_HOST_PORT` or `API_PORT` in the stack. If 8081 or 2020 are taken, free them first.

Install the firewall rules from [deploy/worker.nft](deploy/worker.nft). They allow outbound public IPv4 HTTP/HTTPS and IPv4 HTTPS (TCP 443) to the Docker host, block other host input, private networks (including the old Compose network) and connections between apps, and allow each app to reach PostgreSQL on 5432 only inside its own network. Host HTTPS services must authenticate requests because all apps can reach that port.

```sh
curl -fsSL https://raw.githubusercontent.com/mrMigles/PyManager/main/deploy/worker.nft -o /etc/nftables.d/pymanager.nft
nft -c -f /etc/nftables.d/pymanager.nft
nft -f /etc/nftables.d/pymanager.nft
nft list table inet pymanager
```

For an existing worker with the original firewall, apply the HTTPS exception without restarting any containers:

```sh
sudo nft 'insert rule inet pymanager input iifname "pm-*" meta nfproto ipv4 tcp dport 443 counter accept'
```

Run this once; also update the persistent `/etc/nftables.d/pymanager.nft` input chain with the same rule before the `pm-*` drop rule. This exception does not allow DNAT traffic forwarded to other private containers.

Make sure the file is loaded at boot, for example with `include "/etc/nftables.d/*.nft"` in `/etc/nftables.conf` and `systemctl enable nftables`. Check that `nft list table inet pymanager` still shows the rules after a Docker restart.

### Public URLs (optional, can be done later)

Point `api.example.net` and `*.apps.example.org` at the host, add the block below to your Caddyfile and reload Caddy. Then set `API_HOST` and `APP_DOMAIN` in the stack (step 4). Caddy only issues certificates for names the controller confirms.

```caddyfile
{
	on_demand_tls {
		ask http://127.0.0.1:8070/caddy/ask
	}
}

api.example.net {
	reverse_proxy 127.0.0.1:8070
}

*.apps.example.org {
	tls {
		on_demand
	}
	reverse_proxy 127.0.0.1:8081
}
```

## 3. Preview while 1.x keeps running

```sh
OWNER_ID=123456789   # your Telegram ID
cd /root/pm-migration
curl -fsSL https://raw.githubusercontent.com/mrMigles/PyManager/main/deploy/legacy_running.py -o legacy_running.py
docker exec -i script-bot python - < legacy_running.py > running.json
docker exec py-manager-postgres psql -U postgres -d postgres -AtX -c \
  "SELECT coalesce(json_object_agg(app_id, json_build_object('db_name',db_name,'username',username,'password',password)),'{}') FROM pymanager.registry" \
  > pg.json || echo '{}' > pg.json
chmod 600 running.json pg.json
cat running.json

migrate() {
  docker run --rm --network none --cap-drop ALL --cap-add CHOWN --cap-add DAC_OVERRIDE --cap-add FOWNER \
    -e FULL_ACCESS_IDS="$OWNER_ID" -e PILOT_IDS="$OWNER_ID" \
    -v /srv/pymanager:/srv/pymanager \
    -v /root/volumes/py-manager:/legacy:ro \
    -v /root/pm-migration:/migration:ro \
    ghcr.io/mrmigles/py-manager:latest python -m saas.migrate \
    --owner "$OWNER_ID" --include-global-env \
    --pg-registry /migration/pg.json --running-file /migration/running.json "$@"
}
migrate
```

`running.json` lists the apps that are running now; they are started again after the import. Compare it with `/list` in the old bot. The preview writes nothing. It prints every app with its new name, entry file, file count, whether it gets Git sync, PostgreSQL and persistent data, and notes. Fix every error it reports in the old bot and preview again. Drop `--include-global-env` only if the old global variables must not be copied into every app. Add `--only ID` to import a subset.

What is carried over:

| 1.x | 2.0 |
| --- | --- |
| Standalone script | Its own `.py` file becomes `main.py`. Sibling files in the shared scripts folder are not copied. |
| Archive app | The whole app folder (without venv, caches, `.git`, `node_modules`) becomes the first version and is copied into `/app` on the first start. |
| GitHub app | The Git checkout becomes the first version, the rest of the app folder is copied into `/app`, and Sync from Git keeps working. |
| Dependencies | An app with its own `requirements.txt` gets only that file, as its 1.x virtual environment did. Scripts without one get the shared requirements and `/pip` packages. They are installed in the container on the first start, unpacked on the app's disk rather than in `/tmp`. |
| Variables | Global values, then per-app values. References such as `$PG_HOST` are expanded once during the import. The old bot's own variables (`BOT_TOKEN`, admin passwords) are never passed to apps. |
| PostgreSQL | The app keeps its database and credentials. `PG_HOST` is now `postgres` inside the app's network. Imported databases are never dropped, even if the app is deleted. |
| Version history, logs | Not imported. New versions are recorded from now on. |

Limits per app: 5000 files and 100 MiB of source, 1 GiB RAM and 1 CPU on the owner's plan, outbound traffic to public IPv4 HTTP/HTTPS addresses and HTTPS on the Docker host. Apps that need other outbound ports or private addresses need an adjusted firewall.

## 4. Cut over

Freeze changes in the old bot. Then capture the running set again, stop the old bot and apply the import while nothing else writes to `/srv/pymanager`:

```sh
cd /root/pm-migration
docker exec -i script-bot python - < legacy_running.py > running.json
docker stop script-bot
migrate --apply --legacy-stopped
```

The old bot's apps were its child processes, so they stop with it. The import runs without network access and never modifies the old data, which is mounted read-only.

In Portainer open **Stacks → (your stack) → Editor**:

1. Replace the contents with `docker-compose.yml` from the repository.
2. Under **Environment variables** keep `BOT_TOKEN`, `OWNER_ID`, `PG_ADMIN_PASSWORD` (and `PG_ADMIN_USER` if you set it). Optionally add `API_HOST`, `APP_DOMAIN`, `BOT_USERNAME`, `PAYMENT_SUPPORT`, `PILOT_IDS`, `TERMS_URL`, `PG_HOST_PORT`. `PILOT_IDS` defaults to the owner only.
3. Turn on **Prune services** (removes `script-bot`) and **Re-pull image**, then **Update the stack**.

The controller starts, attaches PostgreSQL to the apps that use it and starts the apps from `running.json` through the normal limits. Check:

```sh
docker ps --filter label=io.pymanager.saas
docker logs --tail=100 $(docker ps -qf label=com.docker.compose.service=control)
curl -fsS http://127.0.0.1:8070/healthz
```

In Telegram send `/menu`. Open each app, check **Logs**, and start the ones that were not running if needed. A failed queued start shows as `failed`. Fix it and press Start.

## 5. Turn on automatic deploys

In GitHub open **Settings → Secrets and variables → Actions → Variables** and create `AUTO_DEPLOY` with the value `true`. From now on every push to `main` updates the stack.

## Rollback

1. Stop the 2.0 apps: press Stop in the bot, or `docker rm -f $(docker ps -aq --filter label=io.pymanager.saas)`.
2. In Portainer put back the old Compose file (`git show d1d51cbf7d56e8f89afd2066b98dcf650a16fe1c:docker-compose.yml` plus the `pg-backup` service), change the bot image to `ghcr.io/mrmigles/py-manager:d1d51cbf7d56e8f89afd2066b98dcf650a16fe1c`, turn on **Prune services** and update the stack.
3. The old data was never modified. Writes that 2.0 apps made to `/app` or PostgreSQL after the cutover stay where they are and must be reconciled by hand.

Running the import again is safe: already imported apps are left untouched, and a changed snapshot for an imported app is refused instead of overwriting it. To redo an app, delete it in 2.0 and run the import again.
