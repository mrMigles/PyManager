# Moving running PyManager apps to SaaS

This is a controlled restart. The importer copies files and configuration into one Telegram owner's cabinet. It cannot transfer process memory, open connections or in-flight work. The old bot remains available for rollback. Budget downtime for a final snapshot, dependency installation and health checks.

## 1. Prepare the worker

Follow [SAAS.md](SAAS.md) for a dedicated Linux worker, firewall, runtime images, bot token and support contact. Use a separate bot token for the controller. Set `FULL_ACCESS_IDS` to include the legacy owner's Telegram ID if they need up to 20 apps without payment. Free allows one. There is no migration bypass. Confirm pilot admission, capacity and available RAM. Use `--only ID` repeatedly for a smaller batch.

Keep the old and new storage separate. On the worker, set `LEGACY_DATA_DIR` in the Compose environment to an absolute, private snapshot directory, for example `/srv/legacy-snapshot`. The migration service mounts it read-only at `/legacy`. The default path is the original Compose volume `/root/volumes/py-manager`. The importer runs without network, Docker socket or bot token. The control container never mounts the snapshot.

Back up the original data directory, PostgreSQL and any existing SaaS database **with its revision folders**. Use a consistent snapshot or stop writes while copying. Keep secrets and backups out of the repository.

## 2. Capture the running set

On the original Linux host, run the following from the checked-out project. The default container name is `script-bot`. Use a new private staging directory outside the data volume.

```sh
set -eu
umask 077
stage=$(mktemp -d)
docker exec -i script-bot python - < deploy/legacy_running.py > "$stage/running.json"
cat "$stage/running.json"
```

Compare the listed IDs with the legacy Telegram `/list` output. The helper matches the original bot's direct Python children at PID 1 to registered paths and binds the list to the owner and exact metadata. It exports no arguments, credentials or process IDs. A custom init process, rewritten command line or detached worker may prevent detection. For those cases use explicit `--queue ID` options instead. The metadata fingerprint checks consistency. It cannot authenticate an untrusted snapshot.

Copy `meta.json`, `scripts/`, `apps/`, `mounts/` and the top-level `requirements.txt` if present into the snapshot root. Keep the helper's `running.json` alongside `meta.json`. Transfer this private directory securely to the worker. Use a preliminary copy for rehearsal. Freeze configuration changes and capture the running list again immediately before stopping the old bot for final cutover.

## 3. Preview

Run on the SaaS host from the project directory. Export `OWNER_ID` in the shell using the original numeric Telegram ID. Compose reads its own settings from `.env`. Review the legacy global variables before allowing them to be copied into every selected app. Remove sensitive controller-only entries from the working snapshot before importing. If editing metadata, use explicit queue IDs instead of the original fingerprint.

```sh
set -eu
: "${OWNER_ID:?Export the legacy Telegram owner ID}"
docker compose -f compose.saas.yml build control migrate
docker compose -f compose.saas.yml run --rm migrate \
  --owner "$OWNER_ID" --include-global-env --running-file /legacy/running.json
```

The preview checks an in-memory copy of the destination database and creates no app revisions. Review every proposed name, entry point, file count and action. Name collisions receive a deterministic suffix. Resolve errors in the working copy and preview again. Omit `--running-file` for a stopped import. `--queue-autostart` selects the saved startup preference, which can differ from what was running. Combining selectors takes their union.

| Legacy data | SaaS behavior |
| --- | --- |
| Standalone Python script | Copies only its own file as main.py. Move shared sibling modules into a project first. |
| Archive and Git project | Copies the current apps/ID tree and preserves the selected nested entry point. Skips Git internals, virtual environments, caches and node_modules. No ongoing Git sync. |
| Mounted text files | Overlay the project root once. Later replacements must supply them again. |
| Dependencies | Combines shared requirements, legacy pip_packages and project requirements. Packages inherited from the old bot image must be explicitly declared if needed. Review pins and enable approved egress for pip before launching. |
| Variables | Uses reviewed global values, optional per-app base values and legacy overrides in that order. Expands references in overrides once. Missing references block the batch. The controller's environment is never copied. |
| Postgres | Database contents and the legacy credential registry stay in PostgreSQL. Supply new reachable, least-privilege app credentials separately. |
| Local databases, logs and versions | No persistent volume migration or historical log import. Move writable state to a durable service before cutover. |

The source limit is 128 UTF-8 files and 512 KiB per app. Unsupported paths, links, binary files and missing entry points block the selected batch. Public URLs are disabled on imported apps. Remove reserved HOME and PORT entries from the working copy and review HTTP exposure in Settings. Container filesystem changes are ephemeral.

For previously provisioned databases, use a protected JSON file outside the source trees such as `/legacy/app-env.json`, keyed by original app ID. Each value is an object containing string variables such as PG_DATABASE, PG_USERNAME, PG_PASSWORD, PG_HOST and PG_PORT. Add `--app-env /legacy/app-env.json` to both preview and apply. Direct reads of PG variables from Python cannot be inferred from metadata. Review these apps even when preview passes. The old Compose hostname `postgres` does not automatically resolve in tenant networks. The default worker blocks private networking and database ports. Arrange isolated connectivity and verify it before moving a database client. Never supply PG_ADMIN credentials.

## 4. Cut over once

Drain work and stop the old app instances. For a full migration, `docker stop script-bot` on the legacy host stops the bot while leaving its PostgreSQL container alone. For a partial migration disable autostart for the selected apps, capture the running list, then stop those apps in the legacy controls. Confirm they cannot start again. Refresh the snapshot after shutdown, preserving the last verified running list. Re-run preview with the final snapshot. If metadata changed, review the IDs and use explicit queue selections.

Stop the SaaS controller for the write window. Existing Docker apps run independently, so keep this window short and monitor them. Apply takes the same exclusive lock as the controller.

```sh
docker compose -f compose.saas.yml stop control
docker compose -f compose.saas.yml run --rm migrate \
  --owner "$OWNER_ID" --include-global-env --running-file /legacy/running.json \
  --apply --legacy-stopped
docker compose -f compose.saas.yml up -d control
docker compose -f compose.saas.yml logs --tail=100 control
```

Use the same selection and override flags as preview. For the HTTPS stack also start Caddy with `docker compose -f compose.saas.yml --profile https up -d`. The confirmation flag is an operator assertion. The worker cannot inspect the old host.

Without a queue selection, imported apps remain inactive until started from the dashboard or Telegram. A later matching import can queue untouched imported apps. On reconciliation the controller consumes queued starts once through its usual runtime, account and capacity checks. A failed start must be reviewed and retried manually. This does not enable permanent autostart. Import success confirms storage only. Verify each container's logs, outbound dependencies, database connectivity and application behavior before moving traffic.

## 5. Retry and rollback

Re-running the same import leaves previously imported apps untouched. The ledger binds each legacy ID to one owner and source fingerprint. Changed inputs or a different owner fail the batch. Use normal stopped-app replacement for intentional updates. Deleting a destination app removes its mapping. Validation and write failures roll back the batch and clean up its newly staged folders. A host crash can leave unreferenced folders. Inspect those against SQLite before cleanup.

For rollback, stop new copies or cancel queued starts with Stop in the SaaS controls **before** restarting legacy processes. Stopping only the controller leaves Docker apps running. Verify no duplicate pollers or consumers remain. Reconcile any writes made after cutover, restore routing, and restart the old bot. Manually restart previously running apps that lacked autostart. Preserve both backups until verification is complete.
