"""Constrained Docker Engine adapter. No tenant-supplied Docker options."""
import asyncio
import io
import ipaddress
import json
import os
import re
import zipfile
import zlib
from pathlib import Path

import httpx

from .accounts import Plan, Problem

MAX_SOURCE = 512 * 1024
LABEL = "io.pymanager.saas"


def network(slot: int) -> ipaddress.IPv4Network:
    """Reserve one /29 per deployment on the dedicated worker."""
    return ipaddress.IPv4Network((int(ipaddress.IPv4Address("10.216.0.0")) + slot * 8, 29))


# /source is the read-only revision, /app the app's persistent working directory.
# A revision is copied over /app inside the sandbox only when it differs from the
# last one copied, so files the app writes itself (databases, sessions, caches)
# survive restarts, and updates only overwrite files that the new revision ships.
# Python dependencies are cached in /app/.pymanager until requirements.txt changes.
# Installers unpack into a scratch folder on the /app disk: /tmp is a small tmpfs.
COPY = ('if [ "$(cat .pymanager-revision 2>/dev/null)" != "$PYMANAGER_REVISION" ]; then '
        'cp -R /source/. /app/ && printf %s "$PYMANAGER_REVISION" > .pymanager-revision; fi && ')
COMMANDS = {
    "python": "cd /app && " + COPY +
              "if test -f requirements.txt && ! cmp -s requirements.txt .pymanager/requirements.txt; then "
              "rm -rf .pymanager && mkdir -p .pymanager/tmp && "
              "TMPDIR=/app/.pymanager/tmp python -m pip install --no-cache-dir --target .pymanager/libs "
              "-r requirements.txt && rm -rf .pymanager/tmp && "
              "cp requirements.txt .pymanager/requirements.txt || exit 1; fi && "
              'exec env PYTHONPATH=/app/.pymanager/libs PATH="/app/.pymanager/libs/bin:$PATH" python -u "./$1"',
    "npm": "cd /app && " + COPY +
           "rm -rf .pymanager-tmp && mkdir -p .pymanager-tmp && export TMPDIR=/app/.pymanager-tmp "
           "npm_config_cache=/app/.pymanager-tmp/npm && "
           "if test -f package-lock.json; then npm ci --omit=dev --no-audit --no-fund; "
           "else npm install --omit=dev --no-audit --no-fund; fi && rm -rf .pymanager-tmp && exec npm start",
}
APP_UID = 10001
MAX_LOG_LINES = 5000
MAX_LOG_BYTES = 1 << 20
PG_ALIAS = "postgres"
SPEC_KEYS = {"name", "kind", "image", "port", "env", "files", "entry", "postgres", "git"}
GIT_URL = re.compile(r"https://github\.com/([A-Za-z0-9_.-]{1,100})/([A-Za-z0-9_.-]{1,100}?)(?:\.git)?/?")


def parse_git(value) -> dict:
    """Accept only public GitHub repositories with an optional branch and subfolder."""
    if not isinstance(value, dict) or value.keys() - {"url", "branch", "path"}:
        raise Problem("Expected git url, optional branch and path")
    url, branch, path = value.get("url"), value.get("branch") or "", value.get("path") or ""
    tree = re.fullmatch(r"(https://github\.com/[^/]+/[^/]+)/tree/([^/]+)(?:/(.*))?", url) \
        if isinstance(url, str) else None
    if tree:
        url, branch, path = tree.group(1), branch or tree.group(2), path or tree.group(3) or ""
    match =GIT_URL.fullmatch(url) if isinstance(url, str) else None
    if not match or match.group(2) in (".", ".."):
        raise Problem("Use a public https://github.com/owner/repo URL")
    if not isinstance(branch, str) or (branch and not re.fullmatch(r"[A-Za-z0-9._/-]{1,100}", branch)
                                       or ".." in branch or branch.startswith(("/", "-"))):
        raise Problem("Invalid git branch")
    if not isinstance(path, str) or len(path) > 200 or any(
            part in ("", ".", "..") for part in path.strip("/").split("/")) and path.strip("/"):
        raise Problem("Invalid repository folder")
    return dict(url=f"https://github.com/{match.group(1)}/{match.group(2)}",
                branch=branch, path=path.strip("/"))


def validate_settings(spec: dict) -> None:
    """Check all settings shared by creates and partial updates."""
    name, kind = spec.get("name"), spec.get("kind")
    if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9-]{0,31}", name):
        raise Problem("Use a lowercase app name, up to 32 letters, digits or hyphens")
    if kind not in ("python", "npm", "docker"):
        raise Problem("Expected python, npm or docker")
    port = spec.get("port")
    if port is not None and (type(port) is not int or not 1024 <= port <= 65535):
        raise Problem("Expected a port between 1024 and 65535")
    env = spec.get("env", {})
    if not isinstance(env, dict) or len(env) > 64:
        raise Problem("Invalid files or environment")
    for key, value in env.items():
        if (not re.fullmatch("[A-Za-z_][A-Za-z_0-9]{0,63}", key) or key in ("HOME", "PORT")
                or not isinstance(value, str) or "\0" in value or len(value) > 4096):
            raise Problem("Invalid environment variable")


def validate(spec: dict, images: dict, *, staged: bool = False) -> dict:
    """Accept only a small declarative app schema.

    staged=True means the server has already written the revision (Git fetch or
    migration), so files are absent from the spec and checked on disk instead."""
    if not isinstance(spec, dict) or spec.keys() - SPEC_KEYS:
        raise Problem("Unknown app options")
    validate_settings(spec)
    if "postgres" in spec and type(spec["postgres"]) is not bool:
        raise Problem("Expected postgres true or false")
    if "git" in spec:
        spec["git"] = parse_git(spec["git"])
        if spec["kind"] == "docker" or "files" in spec:
            raise Problem("A Git app takes its files from the repository")
    kind = spec["kind"]
    files = spec.get("files", {})
    if not isinstance(files, dict) or len(files) > 128:
        raise Problem("Invalid files")
    if "entry" in spec and kind != "python":
        raise Problem("Only Python accepts an entry file")
    if kind == "python":
        entry = spec.get("entry", "main.py")
        if (not isinstance(entry, str) or not entry.endswith(".py") or len(entry) > 200
                or any(part in ("", ".", "..") for part in entry.split("/"))
                or not staged and "git" not in spec and entry not in files):
            raise Problem("Missing Python entry file")
    if kind == "docker":
        image = spec.get("image")
        if files or not isinstance(image, str) or image not in images:
            raise Problem("Select a configured image without source files")
    elif "image" in spec or (kind == "npm" and not staged and "git" not in spec
                             and "package.json" not in files):
        raise Problem("Check image selection or provide package.json at the project root")
    total = 0
    for path, content in files.items():
        if (len(path) > 200 or any(not re.fullmatch(r"[a-zA-Z0-9_.@-]+", part)
                or part in (".", "..") for part in path.split("/"))
                or not isinstance(content, str)):
            raise Problem("Invalid source path or content")
        if any("/".join(path.split("/")[:i]) in files for i in range(1, len(path.split("/")))):
            raise Problem("Conflicting source paths")
        total += len(content.encode())
    if total > MAX_SOURCE:
        raise Problem("Source exceeds 512 KiB")
    return spec


def check_staged(directory: Path, spec: dict) -> None:
    """Confirm a server-staged revision contains what the runtime will execute."""
    if spec["kind"] == "python" and not (directory / spec.get("entry", "main.py")).is_file():
        raise Problem(f"Entry file {spec.get('entry', 'main.py')} not found in the source")
    if spec["kind"] == "npm" and not (directory / "package.json").is_file():
        raise Problem("package.json not found at the project root")


def unpack(data: bytes) -> dict:
    """Read small UTF-8 ZIP projects in memory. No archive metadata is applied."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 128 or sum(item.file_size for item in entries) > MAX_SOURCE:
                raise Problem("Archive too large")
            files = {}
            for item in entries:
                if item.is_dir():
                    continue
                if item.filename in files or item.compress_type not in (0, 8):
                    raise Problem("Duplicate file or unsupported compression")
                files[item.filename] = archive.read(item).decode()
            return files
    except (zipfile.BadZipFile, UnicodeError, RuntimeError, OSError, ValueError, zlib.error, EOFError) as exc:
        raise Problem("Invalid UTF-8 ZIP") from exc


class Engine:
    """Use only preloaded images on a dedicated Linux Docker daemon."""

    def __init__(self, root: Path, images: dict, egress: bool, runtime: str, postgres: str = ""):
        self.root, self.images, self.egress, self.runtime = root, images, egress, runtime
        self.postgres = postgres
        self.client = httpx.AsyncClient(base_url="http://docker/v1.47/", timeout=12,
                                        transport=httpx.AsyncHTTPTransport(uds="/var/run/docker.sock"))

    async def _call(self, method, path, allowed=(), **kwargs):
        try:
            result = await self.client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise Problem("Docker unavailable", 503) from exc
        if not result.is_success and result.status_code not in allowed:
            raise Problem(f"Docker {method} failed ({result.status_code})", 503)
        return result

    async def check(self) -> None:
        """Reject hosts without resource enforcement."""
        info = (await self._call("GET", "info")).json()
        if (info.get("OSType") != "linux" or info.get("CgroupDriver") in ("none", None)
                or not all(info.get(k) for k in ("MemoryLimit", "CpuCfsQuota", "PidsLimit"))
                or self.runtime not in info["Runtimes"]):
            raise RuntimeError("Required Docker runtime or cgroup limits unavailable")

    def workdir(self, key: str) -> Path:
        """Persistent per-app directory, mounted at /app (or /data for images)."""
        return self.root / key / "app"

    def prepare(self, key: str) -> None:
        """Create the writable directory once, owned by the unprivileged app user."""
        path = self.workdir(key)
        if path.is_symlink() or path.exists() and not path.is_dir():
            raise Problem("Invalid app storage")
        if not path.exists():
            path.mkdir(mode=0o750, parents=True)
            if hasattr(os, "chown"):  # the controller is Linux; tests may run elsewhere
                os.chown(path, APP_UID, APP_UID)

    def config(self, key: str, spec: dict, plan: Plan, slot: int, extra_env: dict | None = None) -> dict:
        """Generate the entire container configuration server-side."""
        kind = spec["kind"]
        host = dict(NetworkMode="pm-" + key, Runtime=self.runtime, CapDrop=["ALL"],
                    SecurityOpt=["no-new-privileges:true"], ReadonlyRootfs=True,
                    NanoCpus=int(plan.cpu * 1e9), Memory=plan.memory_mib << 20,
                    MemorySwap=plan.memory_mib << 20, PidsLimit=96,
                    Tmpfs={"/tmp": "rw,nosuid,nodev,size=192m,mode=1777"},
                    LogConfig={"Type": "json-file", "Config": {"max-size": "2m", "max-file": "2"}})
        env = dict(spec.get("env", {}), **(extra_env or {}), HOME="/tmp")
        config = dict(HostConfig=host, User=f"{APP_UID}:{APP_UID}", Labels={LABEL: key})
        storage = dict(Type="bind", ReadOnly=False, Source=str(self.workdir(key)))
        if kind in COMMANDS:
            env["PYMANAGER_REVISION"] = spec["_revision"]
            host["Mounts"] = [dict(Type="bind", ReadOnly=True, Target="/source",
                                   Source=str(self.root / key / spec["_revision"])),
                              dict(storage, Target="/app")]
            config.update(Image={"python": "python:3.13-slim", "npm": "node:22-bookworm-slim"}[kind],
                          WorkingDir="/app", Entrypoint=["/bin/sh", "-ec"], Cmd=[COMMANDS[kind]])
            if kind == "python":
                config["Cmd"].extend(["pymanager", spec.get("entry", "main.py")])
        else:
            if spec["image"] not in self.images:
                raise Problem("Image no longer available")
            config["Image"] = self.images[spec["image"]]
            host["Mounts"] = [dict(storage, Target="/data")]
        config["NetworkingConfig"] = {"EndpointsConfig": {
            "pm-" + key: {"IPAMConfig": {"IPv4Address": str(network(slot)[2])}}}}
        if spec.get("port"):
            env["PORT"] = str(spec["port"])
        config["Env"] = [f"{k}={v}" for k, v in env.items()]
        return config

    async def launch(self, app, plan: Plan, extra_env: dict | None = None) -> None:
        """Create a fresh isolated network and container with deterministic names."""
        key = app["id"]
        name = "pm-" + key
        spec = json.loads(app["spec"])
        cfg = self.config(key, spec, plan, app["slot"], extra_env)
        image = (await self._call("GET", f"images/{cfg['Image']}/json")).json()
        if image["Config"].get("Volumes"):
            raise Problem("Images declaring writable volumes are disabled")
        cfg["Image"] = image["Id"]
        await asyncio.to_thread(self.prepare, key)
        await self._call("POST", "networks/create", json={
            "Name": name, "Driver": "bridge", "Internal": not self.egress, "Labels": {LABEL: key},
            "Options": {"com.docker.network.bridge.name": "pm-" + key[:12]},
            "IPAM": {"Config": [{"Subnet": str(network(app["slot"]))}]}})
        if extra_env and extra_env.get("PG_HOST") == PG_ALIAS:
            await self.link_postgres(key, app["slot"])
        await self._call("POST", "containers/create", params={"name": name}, json=cfg)
        await self._call("POST", f"containers/{name}/start")

    async def link_postgres(self, key: str, slot: int) -> None:
        """Attach the shared PostgreSQL container to one app network under a fixed address.

        The app reaches it as host "postgres"; worker.nft only admits TCP 5432 to that address."""
        if not self.postgres:
            raise Problem("PostgreSQL is not configured on this worker", 503)
        await self._call("POST", f"networks/pm-{key}/connect", (403,), json={
            "Container": self.postgres, "EndpointConfig": {
                "IPAMConfig": {"IPv4Address": str(network(slot)[6])}, "Aliases": [PG_ALIAS]}})

    async def linked(self) -> set[str]:
        """App keys whose network currently includes the PostgreSQL container."""
        if not self.postgres:
            return set()
        info = (await self._call("GET", f"containers/{self.postgres}/json", (404,))).json()
        names = (info.get("NetworkSettings") or {}).get("Networks") or {}
        return {n[3:] for n in names if n.startswith("pm-")}

    async def remove(self, key: str) -> None:
        """Idempotently clean up partial launches as well as stopped apps."""
        await self._call("DELETE", f"containers/pm-{key}?force=1&v=1", (404,))
        if self.postgres:
            await self._call("POST", f"networks/pm-{key}/disconnect", (403, 404, 409, 500),
                             json={"Container": self.postgres, "Force": True})
        await self._call("DELETE", f"networks/pm-{key}", (404,))

    async def running(self) -> set[str]:
        """Read all running managed containers in a single daemon call."""
        rows = (await self._call("GET", "containers/json",
                                 params={"filters": json.dumps({"label": [LABEL]})})).json()
        return {r["Labels"][LABEL] for r in rows if r["State"] == "running"}

    async def logs(self, key: str, tail: int = 60) -> str:
        """Decode Docker multiplexed stdout/stderr frames of the last *tail* lines."""
        tail = max(1, min(int(tail), MAX_LOG_LINES))
        raw = (await self._call("GET", f"containers/pm-{key}/logs?stdout=1&stderr=1&tail={tail}")).content
        out = bytearray()
        while len(raw) >= 8:
            length = int.from_bytes(raw[4:8], "big")
            out.extend(raw[8:8 + length])
            raw = raw[8 + length:]
        return out[-(16000 if tail <= 60 else MAX_LOG_BYTES):].decode(errors="replace")

    async def stats(self, key: str) -> dict:
        """Report live resource consumption without a persistent metrics agent."""
        data = (await self._call("GET", f"containers/pm-{key}/stats?stream=false")).json()
        cpu, prev = data["cpu_stats"], data["precpu_stats"]
        delta = cpu["cpu_usage"]["total_usage"] - prev.get("cpu_usage", {}).get("total_usage", 0)
        elapsed = cpu.get("system_cpu_usage", 0) - prev.get("system_cpu_usage", 0)
        return dict(cpu_cores=round(delta * cpu.get("online_cpus", 1) / elapsed, 3) if elapsed else None,
                    memory_bytes=data["memory_stats"].get("usage"), pids=data["pids_stats"].get("current"))
