"""Server-side source staging for Git sync and migration. Never executes tenant code."""
import io
import os
import shutil
import tarfile
from pathlib import Path, PurePosixPath

import httpx

from .accounts import Problem

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", ".pymanager"}
MAX_TREE_FILES = 5000
MAX_TREE_BYTES = 100 << 20
MAX_DOWNLOAD = 64 << 20


def _skipped(parts: tuple[str, ...]) -> bool:
    return any(part in SKIP_DIRS for part in parts[:-1]) or parts[-1].endswith((".pyc", ".pyo"))


def scan_tree(source: Path, *, skip_files: frozenset[str] = frozenset()) -> list[str]:
    """List regular files of a trusted directory, refusing links and oversized trees."""
    if source.is_symlink() or not source.is_dir():
        raise Problem("Missing source directory")
    files, total = [], 0
    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        if _skipped(rel.parts) or rel.as_posix() in skip_files:
            continue
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise Problem(f"Links are not supported: {rel.as_posix()}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise Problem(f"Unsupported file type: {rel.as_posix()}")
        files.append(rel.as_posix())
        total += path.stat().st_size
        if len(files) > MAX_TREE_FILES or total > MAX_TREE_BYTES:
            raise Problem("Source exceeds 5000 files or 100 MiB")
    return files


def copy_tree(source: Path, dest: Path, files: list[str], owner: int | None = None) -> None:
    """Copy scanned files; optionally hand the copies to the unprivileged app user."""
    dest.mkdir(mode=0o755, parents=True, exist_ok=True)
    chown = owner is not None and hasattr(os, "chown")
    if chown:
        os.chown(dest, owner, owner)
    for rel in files:
        target = dest / rel
        for parent in reversed(target.relative_to(dest).parents[:-1]):
            folder = dest / parent
            if not folder.exists():
                folder.mkdir(mode=0o755)
                if chown:
                    os.chown(folder, owner, owner)
        shutil.copyfile(source / rel, target)
        if chown:
            os.chown(target, owner, owner)


def extract_github(archive: bytes, folder: str, dest: Path) -> int:
    """Unpack the selected repository folder from a codeload tarball into dest."""
    prefix = PurePosixPath(folder) if folder else PurePosixPath()
    count = total = 0
    dest.mkdir(mode=0o755, parents=True)
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            for member in tar:
                parts = PurePosixPath(member.name).parts[1:]  # drop "<repo>-<sha>/"
                if not parts or not member.isfile():
                    continue
                rel = PurePosixPath(*parts)
                if folder:
                    if not rel.is_relative_to(prefix) or rel == prefix:
                        continue
                    rel = rel.relative_to(prefix)
                if _skipped(rel.parts) or any(p in ("..", "") for p in rel.parts):
                    continue
                count += 1
                total += member.size
                if count > MAX_TREE_FILES or total > MAX_TREE_BYTES:
                    raise Problem("Repository exceeds 5000 files or 100 MiB")
                target = dest.joinpath(*rel.parts)
                target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                with tar.extractfile(member) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise Problem("Could not unpack the repository archive") from exc
    if not count:
        raise Problem("Repository folder is empty or missing")
    return count


async def download_github(git: dict, client: httpx.AsyncClient | None = None) -> bytes:
    """Download a public repository snapshot over HTTPS with a size cap."""
    owner_repo = git["url"].removeprefix("https://github.com/")
    url = f"https://codeload.github.com/{owner_repo}/tar.gz/{git.get('branch') or 'HEAD'}"
    own = client is None
    client = client or httpx.AsyncClient(timeout=60, follow_redirects=False)
    try:
        async with client.stream("GET", url) as response:
            if response.status_code == 404:
                raise Problem("Repository or branch not found. Only public GitHub repositories are supported.")
            if not response.is_success:
                raise Problem(f"GitHub download failed ({response.status_code})", 503)
            data = bytearray()
            async for chunk in response.aiter_bytes():
                data.extend(chunk)
                if len(data) > MAX_DOWNLOAD:
                    raise Problem("Repository archive exceeds 64 MiB")
            return bytes(data)
    except httpx.HTTPError as exc:
        raise Problem("GitHub unavailable", 503) from exc
    finally:
        if own:
            await client.aclose()
