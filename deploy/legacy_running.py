"""Run via docker exec -i script-bot python - < deploy/legacy_running.py."""
import hashlib
import json
import os
from pathlib import Path

import psutil


def capture(root: Path, owner: int, manager: psutil.Process) -> dict:
    """Match only the direct Python child commands issued by ScriptManager."""
    if Path(manager.cmdline()[-1]).name != "main.py":
        raise RuntimeError("Expected the legacy bot at PID 1; review /list instead")
    raw = (root / "meta.json").read_bytes()
    scripts = json.loads(raw)["scripts"]
    running = set()
    for process in manager.children(recursive=False):
        try:
            args = process.cmdline()
        except psutil.NoSuchProcess:
            continue
        if len(args) == 2 and Path(args[0]).name.startswith("python"):
            running.add(Path(args[1]))
    ids = []
    for sid, spec in scripts.items():
        if spec.get("type", "script") == "script":
            target = root / "scripts" / (sid + ".py")
        elif spec.get("entry"):
            target = root / "apps" / sid / spec["entry"]
        else:
            continue
        if target in running:
            ids.append(sid)
    # Bind the list to this owner and exact metadata without exporting credentials.
    fingerprint = hashlib.sha256(str(owner).encode() + b":" + raw).hexdigest()
    return {"running": sorted(ids), "snapshot": fingerprint}


if __name__ == "__main__":
    result = capture(Path(os.environ.get("DATA_DIR", "/data")), int(os.environ["OWNER_ID"]), psutil.Process(1))
    print(json.dumps(result))
