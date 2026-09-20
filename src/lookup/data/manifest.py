import hashlib
import json
from pathlib import Path

def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def update_manifest(manifest_path: str, entries: dict) -> None:
    mp = Path(manifest_path)
    m = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    for path, meta in entries.items():
        p = Path(path)
        m[path] = {**meta, "sha256": _sha(p), "bytes": p.stat().st_size}
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
