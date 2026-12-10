"""Write-once JSON receipts. A partial write can never be mistaken for a result."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os


def digest(data):
    return sha256(data).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    """Create `path` once. Refuses to overwrite an existing receipt."""
    tmp = path.with_suffix(".pending")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(tmp, path)
    tmp.unlink()


def load(path):
    with open(path, "rb") as stream:
        return json.loads(stream.read())
