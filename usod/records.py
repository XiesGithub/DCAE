"""Run metadata usable before device selection or importing torch."""

import hashlib
import json
import os
from datetime import datetime


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def status(out, stage):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    write_json(out / "status.json", dict(stage=stage, updated=now, pid=os.getpid()))
    print(now, stage)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
