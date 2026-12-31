"""Bark events. Read the key without importing or running the GPU monitor."""

import ast
import json
import os
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import requests


def bark_key():
    if os.environ.get("BARK_KEY"):
        return os.environ["BARK_KEY"]
    source = (Path.home() / "checkGPU.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "BARK_KEY" for t in node.targets
        ):
            key = ast.literal_eval(node.value)
            if isinstance(key, str) and key:
                return key
    raise ValueError("Missing Bark key")


def notify(out, event, title, body, *, stage="S01"):
    log = out / "bark.jsonl"
    if log.exists() and any(
        r["event"] == event and r["accepted"] for r in map(json.loads, log.read_text().splitlines())
    ):
        return
    for delay in (0, 3, 10):
        time.sleep(delay)
        entry = dict(time=datetime.now().astimezone().isoformat(), event=event, accepted=False)
        try:
            parts = [bark_key(), f"DCAE {stage} " + title, body]
            url = "https://api.day.app/" + "/".join(quote(p, safe="") for p in parts)
            with requests.Session() as client:
                client.trust_env = False
                response = client.get(url, allow_redirects=False, timeout=10)
                entry["http"] = response.status_code
                entry["accepted"] = response.status_code == 200 and response.json()["code"] == 200
        except Exception as exc:
            # Do not log the URL, error text, key, or response body.
            entry["error"] = type(exc).__name__
        print("Bark", entry)
        with log.open("a") as f:
            print(json.dumps(entry), file=f)
        if entry["accepted"]:
            return
