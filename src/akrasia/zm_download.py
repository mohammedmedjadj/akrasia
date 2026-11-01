"""Download the Zhang & Ma (2024) OSF project files (https://osf.io/z548y/) into data/raw/zhang_ma/.

The OSF project shows no license: files are downloaded per session and never committed.
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

API_ROOT = "https://api.osf.io/v2/nodes/z548y/files/osfstorage/"


def _get(url: str) -> dict:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.json()


def list_files(url: str = API_ROOT, prefix: str = "") -> list[dict]:
    """Recursively list files: [{'path', 'size', 'download'}]."""
    out = []
    while url:
        page = _get(url)
        for item in page["data"]:
            a = item["attributes"]
            name = a["name"]
            if a["kind"] == "folder":
                sub = item["relationships"]["files"]["links"]["related"]["href"]
                out += list_files(sub, prefix + name + "/")
            else:
                out.append({"path": prefix + name, "size": a.get("size"), "download": item["links"]["download"]})
        url = page["links"].get("next")
    return out


def download_all(dest: Path, max_bytes: int = 200_000_000, skip_ext: tuple = (".mp4", ".mov", ".zip")) -> list[dict]:
    dest.mkdir(parents=True, exist_ok=True)
    files = list_files()
    (dest / "_manifest.json").write_text(json.dumps(files, indent=1))
    done = []
    for f in files:
        target = dest / f["path"]
        if f["path"].lower().endswith(skip_ext) or (f["size"] or 0) > max_bytes:
            f["skipped"] = True
            continue
        if target.exists() and target.stat().st_size == f["size"]:
            done.append(f)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(f["download"], timeout=300, stream=True) as r:
            r.raise_for_status()
            with open(target, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        done.append(f)
    return done
