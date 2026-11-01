"""Download, verify and load the OULAD dataset (CLAUDE.md §3.1).

OULAD: Kuzilek, Hlosta & Zdrahal (2017), Scientific Data 4:170171, CC BY 4.0.
"""
from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import duckdb

from akrasia.config import load_config, path


def download_oulad(force: bool = False) -> Path:
    """Download the OULAD zip from Figshare and unzip it into ``data/raw/oulad``.

    Uses curl (it honours the environment's proxy settings). Raises if the size does not match.
    """
    cfg = load_config("data")["oulad"]
    zip_path = path(cfg["zip_path"])
    raw_dir = path(cfg["raw_dir"])
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if force or not zip_path.exists() or zip_path.stat().st_size != cfg["zip_bytes"]:
        subprocess.run(["curl", "-sS", "-L", "--fail", "-o", str(zip_path), cfg["url"]], check=True)
    size = zip_path.stat().st_size
    if size != cfg["zip_bytes"]:
        raise RuntimeError(f"OULAD zip has {size} bytes, expected {cfg['zip_bytes']}")
    expected = {f"{name}.csv" for name in cfg["files"]}
    if force or not all((raw_dir / f).exists() for f in expected):
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            names = {Path(n).name for n in zf.namelist()}
            missing = expected - names
            if missing:
                raise RuntimeError(f"OULAD zip is missing {missing}")
            for member in zf.namelist():
                if Path(member).name in expected:
                    (raw_dir / Path(member).name).write_bytes(zf.read(member))
    return raw_dir


def csv(name: str) -> str:
    """DuckDB expression reading one OULAD CSV (empty strings and '?' are NULL)."""
    raw_dir = path(load_config("data")["oulad"]["raw_dir"])
    return f"read_csv_auto('{raw_dir / (name + '.csv')}', nullstr=['', '?'], header=true)"


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads TO 4")
    return con


def data_counts() -> dict:
    """File sizes, row counts and key distinct counts of the raw OULAD tables."""
    cfg = load_config("data")["oulad"]
    raw_dir = path(cfg["raw_dir"])
    con = connect()
    out: dict = {"zip_bytes": path(cfg["zip_path"]).stat().st_size, "tables": {}}
    for name in cfg["files"]:
        f = raw_dir / f"{name}.csv"
        n = con.execute(f"SELECT count(*) FROM {csv(name)}").fetchone()[0]
        out["tables"][name] = {"bytes": f.stat().st_size, "rows": int(n)}
    q = lambda s: con.execute(s).fetchone()  # noqa: E731
    info = csv("studentInfo")
    out["registrations_student_presentation"] = int(q(f"SELECT count(*) FROM {info}")[0])
    out["unique_students"] = int(q(f"SELECT count(DISTINCT id_student) FROM {info}")[0])
    out["modules"] = int(q(f"SELECT count(DISTINCT code_module) FROM {info}")[0])
    out["presentations_module_x_term"] = int(
        q(f"SELECT count(*) FROM (SELECT DISTINCT code_module, code_presentation FROM {info})")[0]
    )
    out["final_result"] = {
        r[0]: int(r[1])
        for r in con.execute(f"SELECT final_result, count(*) FROM {info} GROUP BY 1 ORDER BY 1").fetchall()
    }
    out["assessment_types"] = {
        r[0]: int(r[1])
        for r in con.execute(
            f"SELECT assessment_type, count(*) FROM {csv('assessments')} GROUP BY 1 ORDER BY 1"
        ).fetchall()
    }
    return out


def save_json(obj: dict, rel: str) -> Path:
    p = path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    return p
