"""Small helpers to locate the repository and read YAML configs."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str) -> dict:
    """Load ``configs/<name>.yaml`` as a dict."""
    with open(ROOT / "configs" / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def path(rel: str | Path) -> Path:
    """Absolute path of a repository-relative path."""
    return ROOT / rel
