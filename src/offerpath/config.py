"""Configuration: config/preferences.yaml and .env."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal KEY=VALUE .env reader (avoids an extra dependency)."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


_load_dotenv()
DEFAULT_CONFIG = ROOT / "config" / "preferences.yaml"
DEFAULT_DB = Path(os.getenv("OFFERPATH_DB", ROOT / "data" / "offerpath.db"))


@lru_cache(maxsize=4)
def load_preferences(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
