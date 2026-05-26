"""Configuration utilities for YAML-based settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import os
import yaml


def get_repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path_str: str | Path) -> Path:
    """Resolve a path relative to the repo root, expanding env vars."""
    expanded = os.path.expandvars(str(path_str))
    path = Path(expanded)
    if path.is_absolute():
        return path
    return get_repo_root() / path


def load_yaml(path_str: str | Path) -> Dict[str, Any]:
    """Load a YAML file into a dictionary.

    Raises FileNotFoundError if the file does not exist.
    """
    path = resolve_path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"YAML config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data
