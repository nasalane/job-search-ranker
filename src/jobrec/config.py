"""Configuration loading and global paths.

A thin wrapper around the YAML config so the rest of the codebase can do
``from jobrec.config import CFG`` and access settings with attribute/dict access,
while keeping every tunable in one human-readable file.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# Project root = two levels up from this file (src/jobrec/config.py -> root).
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"


class Config(dict):
    """Dict that also supports attribute access and nested resolution."""

    def __getattr__(self, item: str) -> Any:
        try:
            val = self[item]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(item) from exc
        return Config(val) if isinstance(val, dict) else val

    def get_path(self, key: str) -> Path:
        """Resolve a path under ``paths`` relative to the project root."""
        p = Path(self["paths"][key])
        return p if p.is_absolute() else ROOT / p


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh)
    cfg = Config(raw)
    # Ensure output dirs exist so downstream code can write freely.
    for key in ("raw_dir", "processed_dir", "artifacts_dir"):
        cfg.get_path(key).mkdir(parents=True, exist_ok=True)
    return cfg


# Eagerly loaded singleton for convenience; tests can call load_config() afresh.
CFG = load_config()
