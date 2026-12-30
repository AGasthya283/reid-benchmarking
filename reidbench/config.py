"""Benchmark config: one main YAML file plus one file per added checkpoint in ``checkpoints/`` next to it."""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def config_path(path=None) -> Path:
    return Path(path or os.environ.get("REIDBENCH_CONFIG") or ROOT / "configs" / "benchmark.yaml")


def check_name(name: str) -> str:
    """Model names end up in file names and in run tags of the form tracker__model."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or "__" in name or name == "none":
        raise ValueError(f"bad model name {name!r}: use letters, digits, '_' and '-', no '__', and not 'none'")
    return name


def load_config(path=None) -> dict:
    path = config_path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = cfg["reid_models"] = cfg.get("reid_models") or {}
    for f in sorted((path.parent / "checkpoints").glob("*.yaml")):
        name = check_name(f.stem)
        if name in models:
            raise ValueError(f"model {name!r} is defined both in {path} and in {f}")
        spec = yaml.safe_load(f.read_text(encoding="utf-8"))
        if not isinstance(spec, dict) or "backend" not in spec:
            raise ValueError(f"{f} is not a model entry: it needs at least a 'backend' key")
        models[name] = spec
    cfg.setdefault("device", "auto")
    return cfg
