"""Benchmark config: one main YAML file, plus one file per added checkpoint in ``checkpoints/`` and per added
detector in ``detectors/`` next to it."""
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
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", name) or "__" in name or name == "none":
        raise ValueError(f"bad model name {name!r}: use letters, digits, '_' and '-', no '-' at the start, "
                         "no '__', and not 'none'")
    return name


def _detectors(cfg: dict, path: Path) -> dict:
    """Every detector by name, the default (the ``detector:`` entry) first."""
    default = {"classes": [0], **cfg["detector"]}
    found = {default["name"]: default}
    added = [(name, spec, path) for name, spec in (cfg.get("detectors") or {}).items()]
    added += [(f.stem, yaml.safe_load(f.read_text(encoding="utf-8")), f)
              for f in sorted((path.parent / "detectors").glob("*.yaml"))]
    fill = {k: default[k] for k in ("imgsz", "conf", "nms_loose", "nms_std") if k in default}
    for name, spec, source in added:
        check_name(name)
        if name in found:
            raise ValueError(f"detector {name!r} is defined twice (again in {source})")
        if not isinstance(spec, dict) or "weights" not in spec:
            raise ValueError(f"{source}: detector {name!r} needs at least a 'weights' key")
        found[name] = {**fill, "classes": [0], **spec, "name": name}
    return found


def load_config(path=None, detector=None) -> dict:
    """``detector`` selects one of ``cfg["detectors"]``; the default is the ``detector:`` entry."""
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
    if "detector" in cfg:
        detectors = cfg["detectors"] = _detectors(cfg, path)
        if detector is not None and detector not in detectors:
            raise ValueError(f"unknown detector {detector!r} (known: {', '.join(detectors)})")
        cfg["detector"] = detectors[detector or next(iter(detectors))]
    elif detector is not None:
        raise ValueError(f"{path} has no 'detector' entry")
    cfg.setdefault("device", "auto")
    return cfg
