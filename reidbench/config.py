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
    """Names end up in file and folder names and in run tags of the form tracker__model."""
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", name) or "__" in name or name == "none":
        raise ValueError(f"bad name {name!r}: use letters, digits, '_' and '-', no '-' at the start, "
                         "no '__', and not 'none'")
    return name


def results_dir(cfg: dict, root: Path) -> Path:
    """The results folder of the dataset, detector and label. Names have no dot, so a label cannot be mistaken for
    a part of the detector's name."""
    label = f".{cfg['label']}" if cfg.get("label") else ""
    return Path(root) / "results" / f"{cfg['dataset']['name']}__{cfg['detector']['name']}{label}"


def result_sets(cfg: dict, root: Path) -> dict:
    """Existing results folders of the dataset and detector by label. The one without a label ("") comes first,
    unless only the others have scores."""
    main = results_dir({**cfg, "label": None}, root)
    labelled = {p.name[len(main.name) + 1:]: p for p in sorted(main.parent.glob(f"{main.name}.*"))
                if (p / "metrics.json").is_file()}
    # "__" marks results of only some sequences, see run_dir() in scripts/run_benchmark.py
    labelled = {label: p for label, p in labelled.items() if "__" not in label}
    if not labelled or (main / "metrics.json").is_file():
        return {"": main, **labelled}
    return {**labelled, "": main} if main.is_dir() else labelled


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


def load_config(path=None, detector=None, label=None) -> dict:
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
    if label == "main":
        raise ValueError("the label 'main' stands for the results without a label")
    cfg["label"] = None if label is None else check_name(label)
    return cfg
