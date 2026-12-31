"""Benchmark config: one main YAML file, plus one file per added checkpoint in ``checkpoints/`` and per added
detector in ``detectors/`` next to it. A dataset says which kind of object is tracked; only the detectors that find
that object, and the ReID models meant for it, are offered."""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OBJECTS = ("person", "car", "boat")  # what a dataset can track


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


def _datasets(cfg: dict, path: Path) -> dict:
    """Every dataset by name, the default (the ``dataset:`` entry) first."""
    default = cfg["dataset"]
    found = {default["name"]: default}
    for name, spec in (cfg.get("datasets") or {}).items():
        check_name(name)
        if name in found:
            raise ValueError(f"dataset {name!r} is defined twice in {path}")
        if not isinstance(spec, dict) or "split_dir" not in spec:
            raise ValueError(f"{path}: dataset {name!r} needs at least a 'split_dir' key")
        found[name] = {**spec, "name": name}
    for name, spec in found.items():
        if spec.get("object", "person") not in OBJECTS:
            raise ValueError(f"{path}: dataset {name!r} tracks {spec['object']!r}; choose from {', '.join(OBJECTS)}")
    return found


def _classes_of(spec: dict, obj: str, name: str):
    """The detector's class numbers for this object, or None. A plain list means people."""
    classes = spec.get("classes", [0])
    if not isinstance(classes, dict):
        classes = {"person": classes}
    if set(classes) - set(OBJECTS):
        raise ValueError(f"detector {name!r}: 'classes' has unknown objects {sorted(set(classes) - set(OBJECTS))}; "
                         f"choose from {', '.join(OBJECTS)}")
    return classes.get(obj)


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


def load_config(path=None, detector=None, label=None, dataset=None) -> dict:
    """``detector`` and ``dataset`` select one of ``cfg["detectors"]`` and ``cfg["datasets"]``; the defaults are the
    ``dataset:`` entry and the detector that the dataset names, else the ``detector:`` entry. ``cfg["names"]`` lists every model, also those for other objects."""
    path = config_path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    obj = "person"
    if "dataset" in cfg:
        datasets = cfg["datasets"] = _datasets(cfg, path)
        if dataset is not None and dataset not in datasets:
            raise ValueError(f"unknown dataset {dataset!r} (known: {', '.join(datasets)})")
        cfg["dataset"] = datasets[dataset or next(iter(datasets))]
        obj = cfg["dataset"].get("object", "person")
        if cfg["dataset"].get("output_filter"):
            cfg["output_filter"] = {**(cfg.get("output_filter") or {}), **cfg["dataset"]["output_filter"]}
    elif dataset is not None:
        raise ValueError(f"{path} has no 'dataset' entry")
    models = cfg["reid_models"] = cfg.get("reid_models") or {}
    for f in sorted((path.parent / "checkpoints").glob("*.yaml")):
        name = check_name(f.stem)
        if name in models:
            raise ValueError(f"model {name!r} is defined both in {path} and in {f}")
        spec = yaml.safe_load(f.read_text(encoding="utf-8"))
        if not isinstance(spec, dict) or "backend" not in spec:
            raise ValueError(f"{f} is not a model entry: it needs at least a 'backend' key")
        models[name] = spec
    cfg["names"] = {"reid_models": list(models), "detectors": []}
    # Models made for this object come first; a model without 'objects' can be tried on anything.
    models = {k: v for k, v in models.items() if obj in ((v or {}).get("objects") or [obj])}
    cfg["reid_models"] = dict(sorted(models.items(), key=lambda kv: not (kv[1] or {}).get("objects")))
    if "detector" in cfg:
        every = _detectors(cfg, path)
        cfg["names"]["detectors"] = list(every)
        found = {n: _classes_of(spec, obj, n) for n, spec in every.items()}
        detectors = cfg["detectors"] = {n: {**spec, "classes": found[n]} for n, spec in every.items() if found[n]}
        if detector in every and detector not in detectors:
            raise ValueError(f"detector {detector!r} has no class for {obj!r}, the object of dataset "
                             f"{cfg['dataset']['name']!r}")
        if not detectors:
            raise ValueError(f"no detector in {path} has a class for {obj!r}")
        if detector is not None and detector not in detectors:
            raise ValueError(f"unknown detector {detector!r} (known: {', '.join(detectors)})")
        own = cfg.get("dataset", {}).get("detector")
        if own is not None and own not in detectors:
            raise ValueError(f"{path}: dataset {cfg['dataset']['name']!r} names the detector {own!r}, which is not "
                             f"defined or has no class for {obj!r}")
        cfg["detector"] = detectors[detector or own or next(iter(detectors))]
    elif detector is not None:
        raise ValueError(f"{path} has no 'detector' entry")
    cfg.setdefault("device", "auto")
    if label == "main":
        raise ValueError("the label 'main' stands for the results without a label")
    cfg["label"] = None if label is None else check_name(label)
    return cfg
