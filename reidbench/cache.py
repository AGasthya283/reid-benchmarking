"""Where intermediate results are stored, and whether they still belong to the current config and files.

Everything is filed under the dataset name: ``cache/<dataset>/{dets,emb}/<detector>/...`` and ``cache/<dataset>/gmc``.
"""
from __future__ import annotations

import hashlib
import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

NO_REID = "none"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def read_record(path: Path) -> dict:
    """What something was made from. A damaged record (power cut, full disk) matches nothing, so the work is redone."""
    try:
        return read_json(path)
    except ValueError:
        return {"fingerprint": "unreadable"}


def _crc(*arrays) -> str:
    c = 0
    for a in arrays:
        c = zlib.crc32(np.ascontiguousarray(a).tobytes(), c)
    return f"{c:08x}"


def embed_mask(d: dict, cfg: dict) -> np.ndarray:
    """Boxes whose appearance any tracker can consume: the whole standard set (TrackTrack uses
    features of low-score detections too) + loose-set boxes above TrackTrack's det_thr (its
    recovered "deleted" detections). Everything else is never read."""
    tracktrack = cfg["trackers"].get("tracktrack")
    return d["std"] | (d["score"] > tracktrack["det_thr"]) if tracktrack else d["std"]


@lru_cache(maxsize=512)
def _box_keys(path: str, mtime_ns: int, trackers: str) -> tuple[str, str]:
    with np.load(path) as z:
        d = {k: z[k] for k in ("frame", "box", "score", "std")}
    need = embed_mask(d, {"trackers": json.loads(trackers)})
    return _crc(d["frame"], d["box"], d["score"], d["std"]), _crc(d["frame"], d["box"], need)


@lru_cache(maxsize=128)
def _fingerprint(spec: str, mtime_ns: int, size: int) -> str:
    from .reid.backends import fingerprint

    return fingerprint(json.loads(spec))


@lru_cache(maxsize=32)
def _file_hash(path: str, mtime_ns: int, size: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


class Cache:
    def __init__(self, cfg: dict, root: Path):
        self.cfg, self.root = cfg, Path(root)
        self.dir = self.root / "cache" / cfg["dataset"]["name"]

    def dets(self, seq: str) -> Path:
        return self.dir / "dets" / self.cfg["detector"]["name"] / f"{seq}.npz"

    def det_fingerprint(self) -> str | None:
        """Detector weights and settings. None when the weights are not on this computer."""
        d = self.cfg["detector"]
        p = self.root / d["weights"]
        if not p.is_file():
            return None
        files = [f for f in (p, p.with_name(p.name + ".data")) if f.is_file()]  # .data: weights of a large ONNX model
        weights = "-".join(_file_hash(str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files)
        settings = [d.get(k) for k in ("imgsz", "conf", "nms_loose", "nms_std")] + [list(d.get("classes", [0]))]
        return f"{weights}-{zlib.crc32(json.dumps(settings).encode()):08x}"

    def dets_current(self, seq: str) -> bool:
        """Detections made before fingerprints were recorded, or whose weights are gone, are taken as they are."""
        p = self.dets(seq)
        if not p.exists():
            return False
        made, now = read_record(p.with_suffix(".json")).get("fingerprint"), self.det_fingerprint()
        return made is None or now is None or made == now

    def gmc(self, seq: str) -> Path:
        return self.dir / "gmc" / f"{seq}.npy"

    def emb(self, model: str, seq: str) -> Path:
        """The features; the .json next to them says what they were made from."""
        return self.dir / "emb" / self.cfg["detector"]["name"] / model / f"{seq}.npy"

    def _keys(self, seq):
        p = self.dets(seq)
        return _box_keys(str(p), p.stat().st_mtime_ns, json.dumps(self.cfg["trackers"], sort_keys=True))

    def fingerprint(self, model: str) -> str | None:
        """None when the weights are not on this computer, so nothing can be compared."""
        spec = self.cfg["reid_models"][model]
        size = mtime = 0
        if spec.get("weights"):
            p = self.root / spec["weights"]
            if not p.is_file():
                return None
            size, mtime = p.stat().st_size, p.stat().st_mtime_ns
        return _fingerprint(json.dumps(spec, sort_keys=True), mtime, size)

    def emb_inputs(self, model: str, seq: str) -> dict:
        return {"fingerprint": self.fingerprint(model), "boxes": self._keys(seq)[1]}

    def emb_current(self, model: str, seq: str) -> bool:
        p = self.emb(model, seq)
        want = {k: v for k, v in self.emb_inputs(model, seq).items() if v is not None}
        return p.exists() and want.items() <= read_record(p.with_suffix(".json")).items()

    def run_inputs(self, tracker: str, model: str, seqs) -> dict:
        """Everything that decides the scores of a run. Runs are comparable when the shared parts are equal."""
        made_with = None
        if model != NO_REID:
            now = self.fingerprint(model)
            made_with = {s: now or read_record(self.emb(model, s).with_suffix(".json")).get("fingerprint") for s in seqs}
        return {"rules": self.cfg["dataset"].get("benchmark", "MOT17"), "params": self.cfg["trackers"][tracker],
                "filter": self.cfg["output_filter"], "boxes": {s: self._keys(s)[0] for s in seqs},
                "embeddings": made_with}

    def run_current(self, tag_dir: Path, seqs) -> bool:
        """Was this tracker__model run made from the current inputs?"""
        tracker, model = tag_dir.name.split("__", 1)
        if tracker not in self.cfg["trackers"] or (model != NO_REID and model not in self.cfg["reid_models"]):
            return False
        # Through JSON, as the saved copy has been.
        return read_record(tag_dir / "inputs.json") == json.loads(json.dumps(self.run_inputs(tracker, model, seqs)))

    def run_outdated(self, tag_dir: Path, seqs) -> bool:
        """Was the run made from something else than the current inputs? False when that cannot be told: the
        published runs do not record their inputs, and without the detections there is nothing to compare."""
        if not seqs or not (tag_dir / "inputs.json").exists() or not all(self.dets(s).exists() for s in seqs):
            return False
        model = tag_dir.name.split("__", 1)[1]
        if model in self.cfg["reid_models"] and self.fingerprint(model) is None and not all(
                read_record(self.emb(model, s).with_suffix(".json")).get("fingerprint") for s in seqs):
            return False  # neither the weights nor a record of them
        return not all(self.dets_current(s) for s in seqs) or not self.run_current(tag_dir, seqs)
