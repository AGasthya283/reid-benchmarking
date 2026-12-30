"""Where intermediate results are stored, and whether they still belong to the current config and files.

Everything is filed under the dataset name: ``cache/<dataset>/{dets,emb}/<detector>/...`` and ``cache/<dataset>/gmc``.
"""
from __future__ import annotations

import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

NO_REID = "none"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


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


class Cache:
    def __init__(self, cfg: dict, root: Path):
        self.cfg, self.root = cfg, Path(root)
        self.dir = self.root / "cache" / cfg["dataset"]["name"]

    def dets(self, seq: str) -> Path:
        return self.dir / "dets" / self.cfg["detector"]["name"] / f"{seq}.npz"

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
        return p.exists() and want.items() <= read_json(p.with_suffix(".json")).items()

    def run_inputs(self, tracker: str, model: str, seqs) -> dict:
        """Everything that decides the scores of a run. Runs are comparable when the shared parts are equal."""
        made_with = None
        if model != NO_REID:
            now = self.fingerprint(model)
            made_with = {s: now or read_json(self.emb(model, s).with_suffix(".json")).get("fingerprint") for s in seqs}
        return {"rules": self.cfg["dataset"].get("benchmark", "MOT17"), "params": self.cfg["trackers"][tracker],
                "filter": self.cfg["output_filter"], "boxes": {s: self._keys(s)[0] for s in seqs},
                "embeddings": made_with}

    def run_current(self, tag_dir: Path, seqs) -> bool:
        """Was this tracker__model run made from the current inputs?"""
        tracker, model = tag_dir.name.split("__", 1)
        if tracker not in self.cfg["trackers"] or (model != NO_REID and model not in self.cfg["reid_models"]):
            return False
        # Through JSON, as the saved copy has been.
        return read_json(tag_dir / "inputs.json") == json.loads(json.dumps(self.run_inputs(tracker, model, seqs)))
