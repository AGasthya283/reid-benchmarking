# reid-benchmarking

A ready-made benchmark for **person re-identification (ReID) checkpoints inside multi-object
trackers**. Upload a checkpoint or a person detector in the dashboard, or register it with one command, and
benchmark it in every tracker with MOTA, MOTP, HOTA, IDF1, IDP, IDR and ID switches
([how to](#benchmark-your-own-models)).
The published results are on MOT17. All paths are relative to the repository root.

The defaults are **YOLOv8 nano** as detector and **OSNet-AIN x1.0** (MSMT17) as ReID model
([results](#results-with-the-default-models)).

The main published grid is **3 trackers x 3 ReID models (+ a no-ReID baseline)**, on YOLO26-L detections:

| Trackers | ReID models |
|---|---|
| Deep OC-SORT (Maggiolino et al., ICIP 2023) | `yolo26n-reid.onnx` (see [stand-in note](#yolo26n-reidonnx-stand-in)) |
| TrackTrack (Shim et al., CVPR 2025) | deep-person-reid / torchreid: OSNet x1.0, MSMT17 |
| FastTracker (Hashempoor & Hwang, 2025) | fast-reid: SBS(R50-ibn), MSMT17 |

**Results: [`results/MOT17-50__yolo26l_1280/RESULTS.md`](results/MOT17-50__yolo26l_1280/RESULTS.md)**
(also `results.csv`, `results_per_sequence.csv`, `metrics.json`, `speed.json`).
[OSNet-AIN with the same detections](#osnet-ain-with-yolo26-l) has a table of its own.

### Headline results (MOT17-50, YOLO26-L detections, CPU)

HOTA per tracker x ReID model (best per tracker in bold). IDSW in brackets.

| Tracker | none | `yolo26n_reid` | OSNet x1.0 | FastReID SBS-R50ibn |
|---|---:|---:|---:|---:|
| Deep OC-SORT | 43.49 (121) | 43.41 (117) | 43.45 (113) | **43.98** (111) |
| TrackTrack | - | 47.21 (102) | **48.00** (91) | 47.61 (88) |
| FastTracker | 45.29 (170) | 46.19 (143) | **46.22** (143) | 46.20 (147) |
| *ReID ms/crop (bs 32, 4 CPU threads)* | - | 1.1 | 62.1 | 243.8 |

Takeaways:

- **The tracker matters far more than the ReID model.** TrackTrack leads with every ReID model (+3.6-4.5 HOTA over Deep OC-SORT); the spread between ReID models within one tracker is <= 0.8 HOTA.
- **ReID reduces ID switches in both trackers that can run without it.** FastTracker gains the most (170 -> 143-147 IDSW, +0.9 HOTA). Deep OC-SORT drops from 121 to 111-117 IDSW, but its HOTA barely moves (-0.1 to +0.5).
- **Dedicated person-ReID models give a small gain over the generic stand-in** in TrackTrack and Deep OC-SORT (-11 to -14 IDSW in TrackTrack), with no clear winner between OSNet and FastReID.
- **OSNet x1.0 is the best accuracy/cost trade-off**: best TrackTrack HOTA at about 4x less compute than FastReID. The ImageNet stand-in is ~60x cheaper still and recovers most of the gain.
- Tracker defaults were tuned for MOT17-trained detectors; with this COCO detector, lowering thresholds helps a lot (e.g. FastTracker `track_thresh` 0.7 -> 0.5: +5.5 HOTA on MOT17-02/04 in the Test bench). The grid uses the published defaults unchanged.

### Results with the default models

MOT17-50, YOLOv8 nano detections (640 px), NVIDIA GTX 1050 Ti. Full tables:
[`results/MOT17-50__yolov8n_640/RESULTS.md`](results/MOT17-50__yolov8n_640/RESULTS.md).

| Tracker | ReID | HOTA | MOTA | MOTP | IDF1 | IDP | IDR | IDSW | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | none | 33.23 | 24.31 | 83.13 | 35.46 | 82.18 | 22.61 | 75 | 64.4 |
| Deep OC-SORT | OSNet-AIN | 33.58 | 24.34 | 83.10 | 36.14 | 83.68 | 23.05 | 74 | 3.3 |
| TrackTrack | OSNet-AIN | **36.94** | 27.09 | 82.03 | 40.44 | 83.03 | 26.73 | 44 | 3.3 |
| FastTracker | none | 36.14 | 25.53 | 81.11 | 39.50 | 81.43 | 26.08 | 61 | 70.0 |
| FastTracker | OSNet-AIN | 36.45 | 25.53 | 81.12 | 39.83 | 81.97 | 26.30 | 57 | 3.4 |

FPS covers detector, ReID and association (not camera motion). Detector and ReID were timed on 30 frames of the
crowded MOT17-04, with about 50 people per frame; association is the average over all sequences.

- **The detector is the limit here.** Most errors are missed people (low IDR and MOTA, high IDP); HOTA is 9 to 11 points
  below the same tracker on YOLO26-L.
- **OSNet-AIN adds about 0.3 HOTA** and saves 1 to 4 ID switches in the two trackers that can run without ReID. With so
  few detections this is a weak test of a ReID model; the next table uses a stronger detector.

### OSNet-AIN with YOLO26-L

MOT17-50, the YOLO26-L detector of the main grid, NVIDIA GTX 1050 Ti. Full tables:
[`results/MOT17-50__yolo26l_1280.gpu/RESULTS.md`](results/MOT17-50__yolo26l_1280.gpu/RESULTS.md).

| Tracker | ReID | HOTA | MOTA | MOTP | IDF1 | IDP | IDR | IDSW | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | none | 43.49 | 36.03 | 84.02 | 50.00 | 81.63 | 36.03 | 121 | 6.8 |
| Deep OC-SORT | OSNet-AIN | 43.72 | 36.04 | 84.01 | 50.34 | 82.20 | 36.28 | 116 | 2.6 |
| TrackTrack | OSNet-AIN | **47.82** | 39.98 | 82.99 | 55.36 | 81.23 | 41.99 | 89 | 2.6 |
| FastTracker | none | 45.29 | 37.05 | 82.00 | 52.01 | 75.52 | 39.66 | 170 | 6.9 |
| FastTracker | OSNet-AIN | 46.22 | 37.22 | 82.04 | 53.26 | 77.32 | 40.62 | 143 | 2.6 |

FPS was measured as above, here with about 40 people per frame.

- **The runs without ReID give the same scores as in the main grid** (HOTA, AssA, IDF1, DetA, MOTA, IDSW, FP and FN),
  although detection ran on a GPU instead of a CPU and the metrics of this repository replaced TrackEval.
- **OSNet-AIN is on par with the ReID models of the main grid**: within 0.3 HOTA of the best one in every tracker. It
  saves 27 ID switches in FastTracker and 5 in Deep OC-SORT, compared with no ReID.

## Protocol

The point is to isolate the effect of the appearance model, so everything except the ReID model is
held fixed:

1. **Detections are computed once per detector** (`scripts/run_detection.py`) and shared by every run. The
   main published grid uses Ultralytics **YOLO26-L** at 1280 px, the default is **YOLOv8 nano** at 640 px (both COCO,
   person class, conf >= 0.10, class-agnostic NMS).
   Two sets are cached per frame: NMS IoU 0.80 (the standard set every tracker receives) and
   NMS IoU 0.95 (the extra "loose" set TrackTrack uses to recover suppressed detections; the 0.80
   set is obtained by re-applying NMS to it).
2. **Camera-motion compensation is computed once** (BoT-SORT sparse-optical-flow GMC, the method
   TrackTrack's released GMC files use) and fed to the trackers that use CMC (Deep OC-SORT, TrackTrack).
   FastTracker has no CMC.
3. **Embeddings are computed once per ReID model** for every box any tracker can consume (the
   whole 0.80 set + loose boxes above TrackTrack's detection threshold), L2-normalised, cached.
4. **Trackers** run from the caches with their published MOT17 hyper-parameters
   (`configs/benchmark.yaml`). The same output filter is applied to all of them (box area > 100,
   w/h <= 1.6, the ByteTrack/TrackTrack MOT17 convention). **No offline post-processing**
   (no interpolation / GBI / AFLink), so these are online results.
5. **Evaluation** with the metrics defined in [`reidbench/metrics`](reidbench/metrics/__init__.py)
   (see [Metrics](#metrics)), pedestrian class, standard MOT17 preprocessing (distractor classes
   removed). The results of the main grid were scored with TrackEval, before these metrics were added.

### Metrics

All metrics are implemented in this repository with NumPy and SciPy only. The vendored TrackEval is
kept as a cross-check: `tests/test_metrics.py` compares every value of both implementations on
simulated scenes with the MOT15, MOT16, MOT17 and MOT20 rules.

| Metric | Definition | Better |
|---|---|---|
| MOTA | 1 - (FN + FP + IDSW) / GT boxes | higher |
| MOTP | mean IoU of the matched boxes (the MOTChallenge form, not a distance) | higher |
| IDSW | times a ground-truth person is matched to a different track ID than the last time | lower |
| IDP | IDTP / (IDTP + IDFP) | higher |
| IDR | IDTP / (IDTP + IDFN) | higher |
| IDF1 | 2 IDTP / (2 IDTP + IDFP + IDFN) | higher |
| HOTA | mean over 19 IoU thresholds (0.05 to 0.95) of sqrt(DetA x AssA) | higher |

MOTA, MOTP and IDSW match boxes frame by frame at IoU >= 0.5. IDP, IDR and IDF1 match whole
trajectories one to one. **For comparing ReID models, look at IDF1, AssA and IDSW first**: MOTA and
MOTP mostly reflect the detector. The results of the main grid
do not include MOTP, IDP and IDR yet; they show as `-` or are hidden until the benchmark is run again.
Also reported: DetA, AssA, LocA, TP, FP, FN, MT, PT, ML and Frag.

To score the output of any tracker (one MOT-format `<sequence>.txt` per sequence; the images are
optional):

```bash
python scripts/evaluate_tracks.py --gt data/MOT17-50/train --tracks path/to/results
```

### Dataset: MOT17-50

`MOT17-50` = all 7 MOT17 *train* sequences (FRCNN versions: 02, 04, 05, 09, 10, 11, 13), **first 50%
of the frames of each sequence**, 2,652 frames with ground truth. It is distributed as a GitHub
release asset by BoxMOT and is used here because motchallenge.net, Hugging Face and Google Drive are
not reachable from the machine the benchmark was built on. Caveats:

* It is not the usual "MOT17 half-val" split (that is the *second* half of each sequence), so
  numbers are not directly comparable with papers' ablation tables.
* COCO-trained YOLO detections are used instead of the MOT17-trained YOLOX-X the trackers were
  tuned with, so absolute HOTA/MOTA are well below paper numbers (lower DetA). The ReID comparison is
  still apples-to-apples because every run sees identical detections.

To use full MOT17: put it in MOT layout under `data/` and change `dataset.name` and
`dataset.split_dir` in the config. For MOT15, MOT16 or MOT20 also set `dataset.benchmark`, which
selects the evaluation rules.

## Quick start

```bash
git clone <this repo> reid-benchmarking && cd reid-benchmarking
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt       # NVIDIA GPU: read "GPU" below first
bash scripts/setup.sh                 # pinned third-party ReID code, weights, MOT17-50 (sha256-checked)
python scripts/run_detection.py       # stage 1, cached in cache/           (yolo26l_1280: ~30 min on 4 CPU cores)
python scripts/run_benchmark.py       # GMC -> embeddings -> tracking -> evaluation -> RESULTS.md
python scripts/benchmark_speed.py     # isolated speed numbers -> speed.json (then re-run --stages report); --reid NAME for one model
python scripts/sanity_reid.py         # GT-crop sanity check of every ReID model (rank-1 across 15 frames)
```

Every stage is cached; `run_benchmark.py --stages track eval report --trackers deepocsort --reid none`
etc. re-runs a subset. Embeddings and tracks are made again when the checkpoint, its preprocessing, the
detections or the tracker parameters change. Add `--detector yolo26l_1280` to `run_detection.py`,
`run_benchmark.py` and `benchmark_speed.py` to use the detector of the main published grid; every detector has its
own results folder.

A results table only holds runs made from the same detections, parameters and rules; others are left out
with a message. The published results do not record their inputs, so your first run replaces them in your
working copy. To keep them, add `--label NAME` to `run_benchmark.py`, `benchmark_speed.py` and `make_videos.py`: the
results then go to `results/<dataset>__<detector>.NAME`. Runs with `--seqs` go to a results folder of their own.

### GPU

Detection and ReID use an NVIDIA GPU when there is one (`device: auto` in the config, or `--device cpu`
/ `--device cuda` on the command line). Tracking itself runs on the CPU. GPU load, video memory, power
and temperature are recorded for each model with `nvidia-smi` and shown in the report and the app. The
numbers cover the whole GPU, so close other GPU programs before measuring.

ONNX ReID models run on the GPU in batches of 8 (`batch_size` in the model's entry changes it). Smaller batches are
padded, because onnxruntime tunes itself again for every new batch size. Loading a model includes that tuning,
about 10 seconds on a GTX 1050 Ti.

Recent PyTorch builds no longer support older cards such as the GTX 10 series. For those, install the
CUDA 12.6 build before the other requirements:

```bash
pip install torch torchvision --index-url <PyTorch wheel index>/cu126
```

## Testing platform (Streamlit)

```bash
python scripts/make_videos.py --raw          # simulated test videos: MOT17 sequences as H.264 camera feeds
streamlit run app/streamlit_app.py           # open the URL that Streamlit prints
```

The address and port defaults live in `.streamlit/config.toml`. The app only accepts connections from
the same machine by default, because it has no login and accepts file uploads. Override the defaults
with environment variables instead of editing the file:

| Variable | Default | Purpose |
|---|---|---|
| `STREAMLIT_SERVER_ADDRESS` | `localhost` | address to listen on; use `0.0.0.0` only in a container or behind an authenticated proxy |
| `STREAMLIT_SERVER_PORT` | `8501` | port to listen on |

The detector chosen in the sidebar applies to every page. Pick `yolo26l_1280` to see the main published grid.
When a detector has several sets of results (`--label`), **Results** in the sidebar switches between them.
Runs made with a model that was replaced since are hidden until the benchmark is run again.

| Page | What it does |
|---|---|
| **Models** | upload a detector or a ReID checkpoint, set its input options, and get it checked and registered |
| **Leaderboard** | all tracker x ReID runs (HOTA / AssA / IDF1 / IDP / IDR / IDSW / MOTA / MOTP), grouped bar chart, per-sequence heat-table, isolated speed numbers |
| **Video viewer** | two runs side by side on a sequence: frame scrubber or rendered MP4, ID colours + trails, optional GT boxes, ID switches vs GT flagged in red |
| **Live replay** | a sequence streamed as a simulated camera feed (real-time, 0.25-4x or max speed) and tracked online frame by frame from the benchmark caches; live counters for active tracks, identities and association latency |
| **Test bench** | pick tracker + ReID + sequences, move the hyper-parameter sliders, *Run & evaluate*: re-tracks from the caches and scores them in seconds, with deltas against the benchmark defaults; download the parameters as YAML |
| **Test videos** | the full live chain (detector -> ReID -> GMC -> tracker) on a simulated test video or an uploaded clip, with per-stage latency, and downloadable annotated MP4 + MOT-format tracks |

| Video viewer | Live replay |
|---|---|
| ![viewer](docs/screenshots/viewer.png) | ![live](docs/screenshots/live.png) |
| **Test bench** | **Test videos** |
| ![bench](docs/screenshots/bench.png) | ![test videos](docs/screenshots/videos.png) |

Example output: [`docs/demo_tracktrack_yolo26n_reid_MOT17-09.mp4`](docs/demo_tracktrack_yolo26n_reid_MOT17-09.mp4)

Annotated result videos for the benchmark runs can also be rendered offline:
`python scripts/make_videos.py --tracked [--runs tracktrack__osnet_x1_0_msmt17] [--seqs MOT17-04]`.

## Layout

```
configs/benchmark.yaml        dataset, detector, ReID models, tracker hyper-parameters
configs/checkpoints/          one file per added ReID checkpoint
configs/detectors/            one file per added detector
reidbench/
  config.py                   loads the config and the added models
  register.py                 checks and registers uploaded models (dashboard and command line)
  cache.py                    where cached data is stored and whether it is still valid
  gpu.py                      device selection, GPU usage tracking
  data.py                     MOT sequence loading, evaluation GT folder
  detect.py                   stage 1 (detections, two NMS sets)
  gmc.py                      sparse-optical-flow camera-motion compensation
  reid/backends.py            ReID backends: onnx | torchscript | torchreid | fastreid | custom (+ ONNX export & parity check)
  runners.py                  feeds cached inputs to each tracker, uniform output filter
  metrics/                    MOTA, MOTP, IDSW, IDP, IDR, IDF1, HOTA
  evaluate.py / report.py     scoring of tracker outputs, RESULTS.md / CSV generation
  trackers/deepocsort/        vendored Deep OC-SORT   (MIT)  - see "Tracker changes"
  trackers/tracktrack/        vendored TrackTrack     (MIT)
  trackers/fasttracker/       vendored FastTracker    (MIT)
  third_party/trackeval/      vendored TrackEval      (MIT), cross-check only
  online.py / viz.py          frame-by-frame tracking (live/replay) and drawing / H.264 video rendering
app/streamlit_app.py          testing platform
scripts/                      setup, checkpoint registration, detection, pipeline, speed, sanity, videos, yolo26n-reid export
results/<dataset>__<detector>/  committed metrics + timings
```

`third_party/` (deep-person-reid, fast-reid), `weights/`, `data/` and `cache/` are
git-ignored and recreated by `scripts/setup.sh` and the pipeline.

## ReID models

| key | code | weights | input | notes |
|---|---|---|---|---|
| `osnet_ain_x1_0_msmt17` (default) | onnxruntime | `osnet_ain_x1_0_msmt17.onnx`, a third-party ONNX export at a fixed revision (sha256 checked) | 256x128 | trained on MSMT17. The author's weights repository says MIT (2026); in 2022 the author wrote that the pre-trained models are for research purpose only |
| `yolo26n_reid` | onnxruntime | `weights/yolo26n-reid.onnx` | 256x128 | stand-in, see below |
| `osnet_x1_0_msmt17` | [KaiyangZhou/deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) @ f8cd150 | `osnet_x1_0_msmt17.pth` (torchreid model zoo) | 256x128 | official link is Google Drive; setup uses a byte-identical GitHub copy (sha256 checked; found identical in two independent repos; 1041-class MSMT17 head) |
| `fastreid_sbs_r50ibn_msmt17` | [JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid) @ c9bc3ce | `msmt_sbs_R50-ibn.pth` (fast-reid v0.1.1 model zoo) | 384x128 | the zoo checkpoint uses the pre-refactor key `heads.bnneck.*`; fast-reid's own `Checkpointer` **silently skips it** (leaving a random BNNeck and cosine similarities of ~0.98 between everyone). We remap to `heads.bottleneck.0.*` and load strictly |

The PyTorch models are exported to ONNX once and run with onnxruntime (`runtime: onnx`); the export
is checked against PyTorch (cosine >= 0.9999) every time it is loaded. Set `runtime: torch` to run
PyTorch directly. `scripts/sanity_reid.py` gives identical results for both runtimes.

### `yolo26n-reid.onnx` stand-in

There is no public `yolo26n-reid` / `yolov26n-reid.onnx` checkpoint. If you have one, copy it to
`weights/` and set `reid_models.yolo26n_reid.weights` (and `mean`/`std`/`input_hw` if it expects
something else); nothing else changes. Until then `scripts/export_yolo26n_reid_onnx.py` builds the
equivalent of what Ultralytics' own tracker ReID uses: the **ImageNet-pretrained YOLO26n-cls**
backbone + head conv + global-average-pool (1280-d pre-logit embedding), exported to ONNX. It has
never seen person-ReID data, so treat it as the "generic features" baseline.

## Tracker changes

The trackers are vendored from their official repositories (MIT) and changed only where needed to
take pre-computed inputs; association logic and hyper-parameters are the published ones.

* **Deep OC-SORT** ([GerardMaggiolino/Deep-OC-SORT](https://github.com/GerardMaggiolino/Deep-OC-SORT) @ 6bb51d0):
  `update(dets, embs, affine)` instead of computing embeddings / CMC internally; single embedding per box
  (`grid_off`); fixed an upstream crash when embeddings are off (adaptive weighting called on an int).
* **TrackTrack** ([kamkyu94/TrackTrack](https://github.com/kamkyu94/TrackTrack) @ ee7f1c5):
  warp matrix passed to `update()` instead of being read from `GMC-<seq>.txt`; vectorised (identical)
  IoU. TrackTrack's cost always includes cosine distance, so it has no "no-ReID" row.
* **FastTracker** ([Hamidreza-Hashempoor/FastTracker](https://github.com/Hamidreza-Hashempoor/FastTracker) @ d35eeda):
  FastTracker's association is motion/IoU only (its "occlusion-aware re-identification" is
  geometric). To benchmark it *with* ReID we added the BoT-SORT appearance fusion to its first and
  unconfirmed association steps: `cost = min(IoU-cost x score, emb_cost)` where
  `emb_cost = (1 - cos)/2`, set to 1 when `> 0.25` or when IoU distance `> 0.5`; track features are
  an EMA (alpha 0.9). The `none` row is the unmodified FastTracker association. Scene-specific
  ROI/cone constraints (designed for its traffic benchmark) are disabled for MOT17.

## Benchmark your own models

In the dashboard: open **Models**, choose the file and its options, and upload it. From then on every page and
script knows the model. Uploads are stored in `weights/uploads/`. On the command line:

```bash
python scripts/add_detector.py --name my_detector --weights weights/my_detector.pt --imgsz 640
python scripts/run_detection.py --detector my_detector
python scripts/add_checkpoint.py --name my_model --weights weights/my_model.onnx
python scripts/run_benchmark.py --detector my_detector --reid my_model none   # every tracker, compared with no ReID
```

`add_checkpoint.py` loads the model, checks that its features are usable, prints its size and speed, and
writes `configs/checkpoints/my_model.yaml`. Detections and camera motion are reused, so only the new model has
to run. Leave out `--detector` to use the default one.

**Detectors** can be Ultralytics `.pt` files or ONNX exports made with `nms=False`. The person class is found by
name; give `--classes` when the file has no class names. ReID checkpoints can be:

| Checkpoint | Extra options |
|---|---|
| ONNX (`.onnx`) | none |
| TorchScript archive | none |
| deep-person-reid weights | `--backend torchreid --arch osnet_x1_0` |
| fast-reid weights | `--backend fastreid --fastreid-config configs/MSMT17/sbs_R50-ibn.yml` |
| any other PyTorch model | `--factory my_package.my_module:build`, a function that takes the weights path and returns the model |

* **Preprocessing must match the training of the model**, and a file does not say what that was. The
  default is RGB, 256x128 (or the size fixed in the ONNX file) with ImageNet mean and std. Change it with
  `--input-size`, `--mean`, `--std`, `--no-normalize` and `--bgr`. Wrong values give poor scores, not errors.
* **Only load models you trust.** PyTorch files, TorchScript files and factories can run code, so the dashboard
  asks for confirmation. ONNX files contain no Python code.
* A new weights file under the same name is noticed automatically. After changing the code of a factory,
  run `run_benchmark.py --force`.
* Added models are local: `configs/checkpoints/` and `configs/detectors/` are git-ignored because they can hold
  local paths.
* **Speed comparisons:** PyTorch checkpoints run in PyTorch by default. Add `--runtime onnx` to time them on
  the same runtime as the models above.
* **Other data:** any dataset in MOT layout works. Set `dataset.split_dir` and give it its own
  `dataset.name`, or keep several configs and choose one with `--config` or `REIDBENCH_CONFIG`.

**New tracker:** add a runner in `reidbench/runners.py` (`step(std_dets, std_embs, loose_dets, loose_embs, warp)`
-> list of `(id, x, y, w, h, score)`), its name in `TRACKER_NAMES`, and its parameters under `trackers`
in the config.

## References

Full BibTeX entries, with the licence or terms of each item, are in [`references.bib`](references.bib).
The keys below point to them.

| Used for | Keys |
|---|---|
| Trackers | `maggiolino2023deepocsort`, `shim2025tracktrack`, `hashempoor2025fasttracker` |
| Methods the trackers build on | `aharon2022botsort` (camera motion, ReID fusion), `zhang2021bytetrack` (output filter) |
| Evaluation | `bernardin2008clearmot`, `luiten2021hota`, `luiten2020trackeval` |
| ReID models | `zhou2022osnetain`, `zhou2019osnet`, `zhou2019torchreid`, `he2023fastreid` |
| Detectors | `jocher2023yolov8`, `jocher2026yolo26`; `ge2021yolox` (mentioned for comparison only) |
| Checkpoints | `ckpt_yolov8n`, `ckpt_osnet_ain_msmt17`, `ckpt_osnet_msmt17`, `ckpt_fastreid_sbs_msmt17`, `ckpt_yolo26` |

### Dataset credits

The datasets are not included in this repository, and this project uses them for non-commercial
research and education only.

| Dataset | Used for | Key | Terms |
|---|---|---|---|
| MOT17 | benchmark sequences and ground truth | `milan2016mot16`; `brostrom2023boxmot` (MOT17-50 archive) | CC BY-NC-SA 3.0, non-commercial |
| MOT15, MOT20 | evaluation rules only, no data used yet | `lealtaixe2015mot15`, `dendorfer2020mot20` | CC BY-NC-SA 3.0, non-commercial |
| MSMT17 | training data of the OSNet, OSNet-AIN and FastReID weights | `wei2018msmt17` | scientific research only, no commercial use, no redistribution |
| COCO | training data of the YOLOv8 and YOLO26 detectors | `lin2014coco` | annotations CC BY 4.0; images follow the Flickr terms of use |
| ImageNet | training data of the YOLO26n-cls stand-in | `russakovsky2015imagenet` | not confirmed from the official site; used here for non-commercial research and education only |

The screenshots and demo video in `docs/` contain MOT17 frames with tracking overlays added. They are
shared under the same CC BY-NC-SA 3.0 licence as MOT17, not under the licence of the code.

## Licences

Vendored trackers and TrackEval are MIT (licence files kept next to the code). deep-person-reid (MIT)
and fast-reid (Apache-2.0) are fetched by `scripts/setup.sh`, not vendored.
Weights keep their original licences. Ultralytics YOLOv8 and YOLO26 weights are AGPL-3.0.
