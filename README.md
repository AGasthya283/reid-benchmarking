# reid-benchmarking

A ready-made benchmark for **re-identification (ReID) checkpoints inside multi-object
trackers**, for people, vehicles and ships. Upload a checkpoint or a detector in the dashboard, or register it with one command, and
benchmark it in every tracker with MOTA, MOTP, HOTA, IDF1, IDP, IDR and ID switches
([how to](#benchmark-your-own-models)).
There are published results for people ([MOT17](#more-person-reid-models-with-yolo26-l)), cars
([KITTI](#vehicle-tracking-on-kitti), [TrafficMOT](#vehicle-tracking-on-trafficmot)) and
ships ([SeaDronesSee](#ship-tracking-on-seadronessee)); [YOLO26 nano](#yolo26-nano-on-every-dataset) was run on all of
them; see also [how the data is scored](#people-vehicles-and-ships). All paths are relative to the repository root.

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

### More person ReID models with YOLO26-L

MOT17-50, the YOLO26-L detector of the main grid, NVIDIA GTX 1050 Ti. `bash scripts/setup.sh --extra-reid` fetches the
four extra models. Full tables:
[`results/MOT17-50__yolo26l_1280.people/RESULTS.md`](results/MOT17-50__yolo26l_1280.people/RESULTS.md).

| Tracker | ReID | HOTA | MOTA | MOTP | IDF1 | IDP | IDR | IDSW | ReID ms/crop | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | none | 43.49 | 36.03 | 84.02 | 50.00 | 81.63 | 36.03 | 121 | - | 6.76 |
| Deep OC-SORT | OSNet-AIN (default) | 43.72 | 36.04 | 84.01 | 50.34 | 82.20 | 36.28 | 116 | 4.5 | 2.60 |
| Deep OC-SORT | OSNet-AIN, three datasets | 43.61 | 36.08 | 84.01 | 50.12 | 81.80 | 36.13 | 113 | 4.5 | 2.61 |
| Deep OC-SORT | OSNet x0.25 | 43.60 | 36.04 | 84.01 | 50.16 | 81.91 | 36.15 | 116 | 1.2 | 4.21 |
| Deep OC-SORT | fast-reid BoT (S50) | **43.83** | 36.06 | 84.03 | 50.55 | 82.52 | 36.43 | 109 | 20.0 | 0.95 |
| Deep OC-SORT | fast-reid SBS (S50), DanceTrack | 43.72 | 36.07 | 84.01 | 50.40 | 82.26 | 36.33 | 115 | 29.9 | 0.66 |
| TrackTrack | OSNet-AIN (default) | 47.82 | 39.98 | 82.99 | 55.36 | 81.23 | 41.99 | 89 | 4.5 | 2.60 |
| TrackTrack | OSNet-AIN, three datasets | 47.81 | 39.93 | 82.96 | 55.26 | 81.08 | 41.91 | 87 | 4.5 | 2.61 |
| TrackTrack | OSNet x0.25 | **47.89** | 40.04 | 82.96 | 55.40 | 81.17 | 42.05 | 88 | 1.2 | 4.21 |
| TrackTrack | fast-reid BoT (S50) | 47.71 | 39.83 | 83.13 | 55.51 | 82.32 | 41.87 | 88 | 20.0 | 0.95 |
| TrackTrack | fast-reid SBS (S50), DanceTrack | 47.59 | 39.94 | 83.05 | 55.51 | 81.82 | 42.00 | 94 | 29.9 | 0.66 |
| FastTracker | none | 45.29 | 37.05 | 82.00 | 52.01 | 75.52 | 39.66 | 170 | - | 6.86 |
| FastTracker | OSNet-AIN (default) | 46.22 | 37.22 | 82.04 | 53.26 | 77.32 | 40.62 | 143 | 4.5 | 2.62 |
| FastTracker | OSNet-AIN, three datasets | 46.22 | 37.22 | 82.03 | 53.26 | 77.32 | 40.62 | 144 | 4.5 | 2.62 |
| FastTracker | OSNet x0.25 | 46.22 | 37.22 | 82.03 | 53.26 | 77.33 | 40.62 | 143 | 1.2 | 4.24 |
| FastTracker | fast-reid BoT (S50) | 46.22 | 37.19 | 82.04 | 53.25 | 77.32 | 40.60 | 143 | 20.0 | 0.95 |
| FastTracker | fast-reid SBS (S50), DanceTrack | 46.15 | 37.13 | 82.04 | 53.15 | 77.16 | 40.54 | 145 | 29.9 | 0.66 |

FPS was measured as above. "Three datasets" are MSMT17, Market-1501 and CUHK03; the models without a dataset name were
trained on MSMT17. None of them was trained on MOT17. In FastTracker four of the models share the best HOTA.

- **The choice of ReID model hardly matters here.** Within one tracker the five models differ by at most 0.30 HOTA, and
  a different one leads in Deep OC-SORT and in TrackTrack. Seven sequences are too few to call that a ranking.
- **Using ReID at all helps more:** compared with no ReID, FastTracker gains about 0.9 HOTA and saves 25 to 27 ID
  switches; Deep OC-SORT gains 0.1 to 0.3 HOTA and saves 5 to 12.
- **The smallest model is the best value.** OSNet x0.25 scores within 0.12 HOTA of the default model in every tracker and
  needs about a quarter of its time per person. The two fast-reid models take 4 to 7 times as long as the default, with
  no consistent gain.

### Vehicle tracking on KITTI

21 training videos (8,008 frames from a driving car), class Car, YOLO26-L (1280 px), NVIDIA GTX 1050 Ti. Full tables:
[`results/KITTI-train__yolo26l_1280/RESULTS.md`](results/KITTI-train__yolo26l_1280/RESULTS.md).
The fast-reid models are the optional ones from `setup.sh --vehicle-reid`. How the data is scored is explained
[below](#people-vehicles-and-ships).

| Tracker | ReID | HOTA | MOTA | MOTP | IDF1 | IDP | IDR | IDSW | ms/crop | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | none | 64.88 | 71.45 | 83.02 | 79.61 | 90.55 | 71.02 | 92 | - | 11.2 |
| Deep OC-SORT | OSNet-AIN, people | 64.99 | 71.42 | 83.03 | 80.05 | 91.09 | 71.40 | 90 | 4.5 | 7.3 |
| Deep OC-SORT | OSNet-AIN, vehicles | **65.12** | 71.42 | 83.03 | 80.55 | 91.68 | 71.83 | 85 | 5.9 | 6.6 |
| Deep OC-SORT | fast-reid SBS, VeRi | 64.99 | 71.43 | 83.02 | 80.07 | 91.10 | 71.42 | 90 | 13.4 | 4.5 |
| Deep OC-SORT | fast-reid BoT, VehicleID | 65.01 | 71.43 | 83.02 | 80.14 | 91.18 | 71.48 | 93 | 12.0 | 4.8 |
| Deep OC-SORT | fast-reid BoT, VERI-Wild | 65.02 | 71.42 | 83.03 | 80.17 | 91.21 | 71.51 | 90 | 12.1 | 4.7 |
| TrackTrack | OSNet-AIN, people | 67.52 | 75.03 | 82.40 | 82.63 | 89.96 | 76.41 | 70 | 4.5 | 7.4 |
| TrackTrack | OSNet-AIN, vehicles | 67.81 | 75.44 | 82.44 | 83.36 | 91.69 | 76.41 | 81 | 5.9 | 6.7 |
| TrackTrack | fast-reid SBS, VeRi | **67.84** | 75.36 | 82.45 | 83.33 | 91.31 | 76.63 | 73 | 13.4 | 4.5 |
| TrackTrack | fast-reid BoT, VehicleID | 67.50 | 75.24 | 82.36 | 82.82 | 90.15 | 76.60 | 69 | 12.0 | 4.8 |
| TrackTrack | fast-reid BoT, VERI-Wild | 67.54 | 74.97 | 82.39 | 82.98 | 90.39 | 76.69 | 77 | 12.1 | 4.7 |
| FastTracker | none | 59.60 | 62.04 | 76.92 | 76.71 | 78.63 | 74.88 | 260 | - | 11.4 |
| FastTracker | OSNet-AIN, people | **59.79** | 62.22 | 76.95 | 77.00 | 78.96 | 75.14 | 239 | 4.5 | 7.4 |
| FastTracker | OSNet-AIN, vehicles | 59.78 | 62.23 | 76.93 | 76.94 | 78.89 | 75.09 | 243 | 5.9 | 6.7 |
| FastTracker | fast-reid SBS, VeRi | 59.77 | 62.17 | 76.93 | 76.94 | 78.89 | 75.09 | 242 | 13.4 | 4.5 |
| FastTracker | fast-reid BoT, VehicleID | 59.78 | 62.26 | 76.94 | 77.00 | 78.96 | 75.13 | 239 | 12.0 | 4.8 |
| FastTracker | fast-reid BoT, VERI-Wild | 59.77 | 62.22 | 76.95 | 76.94 | 78.89 | 75.09 | 241 | 12.1 | 4.7 |

FPS covers detector, ReID and association (not camera motion or reading the images). Detector and ReID were timed on
30 frames of KITTI-0000, with about 5 cars per frame; association is the average over all videos.
KITTI-0017 has no scored cars, so it shows 0.0 HOTA in the full tables; it does not affect the combined scores.

- **ReID helps a little.** With a ReID model, HOTA rises by 0.11 to 0.24 in Deep OC-SORT and by 0.17 to 0.19 in
  FastTracker. At least 8 of the 21 videos get other tracks than without ReID, so unlike TrafficMOT this data does
  react to the model.
- **The vehicle models are close to each other and to the person model.** HOTA differs by at most 0.13 in Deep OC-SORT,
  0.34 in TrackTrack and 0.02 in FastTracker. That is too little, on 21 videos, to call it a ranking.
- **The default vehicle model is the best value.** OSNet-AIN for vehicles is first in Deep OC-SORT and within 0.03 HOTA
  of the best in the other two, and takes about half the time per car of the three fast-reid models.
- **The tracker matters more than the ReID model.** The best TrackTrack run is 2.7 HOTA above the best Deep OC-SORT run
  and 8.1 above the best FastTracker run. FastTracker is the only one that does not correct for the camera's own motion.

### Vehicle tracking on TrafficMOT

27 videos of 30 frames, cars only, NVIDIA GTX 1050 Ti. Full tables:
[YOLO26-L](results/TrafficMOT__yolo26l_1280/RESULTS.md), [YOLOv8 nano](results/TrafficMOT__yolov8n_640/RESULTS.md).
How the data is scored is explained [below](#people-vehicles-and-ships).

| Detector | Tracker | ReID | HOTA | MOTA | MOTP | IDF1 | IDP | IDR | IDSW | FPS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26-L, 1280 px | Deep OC-SORT | none | **69.44** | 55.98 | 91.88 | 74.83 | 87.33 | 65.46 | 2 | 6.8 |
| YOLO26-L, 1280 px | Deep OC-SORT | OSNet-AIN, people | 69.44 | 55.98 | 91.88 | 74.83 | 87.33 | 65.46 | 2 | 3.3 |
| YOLO26-L, 1280 px | Deep OC-SORT | OSNet-AIN, vehicles | 69.44 | 55.98 | 91.88 | 74.83 | 87.33 | 65.46 | 2 | 2.8 |
| YOLO26-L, 1280 px | TrackTrack | OSNet-AIN, people | 66.72 | 53.71 | 91.64 | 73.03 | 87.51 | 62.66 | 0 | 3.3 |
| YOLO26-L, 1280 px | TrackTrack | OSNet-AIN, vehicles | 66.57 | 53.55 | 91.70 | 72.84 | 87.70 | 62.29 | 0 | 2.8 |
| YOLO26-L, 1280 px | FastTracker | none | 67.54 | 54.48 | 88.86 | 74.33 | 85.22 | 65.90 | 0 | 6.9 |
| YOLO26-L, 1280 px | FastTracker | OSNet-AIN, people | 67.54 | 54.48 | 88.86 | 74.33 | 85.22 | 65.90 | 0 | 3.3 |
| YOLO26-L, 1280 px | FastTracker | OSNet-AIN, vehicles | 67.54 | 54.48 | 88.86 | 74.33 | 85.22 | 65.90 | 0 | 2.8 |
| YOLOv8 nano, 640 px (default) | Deep OC-SORT | none | 31.03 | 14.13 | 91.33 | 27.37 | 88.70 | 16.18 | 1 | 69.5 |
| YOLOv8 nano, 640 px (default) | Deep OC-SORT | OSNet-AIN, people | 31.03 | 14.13 | 91.33 | 27.37 | 88.70 | 16.18 | 1 | 10.6 |
| YOLOv8 nano, 640 px (default) | Deep OC-SORT | OSNet-AIN, vehicles | 31.03 | 14.13 | 91.33 | 27.37 | 88.70 | 16.18 | 1 | 8.4 |
| YOLOv8 nano, 640 px (default) | TrackTrack | OSNet-AIN, people | 34.69 | 16.49 | 91.02 | 30.39 | 90.68 | 18.26 | 0 | 10.6 |
| YOLOv8 nano, 640 px (default) | TrackTrack | OSNet-AIN, vehicles | 34.40 | 16.27 | 91.19 | 30.08 | 91.23 | 18.01 | 0 | 8.4 |
| YOLOv8 nano, 640 px (default) | FastTracker | none | **34.79** | 17.12 | 86.20 | 32.04 | 88.99 | 19.54 | 0 | 72.5 |
| YOLOv8 nano, 640 px (default) | FastTracker | OSNet-AIN, people | 34.79 | 17.12 | 86.20 | 32.04 | 88.99 | 19.54 | 0 | 10.7 |
| YOLOv8 nano, 640 px (default) | FastTracker | OSNet-AIN, vehicles | 34.79 | 17.12 | 86.20 | 32.04 | 88.99 | 19.54 | 0 | 8.4 |

FPS covers detector, ReID and association (not camera motion or reading the images). Detector and ReID were timed on the
30 frames of one crowded video; association is the average over all videos.

- **These videos cannot rank ReID models.** With these two detectors, Deep OC-SORT and FastTracker give the same tracks with and without ReID: the
  confidently detected cars seldom overlap enough for a match to be in doubt, so position and motion already settle it.
  TrackTrack changes by at most 0.28 HOTA between the two models. Use [KITTI](#vehicle-tracking-on-kitti) to compare
  vehicle ReID models.
- **The detector decides the score.** Of the cars at least 40 pixels high, YOLO26-L finds 94% with a confidence of 0.6 or
  more (the limit of Deep OC-SORT and TrackTrack), YOLOv8 nano 46%. Below 20 pixels it is 23% and 2%.

### Ship tracking on SeaDronesSee

14 validation videos (5,662 frames, 3840x2160), boats only, YOLOv8 nano trained on SeaDronesSee (960 px), NVIDIA
GTX 1050 Ti. Full tables:
[`results/SeaDronesSee-val__yolov8n_sdsmot_960/RESULTS.md`](results/SeaDronesSee-val__yolov8n_sdsmot_960/RESULTS.md).
The ship model is the optional one from `setup.sh --ship-reid`, run later on the same detections:
[`results/SeaDronesSee-val__yolov8n_sdsmot_960.ships/RESULTS.md`](results/SeaDronesSee-val__yolov8n_sdsmot_960.ships/RESULTS.md).
How the data and the detector were chosen is explained [below](#people-vehicles-and-ships).

| Tracker | ReID | HOTA | MOTA | MOTP | IDF1 | IDP | IDR | IDSW | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | none | 77.03 | 84.78 | 84.57 | 91.44 | 97.48 | 86.10 | 3 | 66.9 |
| Deep OC-SORT | OSNet-AIN, people | 76.91 | 84.75 | 84.57 | 91.22 | 97.26 | 85.89 | 5 | 18.2 |
| Deep OC-SORT | OSNet-AIN, vehicles | 77.00 | 84.75 | 84.57 | 91.37 | 97.44 | 86.02 | 5 | 14.8 |
| Deep OC-SORT | DINOv3, ships | 77.02 | 84.77 | 84.57 | 91.42 | 97.46 | 86.08 | 4 | 4.4 |
| TrackTrack | OSNet-AIN, people | 77.55 | 86.70 | 84.20 | 92.32 | 96.06 | 88.86 | 0 | 18.1 |
| TrackTrack | OSNet-AIN, vehicles | 77.57 | 86.72 | 84.20 | 92.33 | 96.07 | 88.86 | 0 | 14.7 |
| TrackTrack | DINOv3, ships | **77.63** | 86.83 | 84.20 | 92.38 | 96.19 | 88.86 | 0 | 4.4 |
| FastTracker | none | 76.07 | 84.58 | 83.79 | 91.04 | 96.17 | 86.42 | 3 | 69.2 |
| FastTracker | OSNet-AIN, people | 76.00 | 84.39 | 83.79 | 90.95 | 95.97 | 86.42 | 3 | 18.3 |
| FastTracker | OSNet-AIN, vehicles | 76.07 | 84.57 | 83.79 | 91.03 | 96.16 | 86.42 | 3 | 14.9 |
| FastTracker | DINOv3, ships | 76.07 | 84.57 | 83.79 | 91.03 | 96.16 | 86.42 | 3 | 4.4 |

FPS covers detector, ReID and association (not camera motion or reading the 4K images). Detector and ReID were timed on
30 frames of SDS-01, with about 4 boats per frame; association is the average over all videos.

- **ReID makes almost no difference here.** Within each tracker, HOTA changes by 0.12 at most. The videos show few boats
  that seldom overlap, so motion alone keeps the ids apart: no run in this table has more than 5 ID switches. Use harder footage to
  compare ReID models for ships.
- **The vehicle model is no real improvement over the person model** (at most 0.09 HOTA). Neither was trained on boats.
- **The ship model does not change that.** It gives the best TrackTrack run by 0.07 HOTA, far too little to count, and needs
  about four to six times as long per boat as the two small models (25.9 ms against 5.9 and 4.5 ms).
- **Missed boats are the limit.** More than half of all misses come from SDS-06, where the detector finds two small,
  distant boats only some of the time and never with high confidence (20 to 45 HOTA, against 56 to 98 in the other videos).
- These scores are higher than they would be on new footage, because the detector was trained on earlier parts of the same
  recordings.

### YOLO26 nano on every dataset

The `yolo26n_960` detector (YOLO26 nano, 960 px, trained on COCO) with the small OSNet-AIN
models (people; for cars and boats also vehicles), NVIDIA GTX 1050 Ti. Full tables:
[MOT17-50](results/MOT17-50__yolo26n_960/RESULTS.md), [TrafficMOT](results/TrafficMOT__yolo26n_960/RESULTS.md),
[KITTI](results/KITTI-train__yolo26n_960/RESULTS.md), [SeaDronesSee](results/SeaDronesSee-val__yolo26n_960/RESULTS.md).
Run it with `--detector yolo26n_960`.

| Dataset | Tracker | ReID | HOTA | MOTA | MOTP | IDF1 | IDP | IDR | IDSW | FPS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MOT17-50 (people) | Deep OC-SORT | none | 35.96 | 26.22 | 83.73 | 38.73 | 83.94 | 25.17 | 62 | 55.7 |
|  | Deep OC-SORT | OSNet-AIN, people | 36.04 | 26.22 | 83.72 | 38.78 | 84.05 | 25.21 | 62 | 3.6 |
|  | TrackTrack | OSNet-AIN, people | **40.25** | 29.79 | 82.63 | 44.09 | 83.66 | 29.93 | 50 | 3.6 |
|  | FastTracker | none | 38.69 | 28.09 | 81.71 | 41.80 | 80.00 | 28.29 | 61 | 60.3 |
|  | FastTracker | OSNet-AIN, people | 38.83 | 27.97 | 81.70 | 42.04 | 80.33 | 28.47 | 67 | 3.6 |
| TrafficMOT (cars) | Deep OC-SORT | none | 43.84 | 22.99 | 92.62 | 40.63 | 88.32 | 26.38 | 3 | 62.8 |
|  | Deep OC-SORT | OSNet-AIN, people | **43.87** | 23.01 | 92.62 | 40.71 | 88.50 | 26.43 | 1 | 8.9 |
|  | Deep OC-SORT | OSNet-AIN, vehicles | **43.87** | 23.01 | 92.62 | 40.71 | 88.50 | 26.43 | 1 | 7.0 |
|  | TrackTrack | OSNet-AIN, people | 42.36 | 22.47 | 92.41 | 39.07 | 91.23 | 24.86 | 0 | 8.9 |
|  | TrackTrack | OSNet-AIN, vehicles | 42.17 | 22.42 | 92.47 | 38.79 | 91.72 | 24.60 | 1 | 7.0 |
|  | FastTracker | none | 41.28 | 21.51 | 87.80 | 38.94 | 87.30 | 25.06 | 1 | 65.6 |
|  | FastTracker | OSNet-AIN, people | 41.28 | 21.51 | 87.80 | 38.94 | 87.30 | 25.06 | 1 | 8.9 |
|  | FastTracker | OSNet-AIN, vehicles | 41.28 | 21.51 | 87.80 | 38.94 | 87.30 | 25.06 | 1 | 7.1 |
| KITTI (cars) | Deep OC-SORT | none | 46.29 | 43.92 | 85.35 | 59.68 | 95.43 | 43.42 | 39 | 85.7 |
|  | Deep OC-SORT | OSNet-AIN, people | 46.29 | 43.93 | 85.35 | 59.69 | 95.44 | 43.43 | 39 | 11.6 |
|  | Deep OC-SORT | OSNet-AIN, vehicles | 46.29 | 43.95 | 85.35 | 59.71 | 95.46 | 43.44 | 38 | 9.1 |
|  | TrackTrack | OSNet-AIN, people | **49.80** | 46.98 | 84.82 | 62.41 | 94.27 | 46.64 | 31 | 11.6 |
|  | TrackTrack | OSNet-AIN, vehicles | 49.48 | 46.70 | 84.93 | 62.54 | 96.32 | 46.30 | 26 | 9.2 |
|  | FastTracker | none | 44.82 | 40.03 | 79.72 | 58.71 | 83.36 | 45.32 | 82 | 91.3 |
|  | FastTracker | OSNet-AIN, people | 44.84 | 39.91 | 79.78 | 58.87 | 83.54 | 45.45 | 77 | 11.7 |
|  | FastTracker | OSNet-AIN, vehicles | 44.84 | 39.91 | 79.78 | 58.88 | 83.54 | 45.45 | 77 | 9.2 |
| SeaDronesSee (boats) | Deep OC-SORT | none | 39.19 | 37.09 | 80.59 | 46.61 | 85.38 | 32.06 | 11 | 60.2 |
|  | Deep OC-SORT | OSNet-AIN, people | 39.19 | 37.09 | 80.59 | 46.61 | 85.38 | 32.06 | 11 | 13.9 |
|  | Deep OC-SORT | OSNet-AIN, vehicles | 39.19 | 37.09 | 80.59 | 46.61 | 85.38 | 32.06 | 11 | 11.2 |
|  | TrackTrack | OSNet-AIN, people | **53.94** | 49.50 | 80.22 | 66.31 | 96.25 | 50.58 | 0 | 13.9 |
|  | TrackTrack | OSNet-AIN, vehicles | **53.94** | 49.61 | 80.14 | 66.37 | 96.41 | 50.60 | 0 | 11.2 |
|  | FastTracker | none | 49.24 | 44.19 | 79.91 | 57.24 | 90.67 | 41.82 | 2 | 61.6 |
|  | FastTracker | OSNet-AIN, people | 49.24 | 44.19 | 79.91 | 57.24 | 90.67 | 41.82 | 2 | 14.0 |
|  | FastTracker | OSNet-AIN, vehicles | 49.24 | 44.19 | 79.91 | 57.24 | 90.67 | 41.82 | 2 | 11.2 |

FPS covers detector, ReID and association (not camera motion or reading the images). Detector and ReID were timed on
30 frames of one video per dataset (MOT17-04, TrafficMOT-BLR_1651660240, KITTI-0000, SDS-01).

Best HOTA of each detector (`-`: no published result):

| Dataset | YOLOv8 nano, 640 px | YOLO26 nano, 960 px | YOLO26-L, 1280 px | YOLOv8 nano trained on SeaDronesSee, 960 px |
|---|---:|---:|---:|---:|
| MOT17-50 | 36.94 | 40.25 | **48.00** | - |
| TrafficMOT | 34.79 | 43.87 | **69.44** | - |
| KITTI | - | 49.80 | **67.84** | - |
| SeaDronesSee | - | 53.94 | - | **77.63** |

- **YOLO26 nano is a step up from the default detector:** 3.3 HOTA more on MOT17-50 and 9.1 on TrafficMOT. It also gets
  larger images, so this does not compare the two networks alone.
- **YOLO26-L stays 8 to 26 HOTA ahead,** and was also run with more ReID models on MOT17-50 and KITTI. On SeaDronesSee, the detector
  trained on earlier parts of the same recordings scores 23.7 HOTA more than YOLO26 nano. This does not show what training
  on boats adds by itself.
- **ReID changes little with this detector.** In the two trackers that can run without it, HOTA moves by 0.14 at most.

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
simulated scenes with the MOT15, MOT16, MOT17 and MOT20 rules. The KITTI rules were compared once with
TrackEval's KITTI code, which is not vendored, on 25 simulated scenes: every value was equal.

| Metric | Definition | Better |
|---|---|---|
| MOTA | 1 - (FN + FP + IDSW) / GT boxes | higher |
| MOTP | mean IoU of the matched boxes (the MOTChallenge form, not a distance) | higher |
| IDSW | times a ground-truth object is matched to a different track ID than the last time | lower |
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

### People, vehicles and ships

Each dataset in `configs/benchmark.yaml` says which object is tracked. That decides the detector classes, the ReID
models on offer and the scoring rules. Every dataset has its own cache and results folder.

| `--dataset` | Object | Data | Scoring rules |
|---|---|---|---|
| `MOT17-50` (default) | people | see above | MOT17 |
| `KITTI-train` | cars | KITTI Tracking, 21 training sequences, 10 frames per second | KITTI, class Car |
| `TrafficMOT` | cars | TrafficMOT, 27 fully labelled videos of 30 frames, 10 frames per second | our own, see below |
| `SeaDronesSee-val` | boats | SeaDronesSee MOT, 14 of the 17 validation videos | our own, see below |

These datasets are not downloaded by `setup.sh`. Get them from their official pages, then convert them. The images are
linked, not copied, so keep the downloaded folder:

```bash
# KITTI: register on its site, then unpack the left colour images and the labels of the tracking benchmark
python scripts/prepare_dataset.py kitti --source path/to/KITTI                 # holds training/image_02 and label_02
# TrafficMOT: the folder with ReadMe.txt
python scripts/prepare_dataset.py trafficmot --source path/to/TrafficMOT       # holds image/ and ground_truth/
# SeaDronesSee: the compressed multi-object tracking images and the annotations
python scripts/prepare_dataset.py seadronessee --source path/to/SeaDronesSee   # holds annotations/ and Compressed/val

python scripts/run_detection.py --dataset SeaDronesSee-val
python scripts/run_benchmark.py --dataset SeaDronesSee-val \
    --reid osnet_ain_x1_0_vehicle osnet_ain_x1_0_msmt17 none
```

* **KITTI:** as in the official rules, vans and cars that are cut off or almost hidden are neither rewarded nor
  punished. Unmatched tracks are ignored when they are at most 25 pixels high or mostly inside a DontCare area. Labelled
  frames without an image are left out.
* **TrafficMOT:** only the class LMV (light motor vehicles, mainly cars) is scored, with IoU >= 0.5. Other vehicles are
  neither rewarded nor punished; pedestrians are not used. These are training videos of the dataset; its authors report on 51 other videos, so these
  scores **cannot be compared with theirs**. The videos last about 3 seconds and only every second frame was published, so they test crowded
  traffic, not finding a vehicle again after a long gap. The frame rate is worked out from the video length.
* **SeaDronesSee:** only boats are scored, with IoU >= 0.5 as in MOT17. The official challenge puts boats and people in
  the water in one class, so these scores **cannot be compared with its leaderboard**.
* **The default ship detector is `yolov8n_sdsmot_960`**, a YOLOv8 nano trained by the author of this repository on the
  SeaDronesSee training videos (5 epochs, 960 px). Its weights are not distributed; without them, use another detector,
  such as `--detector yolo26l_1280`. The validation videos are later parts of the same recordings, so **this detector
  does better here than it would on new footage**. The ReID models are still compared fairly, because they all get the
  same detections.
* **Three SeaDronesSee videos are left out:** SDS-00 has no boats and SDS-18 has one boat box in 1,205 frames. In SDS-21
  the ground truth gives the same boats a new id every few frames (325 ids, 298 of them followed within two frames by a
  new id on an overlapping box, IoU > 0.5), so even a perfect tracker would lose HOTA and IDF1 (IDF1 70 instead of 100).
  SDS-04 has four such changes and is scored, which limits the best possible IDF1 there to about 91.
* **The limit on box shape is off** for cars and boats: more than half of the boats are wider than the limit for people.
* **Tracker settings are the MOT17 ones** for every dataset. They are not tuned for vehicles or ships.

## Quick start

```bash
git clone <this repo> reid-benchmarking && cd reid-benchmarking
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt       # NVIDIA GPU: read "GPU" below first
bash scripts/setup.sh                 # pinned third-party ReID code, weights, MOT17-50 (sha256-checked)
                                      # add --extra-reid to fetch and register four more person ReID models (710 MB),
                                      # --vehicle-reid for three vehicle ones (1.8 GB), --ship-reid for a ship one (346 MB)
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

The sidebar lists the pages in three groups: **Results**, **Try it out** and **Setup**. Below them, **Benchmark data** holds
the dataset (people, vehicles or ships) and the detector, which apply to every page, and **Embedding caches** opens to show
which ReID models have saved features. Pick `yolo26l_1280` to see the main published grid.
When a detector has several sets of results (`--label`), **Results** in the sidebar switches between them.
Runs made with a model that was replaced since are hidden until the benchmark is run again.

| Page | What it does |
|---|---|
| **Models** | upload a detector or a ReID checkpoint, set its input options, and get it checked and registered |
| **Leaderboard** | all tracker x ReID runs (HOTA / AssA / IDF1 / IDP / IDR / IDSW / MOTA / MOTP), grouped bar chart, with per-sequence heat-table and isolated speed numbers on tabs of their own |
| **Video viewer** | two runs side by side on a sequence: frame scrubber or rendered MP4, ID colours + trails, optional GT boxes, ID switches vs GT flagged in red |
| **Live replay** | a sequence streamed as a simulated camera feed (real-time, 0.25-4x or max speed) and tracked online frame by frame from the benchmark caches; live counters for active tracks, identities and association latency |
| **Test bench** | pick tracker + ReID + sequences, move the hyper-parameter sliders, *Run & evaluate*: re-tracks from the caches and scores them in seconds, with deltas against the benchmark defaults; download the parameters as YAML |
| **Test videos** | the full live chain (detector -> ReID -> GMC -> tracker) on a simulated test video or an uploaded clip, with per-stage latency, and downloadable annotated MP4 + MOT-format tracks |

| Leaderboard | Video viewer |
|---|---|
| ![leaderboard](docs/screenshots/leaderboard.png) | ![viewer](docs/screenshots/viewer.png) |
| **Live replay: people (MOT17)** | **Live replay: vehicles (KITTI)** |
| ![live, people](docs/screenshots/live.png) | ![live, vehicles](docs/screenshots/live_vehicles.png) |
| **Live replay: boats (SeaDronesSee)** | **Test bench** |
| ![live, boats](docs/screenshots/live_boats.png) | ![bench](docs/screenshots/bench.png) |
| **Test videos** | **Models** |
| ![test videos](docs/screenshots/videos.png) | ![models](docs/screenshots/models.png) |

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
  convert.py                  KITTI, TrafficMOT and SeaDronesSee to MOT layout
  detect.py                   stage 1 (detections, two NMS sets)
  gmc.py                      sparse-optical-flow camera-motion compensation
  reid/backends.py            ReID backends: onnx | torchscript | torchreid | fastreid | custom (+ ONNX export & parity check)
  reid/ships.py               builds the optional ship ReID model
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
| `osnet_ain_x1_0_vehicle` (cars and boats only) | onnxruntime | `osnet_ain_x1_0_vehicle_reid.onnx`, OpenVINO Open Model Zoo `vehicle-reid-0001` (sha256 checked) | 208x208 | trained on road vehicles, so boats are new to it. The model is MIT, but its training data is for non-commercial use, and so is its use here |
| `yolo26n_reid` | onnxruntime | `weights/yolo26n-reid.onnx` | 256x128 | stand-in, see below |
| `osnet_x1_0_msmt17` | [KaiyangZhou/deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) @ f8cd150 | `osnet_x1_0_msmt17.pth` (torchreid model zoo) | 256x128 | official link is Google Drive; setup uses a byte-identical GitHub copy (sha256 checked; found identical in two independent repos; 1041-class MSMT17 head) |
| `fastreid_sbs_r50ibn_msmt17` | [JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid) @ c9bc3ce | `msmt_sbs_R50-ibn.pth` (fast-reid v0.1.1 model zoo) | 384x128 | the zoo checkpoint uses the pre-refactor key `heads.bnneck.*`; fast-reid's own `Checkpointer` **silently skips it** (leaving a random BNNeck and cosine similarities of ~0.98 between everyone). We remap to `heads.bottleneck.0.*` and load strictly |

`bash scripts/setup.sh --extra-reid` adds four more, for people ([scores](#more-person-reid-models-with-yolo26-l), licences
in [`references.bib`](references.bib)). Use these keys with `--reid`:

| key | code | weights | input | trained on |
|---|---|---|---|---|
| `osnet_ain_x1_0_multi` | deep-person-reid | `osnet_ain_ms_m_c.pth` | 256x128 | MSMT17, Market-1501 and CUHK03 |
| `osnet_x0_25_msmt17` | deep-person-reid | `osnet_x0_25_msmt17.pth` | 256x128 | MSMT17 |
| `fastreid_bot_s50_msmt17` | fast-reid | `msmt_bot_S50.pth` | 256x128 | MSMT17 |
| `fastreid_sbs_s50_dance` | fast-reid | `dance_sbs_S50.pth` | 384x128 | DanceTrack; built with the MSMT17 config of the same architecture |

`bash scripts/setup.sh --vehicle-reid` adds three for cars and boats, all trained on road vehicles:

| key | code | weights | input | trained on |
|---|---|---|---|---|
| `fastreid_sbs_r50ibn_veri` | fast-reid | `veri_sbs_R50-ibn.pth` | 256x256 | VeRi |
| `fastreid_bot_r50ibn_vehicleid` | fast-reid | `vehicleid_bot_R50-ibn.pth` | 256x256 | VehicleID; the file holds a learned pooling exponent, which replaces the fixed one of the config |
| `fastreid_bot_r50ibn_veriwild` | fast-reid | `veriwild_bot_R50-ibn.pth` | 256x256 | VERI-Wild |

The authors do not specify a licence for these three weight files; they are used here for non-commercial research and
education only.

`bash scripts/setup.sh --ship-reid` adds one for boats, trained on photos of ships, not on SeaDronesSee:

| key | code | weights | input | trained on |
|---|---|---|---|---|
| `vit_base_dinov3_vesselreid` | timm DINOv3 ViT-B/16 | `vessel_reid_vit_base_dinov3.safetensors` | 224x224 | VesselReID |

It is **Built with DINOv3** and comes under the DINOv3 License, which rules out military, weapons, nuclear and espionage
uses; its training data is for non-commercial research only. Its author does not state the preprocessing, so the input size
of their example and the usual ImageNet mean and std are used.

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
  IoU; the Kalman filter's covariance is kept symmetric, because rounding errors crashed it on long
  tracks filmed from a driving car. TrackTrack's cost always includes cosine distance, so it has no
  "no-ReID" row.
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

**Detectors** can be Ultralytics `.pt` files or ONNX exports made with `nms=False`. People, cars and boats are found by
class name; give `--classes` (and `--object car` or `--object boat`) when the file has no such names. ReID checkpoints can be:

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
* **Other data:** any dataset in MOT layout works. Add it under `datasets` in the config with its `split_dir`, `object`
  (person, car or boat) and `benchmark` rules, and choose it with `--dataset`. The `GENERIC` rules use class 1 for the
  object, 2 for boxes that do not count and 3 for areas to ignore.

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
| ReID models | `zhou2022osnetain`, `zhou2019osnet`, `zhou2019torchreid`, `he2023fastreid`, `simeoni2025dinov3`, `sangiorgi2026detection` |
| Detectors | `jocher2023yolov8`, `jocher2026yolo26`; `ge2021yolox` (mentioned for comparison only) |
| Checkpoints | `ckpt_yolov8n`, `ckpt_yolov8n_sdsmot`, `ckpt_osnet_ain_msmt17`, `ckpt_osnet_ain_vehicle`, `ckpt_osnet_msmt17`, `ckpt_fastreid_sbs_msmt17`, `ckpt_yolo26`; with `--extra-reid`: `ckpt_osnet_ain_multi`, `ckpt_osnet_x025_msmt17`, `ckpt_fastreid_bot_s50_msmt17`, `ckpt_fastreid_sbs_s50_dance` (from the release of `lv2024diffmot`); with `--vehicle-reid`: `ckpt_fastreid_sbs_r50ibn_veri`, `ckpt_fastreid_bot_r50ibn_vehicleid`, `ckpt_fastreid_bot_r50ibn_veriwild`; with `--ship-reid`: `ckpt_vit_base_dinov3_vesselreid` |

### Dataset credits

The datasets are not included in this repository, and this project uses them for non-commercial
research and education only.

| Dataset | Used for | Key | Terms |
|---|---|---|---|
| MOT17 | benchmark sequences and ground truth | `milan2016mot16`; `brostrom2023boxmot` (MOT17-50 archive) | CC BY-NC-SA 3.0, non-commercial |
| MOT15, MOT20 | evaluation rules only, no data used yet | `lealtaixe2015mot15`, `dendorfer2020mot20` | CC BY-NC-SA 3.0, non-commercial |
| KITTI Tracking | vehicle sequences and ground truth | `geiger2012kitti` | CC BY-NC-SA 3.0, non-commercial |
| TrafficMOT | vehicle sequences and ground truth | `liu2024trafficmot` | CC BY-NC-ND 4.0, non-commercial; no converted labels or images are shared here |
| SeaDronesSee | ship sequences and ground truth | `varga2022seadronessee` | CC0 1.0 |
| VesselReID | training data of the ship DINOv3 weights | `zhang2023vesselreid` | non-commercial research only, signed agreement |
| VehicleID | training data of a fast-reid vehicle model | `liu2016deep` | academic purposes only, signed agreement |
| VeRi, VERI-Wild | training data of the vehicle OSNet-AIN and fast-reid weights | `liu2018provid`, `lou2019veriwild` | given on request, non-commercial purposes only |
| CompCars | training data of the vehicle OSNet-AIN weights | `yang2015compcars` | non-commercial research only |
| VMMRdb | training data of the vehicle OSNet-AIN weights | `tafazzoli2017vmmrdb` | MIT |
| Market-1501 | training data of the multi-source OSNet-AIN weights | `zheng2015market` | licence not specified on the official page; used here for non-commercial research and education only |
| CUHK03 | training data of the multi-source OSNet-AIN weights | `li2014deepreid` | licence not found, the official page could not be opened; used here for non-commercial research and education only |
| DanceTrack | training data of the fast-reid SBS(S50) weights | `sun2022dancetrack` | annotations CC BY 4.0; non-commercial research only |
| MSMT17 | training data of the OSNet, OSNet-AIN and FastReID weights | `wei2018msmt17` | scientific research only, no commercial use, no redistribution |
| COCO | training data of the YOLOv8 and YOLO26 detectors | `lin2014coco` | annotations CC BY 4.0; images follow the Flickr terms of use |
| ImageNet | training data of the YOLO26n-cls stand-in | `russakovsky2015imagenet` | not confirmed from the official site; used here for non-commercial research and education only |

The screenshots in `docs/` contain frames of MOT17, KITTI Tracking (`live_vehicles.png`) and SeaDronesSee
(`live_boats.png`) with tracking overlays added. Those with MOT17 and KITTI frames are shared under the same
CC BY-NC-SA 3.0 licence as the two datasets, not under the licence of the code. SeaDronesSee is CC0 1.0.

## Licences

The code, documentation and published scores of this project are under the **MIT + No Capture License** (MITNC-1.1), see [`LICENSE`](LICENSE). It is
source-available, not an OSI open-source licence: the grant leaves out the "Excluded Parties" defined there. It does not
cover the parts below, which keep their own licences. Most datasets and ReID weights used here are for non-commercial
research only.

Vendored trackers and TrackEval are MIT (licence files kept next to the code). deep-person-reid (MIT)
and fast-reid (Apache-2.0) are fetched by `scripts/setup.sh`, not vendored.
Weights keep their original licences. Ultralytics YOLOv8 and YOLO26 weights are AGPL-3.0.
