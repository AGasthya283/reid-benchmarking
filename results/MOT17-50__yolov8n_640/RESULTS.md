# Results - MOT17-50, detector `yolov8n_640`

7 sequences, 2652 frames. Metrics from `reidbench/metrics` (pedestrian class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | **33.58** | 51.23 | 36.14 | 83.68 | 23.05 | 74 | 22.08 | 24.34 | 83.10 | 4.5 | 3.34 |
| Deep OC-SORT | `none` | 33.23 | 50.23 | 35.46 | 82.18 | 22.61 | 75 | 22.07 | 24.31 | 83.13 | - | 64.37 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | **36.94** | 55.24 | 40.44 | 83.03 | 26.73 | 44 | 24.79 | 27.09 | 82.03 | 4.5 | 3.34 |
| FastTracker | `osnet_ain_x1_0_msmt17` | **36.45** | 55.89 | 39.83 | 81.97 | 26.30 | 57 | 23.88 | 25.53 | 81.12 | 4.5 | 3.35 |
| FastTracker | `none` | 36.14 | 54.99 | 39.50 | 81.43 | 26.08 | 61 | 23.87 | 25.53 | 81.11 | - | 70.03 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of MOT17-04, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per person crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.01 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_msmt17` | 36.6 | 4.5 | 4.5 | 49.7 | 284 | 85 | 391 |
| `yolo26n_reid` | - | - | - | - | - | - | - |
| `osnet_x1_0_msmt17` | - | - | - | - | - | - | - |
| `fastreid_sbs_r50ibn_msmt17` | - | - | - | - | - | - | - |

## ReID models

| key | model | embedding dim | crops embedded |
|---|---|---:|---:|
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 61248 |
| `yolo26n_reid` | yolo26n-reid.onnx (stand-in: YOLO26n-cls ImageNet embedding, see scripts/export_yolo26n_reid_onnx.py) | ? | 0 |
| `osnet_x1_0_msmt17` | deep-person-reid (torchreid) OSNet x1.0, MSMT17 | ? | 0 |
| `fastreid_sbs_r50ibn_msmt17` | fast-reid SBS(R50-ibn), MSMT17 | ? | 0 |

## Per-sequence HOTA

| Tracker | ReID | MOT17-02 | MOT17-04 | MOT17-05 | MOT17-09 | MOT17-10 | MOT17-11 | MOT17-13 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `none` | 26.1 | 31.6 | 43.1 | 35.9 | 30.8 | 47.5 | 26.8 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 25.4 | 31.6 | 43.6 | 37.3 | 32.7 | 48.5 | 26.8 |
| FastTracker | `none` | 30.6 | 32.4 | 44.5 | 48.6 | 35.6 | 50.8 | 25.3 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 30.6 | 32.4 | 45.5 | 48.3 | 37.5 | 51.0 | 25.3 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 28.7 | 34.2 | 45.3 | 47.3 | 37.8 | 49.9 | 31.6 |
