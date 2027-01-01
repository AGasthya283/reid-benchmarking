# Results - MOT17-50, detector `yolo26n_960`

7 sequences, 2652 frames. Metrics from `reidbench/metrics` (pedestrian class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | **36.04** | 54.16 | 38.78 | 84.05 | 25.21 | 62 | 24.08 | 26.22 | 83.72 | 4.5 | 3.57 |
| Deep OC-SORT | `none` | 35.96 | 53.92 | 38.73 | 83.94 | 25.17 | 62 | 24.08 | 26.22 | 83.73 | - | 55.70 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | **40.25** | 58.98 | 44.09 | 83.66 | 29.93 | 50 | 27.58 | 29.79 | 82.63 | 4.5 | 3.57 |
| FastTracker | `osnet_ain_x1_0_msmt17` | **38.83** | 57.52 | 42.04 | 80.33 | 28.47 | 67 | 26.39 | 27.97 | 81.70 | 4.5 | 3.59 |
| FastTracker | `none` | 38.69 | 57.19 | 41.80 | 80.00 | 28.29 | 61 | 26.36 | 28.09 | 81.71 | - | 60.26 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of MOT17-04, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.02 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_msmt17` | 36.7 | 4.5 | 4.5 | 44.6 | 262 | 86 | 502 |
| `yolo26n_reid` | - | - | - | - | - | - | - |
| `osnet_x1_0_msmt17` | - | - | - | - | - | - | - |
| `fastreid_sbs_r50ibn_msmt17` | - | - | - | - | - | - | - |
| `fastreid_bot_s50_msmt17` | - | - | - | - | - | - | - |
| `fastreid_sbs_s50_dance` | - | - | - | - | - | - | - |
| `osnet_ain_x1_0_multi` | - | - | - | - | - | - | - |
| `osnet_x0_25_msmt17` | - | - | - | - | - | - | - |

## ReID models

| key | model | embedding dim | crops embedded |
|---|---|---:|---:|
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 64177 |
| `yolo26n_reid` | yolo26n-reid.onnx (stand-in: YOLO26n-cls ImageNet embedding, see scripts/export_yolo26n_reid_onnx.py) | ? | 0 |
| `osnet_x1_0_msmt17` | deep-person-reid (torchreid) OSNet x1.0, MSMT17 | ? | 0 |
| `fastreid_sbs_r50ibn_msmt17` | fast-reid SBS(R50-ibn), MSMT17 | ? | 0 |
| `fastreid_bot_s50_msmt17` | fast-reid BoT(S50), MSMT17 | ? | 0 |
| `fastreid_sbs_s50_dance` | fast-reid SBS(S50), DanceTrack | ? | 0 |
| `osnet_ain_x1_0_multi` | torchreid OSNet-AIN x1.0, MSMT17 + Market-1501 + CUHK03 | ? | 0 |
| `osnet_x0_25_msmt17` | torchreid OSNet x0.25, MSMT17 | ? | 0 |

## Per-sequence HOTA

| Tracker | ReID | MOT17-02 | MOT17-04 | MOT17-05 | MOT17-09 | MOT17-10 | MOT17-11 | MOT17-13 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `none` | 29.6 | 34.1 | 39.2 | 45.9 | 35.5 | 49.3 | 28.5 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 28.9 | 34.1 | 40.2 | 46.9 | 35.5 | 49.6 | 28.5 |
| FastTracker | `none` | 32.2 | 37.0 | 45.5 | 45.6 | 40.0 | 48.6 | 31.3 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 32.6 | 37.0 | 45.4 | 46.6 | 40.0 | 48.9 | 31.3 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 32.6 | 38.5 | 44.3 | 53.4 | 40.9 | 50.0 | 35.5 |
