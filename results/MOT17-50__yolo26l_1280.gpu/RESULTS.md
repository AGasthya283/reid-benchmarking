# Results - MOT17-50, detector `yolo26l_1280`

7 sequences, 2652 frames. Metrics from `reidbench/metrics` (pedestrian class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | **43.72** | 56.38 | 50.34 | 82.20 | 36.28 | 116 | 34.09 | 36.04 | 84.01 | 4.5 | 2.60 |
| Deep OC-SORT | `none` | 43.49 | 55.76 | 50.00 | 81.63 | 36.03 | 121 | 34.10 | 36.03 | 84.02 | - | 6.76 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | **47.82** | 60.28 | 55.36 | 81.23 | 41.99 | 89 | 38.18 | 39.98 | 82.99 | 4.5 | 2.60 |
| FastTracker | `osnet_ain_x1_0_msmt17` | **46.22** | 58.82 | 53.26 | 77.32 | 40.62 | 143 | 36.66 | 37.22 | 82.04 | 4.5 | 2.62 |
| FastTracker | `none` | 45.29 | 56.67 | 52.01 | 75.52 | 39.66 | 170 | 36.55 | 37.05 | 82.00 | - | 6.85 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of MOT17-04, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per person crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.14 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_msmt17` | 36.5 | 4.5 | 4.5 | 40.3 | 236 | 84 | 479 |
| `yolo26n_reid` | - | - | - | - | - | - | - |
| `osnet_x1_0_msmt17` | - | - | - | - | - | - | - |
| `fastreid_sbs_r50ibn_msmt17` | - | - | - | - | - | - | - |

## ReID models

| key | model | embedding dim | crops embedded |
|---|---|---:|---:|
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 59938 |
| `yolo26n_reid` | yolo26n-reid.onnx (stand-in: YOLO26n-cls ImageNet embedding, see scripts/export_yolo26n_reid_onnx.py) | ? | 0 |
| `osnet_x1_0_msmt17` | deep-person-reid (torchreid) OSNet x1.0, MSMT17 | ? | 0 |
| `fastreid_sbs_r50ibn_msmt17` | fast-reid SBS(R50-ibn), MSMT17 | ? | 0 |

## Per-sequence HOTA

| Tracker | ReID | MOT17-02 | MOT17-04 | MOT17-05 | MOT17-09 | MOT17-10 | MOT17-11 | MOT17-13 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `none` | 34.0 | 43.3 | 41.0 | 51.0 | 45.5 | 50.1 | 48.4 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 35.1 | 43.3 | 41.6 | 51.9 | 45.4 | 50.1 | 48.4 |
| FastTracker | `none` | 34.1 | 45.8 | 42.5 | 55.4 | 48.2 | 53.5 | 41.0 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 37.4 | 45.8 | 43.4 | 57.5 | 48.3 | 54.8 | 43.2 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 39.1 | 48.0 | 46.0 | 55.6 | 49.6 | 50.6 | 54.1 |
