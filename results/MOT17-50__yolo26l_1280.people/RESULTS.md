# Results - MOT17-50, detector `yolo26l_1280`

7 sequences, 2652 frames. Metrics from `reidbench/metrics` (pedestrian class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 43.72 | 56.38 | 50.34 | 82.20 | 36.28 | 116 | 34.09 | 36.04 | 84.01 | 4.5 | 2.60 |
| Deep OC-SORT | `fastreid_bot_s50_msmt17` | **43.83** | 56.62 | 50.55 | 82.52 | 36.43 | 109 | 34.10 | 36.06 | 84.03 | 20.0 | 0.95 |
| Deep OC-SORT | `fastreid_sbs_s50_dance` | 43.72 | 56.33 | 50.40 | 82.26 | 36.33 | 115 | 34.11 | 36.07 | 84.01 | 29.9 | 0.66 |
| Deep OC-SORT | `osnet_ain_x1_0_multi` | 43.61 | 56.06 | 50.12 | 81.80 | 36.13 | 113 | 34.11 | 36.08 | 84.01 | 4.5 | 2.61 |
| Deep OC-SORT | `osnet_x0_25_msmt17` | 43.60 | 56.08 | 50.16 | 81.91 | 36.15 | 116 | 34.09 | 36.04 | 84.01 | 1.2 | 4.21 |
| Deep OC-SORT | `none` | 43.49 | 55.76 | 50.00 | 81.63 | 36.03 | 121 | 34.10 | 36.03 | 84.02 | - | 6.76 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 47.82 | 60.28 | 55.36 | 81.23 | 41.99 | 89 | 38.18 | 39.98 | 82.99 | 4.5 | 2.60 |
| TrackTrack | `fastreid_bot_s50_msmt17` | 47.71 | 60.50 | 55.51 | 82.32 | 41.87 | 88 | 37.86 | 39.83 | 83.13 | 20.0 | 0.95 |
| TrackTrack | `fastreid_sbs_s50_dance` | 47.59 | 59.83 | 55.51 | 81.82 | 42.00 | 94 | 38.09 | 39.94 | 83.05 | 29.9 | 0.66 |
| TrackTrack | `osnet_ain_x1_0_multi` | 47.81 | 60.27 | 55.26 | 81.08 | 41.91 | 87 | 38.17 | 39.93 | 82.96 | 4.5 | 2.61 |
| TrackTrack | `osnet_x0_25_msmt17` | **47.89** | 60.24 | 55.40 | 81.17 | 42.05 | 88 | 38.31 | 40.04 | 82.96 | 1.2 | 4.21 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 46.22 | 58.82 | 53.26 | 77.32 | 40.62 | 143 | 36.66 | 37.22 | 82.04 | 4.5 | 2.62 |
| FastTracker | `fastreid_bot_s50_msmt17` | 46.22 | 58.82 | 53.25 | 77.32 | 40.60 | 143 | 36.66 | 37.19 | 82.04 | 20.0 | 0.95 |
| FastTracker | `fastreid_sbs_s50_dance` | 46.15 | 58.69 | 53.15 | 77.16 | 40.54 | 145 | 36.63 | 37.13 | 82.04 | 29.9 | 0.66 |
| FastTracker | `osnet_ain_x1_0_multi` | 46.22 | 58.82 | 53.26 | 77.32 | 40.62 | 144 | 36.66 | 37.22 | 82.03 | 4.5 | 2.62 |
| FastTracker | `osnet_x0_25_msmt17` | **46.22** | 58.82 | 53.26 | 77.33 | 40.62 | 143 | 36.66 | 37.22 | 82.03 | 1.2 | 4.24 |
| FastTracker | `none` | 45.29 | 56.67 | 52.01 | 75.52 | 39.66 | 170 | 36.55 | 37.05 | 82.00 | - | 6.86 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of MOT17-04, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.14 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_msmt17` | 36.7 | 4.5 | 4.5 | 40.3 | 236 | 85 | 479 |
| `yolo26n_reid` | - | - | - | - | - | - | - |
| `osnet_x1_0_msmt17` | - | - | - | - | - | - | - |
| `fastreid_sbs_r50ibn_msmt17` | - | - | - | - | - | - | - |
| `fastreid_bot_s50_msmt17` | 160.5 | 20.0 | 20.0 | 40.3 | 909 | 96 | 735 |
| `fastreid_sbs_s50_dance` | 239.1 | 29.9 | 29.9 | 40.3 | 1358 | 96 | 735 |
| `osnet_ain_x1_0_multi` | 36.8 | 4.5 | 4.5 | 40.3 | 235 | 85 | 479 |
| `osnet_x0_25_msmt17` | 9.9 | 1.2 | 1.2 | 40.3 | 89 | 58 | 289 |

## ReID models

| key | model | embedding dim | crops embedded |
|---|---|---:|---:|
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 59938 |
| `yolo26n_reid` | yolo26n-reid.onnx (stand-in: YOLO26n-cls ImageNet embedding, see scripts/export_yolo26n_reid_onnx.py) | ? | 0 |
| `osnet_x1_0_msmt17` | deep-person-reid (torchreid) OSNet x1.0, MSMT17 | ? | 0 |
| `fastreid_sbs_r50ibn_msmt17` | fast-reid SBS(R50-ibn), MSMT17 | ? | 0 |
| `fastreid_bot_s50_msmt17` | fast-reid BoT(S50), MSMT17 | 2048 | 59938 |
| `fastreid_sbs_s50_dance` | fast-reid SBS(S50), DanceTrack | 2048 | 59938 |
| `osnet_ain_x1_0_multi` | torchreid OSNet-AIN x1.0, MSMT17 + Market-1501 + CUHK03 | 512 | 59938 |
| `osnet_x0_25_msmt17` | torchreid OSNet x0.25, MSMT17 | 512 | 59938 |

## Per-sequence HOTA

| Tracker | ReID | MOT17-02 | MOT17-04 | MOT17-05 | MOT17-09 | MOT17-10 | MOT17-11 | MOT17-13 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `fastreid_bot_s50_msmt17` | 34.0 | 43.3 | 43.0 | 54.4 | 45.4 | 50.1 | 48.4 |
| Deep OC-SORT | `fastreid_sbs_s50_dance` | 35.1 | 43.3 | 42.8 | 52.2 | 44.5 | 50.1 | 48.4 |
| Deep OC-SORT | `none` | 34.0 | 43.3 | 41.0 | 51.0 | 45.5 | 50.1 | 48.4 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 35.1 | 43.3 | 41.6 | 51.9 | 45.4 | 50.1 | 48.4 |
| Deep OC-SORT | `osnet_ain_x1_0_multi` | 35.1 | 43.3 | 41.7 | 51.9 | 44.5 | 50.1 | 48.4 |
| Deep OC-SORT | `osnet_x0_25_msmt17` | 35.1 | 43.3 | 41.6 | 52.0 | 44.3 | 50.1 | 48.4 |
| FastTracker | `fastreid_bot_s50_msmt17` | 37.4 | 45.8 | 43.4 | 57.5 | 48.3 | 54.8 | 43.2 |
| FastTracker | `fastreid_sbs_s50_dance` | 37.4 | 45.8 | 43.4 | 56.1 | 48.3 | 54.8 | 43.6 |
| FastTracker | `none` | 34.1 | 45.8 | 42.5 | 55.4 | 48.2 | 53.5 | 41.0 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 37.4 | 45.8 | 43.4 | 57.5 | 48.3 | 54.8 | 43.2 |
| FastTracker | `osnet_ain_x1_0_multi` | 37.4 | 45.8 | 43.4 | 57.5 | 48.3 | 54.8 | 43.2 |
| FastTracker | `osnet_x0_25_msmt17` | 37.4 | 45.8 | 43.4 | 57.5 | 48.3 | 54.8 | 43.2 |
| TrackTrack | `fastreid_bot_s50_msmt17` | 40.8 | 47.2 | 46.6 | 55.7 | 49.4 | 50.6 | 53.3 |
| TrackTrack | `fastreid_sbs_s50_dance` | 39.6 | 47.4 | 46.2 | 54.7 | 49.5 | 50.7 | 53.6 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 39.1 | 48.0 | 46.0 | 55.6 | 49.6 | 50.6 | 54.1 |
| TrackTrack | `osnet_ain_x1_0_multi` | 39.1 | 48.0 | 46.0 | 56.2 | 49.2 | 50.5 | 54.2 |
| TrackTrack | `osnet_x0_25_msmt17` | 39.1 | 48.1 | 46.3 | 56.2 | 49.1 | 50.7 | 54.1 |
