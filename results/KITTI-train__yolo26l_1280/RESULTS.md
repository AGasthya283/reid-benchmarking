# Results - KITTI-train, detector `yolo26l_1280`

21 sequences, 8008 frames. Metrics from `reidbench/metrics` (car class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | **65.12** | 70.83 | 80.55 | 91.68 | 71.83 | 85 | 60.38 | 71.42 | 83.03 | 5.9 | 6.64 |
| Deep OC-SORT | `fastreid_bot_r50ibn_vehicleid` | 65.01 | 70.58 | 80.14 | 91.18 | 71.48 | 93 | 60.39 | 71.43 | 83.02 | 12.0 | 4.76 |
| Deep OC-SORT | `fastreid_bot_r50ibn_veriwild` | 65.02 | 70.59 | 80.17 | 91.21 | 71.51 | 90 | 60.40 | 71.42 | 83.03 | 12.1 | 4.73 |
| Deep OC-SORT | `fastreid_sbs_r50ibn_veri` | 64.99 | 70.54 | 80.07 | 91.10 | 71.42 | 90 | 60.39 | 71.43 | 83.02 | 13.4 | 4.46 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 64.99 | 70.57 | 80.05 | 91.09 | 71.40 | 90 | 60.38 | 71.42 | 83.03 | 4.5 | 7.34 |
| Deep OC-SORT | `none` | 64.88 | 70.30 | 79.61 | 90.55 | 71.02 | 92 | 60.41 | 71.45 | 83.02 | - | 11.25 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 67.81 | 73.35 | 83.36 | 91.69 | 76.41 | 81 | 63.26 | 75.44 | 82.44 | 5.9 | 6.66 |
| TrackTrack | `fastreid_bot_r50ibn_vehicleid` | 67.50 | 72.74 | 82.82 | 90.15 | 76.60 | 69 | 63.24 | 75.24 | 82.36 | 12.0 | 4.76 |
| TrackTrack | `fastreid_bot_r50ibn_veriwild` | 67.54 | 72.95 | 82.98 | 90.39 | 76.69 | 77 | 63.12 | 74.97 | 82.39 | 12.1 | 4.73 |
| TrackTrack | `fastreid_sbs_r50ibn_veri` | **67.84** | 73.42 | 83.33 | 91.31 | 76.63 | 73 | 63.26 | 75.36 | 82.45 | 13.4 | 4.46 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 67.52 | 72.89 | 82.63 | 89.96 | 76.41 | 70 | 63.14 | 75.03 | 82.40 | 4.5 | 7.36 |
| FastTracker | `osnet_ain_x1_0_vehicle` | 59.78 | 67.67 | 76.94 | 78.89 | 75.09 | 243 | 54.04 | 62.23 | 76.93 | 5.9 | 6.69 |
| FastTracker | `fastreid_bot_r50ibn_vehicleid` | 59.78 | 67.66 | 77.00 | 78.96 | 75.13 | 239 | 54.06 | 62.26 | 76.94 | 12.0 | 4.78 |
| FastTracker | `fastreid_bot_r50ibn_veriwild` | 59.77 | 67.66 | 76.94 | 78.89 | 75.09 | 241 | 54.04 | 62.22 | 76.95 | 12.1 | 4.75 |
| FastTracker | `fastreid_sbs_r50ibn_veri` | 59.77 | 67.68 | 76.94 | 78.89 | 75.09 | 242 | 54.01 | 62.17 | 76.93 | 13.4 | 4.48 |
| FastTracker | `osnet_ain_x1_0_msmt17` | **59.79** | 67.69 | 77.00 | 78.96 | 75.14 | 239 | 54.05 | 62.22 | 76.95 | 4.5 | 7.39 |
| FastTracker | `none` | 59.60 | 67.39 | 76.71 | 78.63 | 74.88 | 260 | 53.96 | 62.04 | 76.92 | - | 11.37 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of KITTI-0000, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.09 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_vehicle` | 47.9 | 5.9 | 5.9 | 5.4 | 61 | 90 | 455 |
| `fastreid_bot_r50ibn_vehicleid` | 96.7 | 12.0 | 12.0 | 5.4 | 121 | 95 | 713 |
| `fastreid_bot_r50ibn_veriwild` | 97.2 | 12.1 | 12.1 | 5.4 | 122 | 95 | 713 |
| `fastreid_sbs_r50ibn_veri` | 108.1 | 13.4 | 13.4 | 5.4 | 135 | 96 | 711 |
| `osnet_ain_x1_0_msmt17` | 36.6 | 4.5 | 4.5 | 5.4 | 47 | 87 | 455 |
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
| `osnet_ain_x1_0_vehicle` | OSNet-AIN x1.0, vehicles (OpenVINO vehicle-reid-0001, ONNX) | 512 | 57308 |
| `fastreid_bot_r50ibn_vehicleid` | fast-reid BoT(R50-ibn), VehicleID | 2048 | 57308 |
| `fastreid_bot_r50ibn_veriwild` | fast-reid BoT(R50-ibn), VERI-Wild | 2048 | 57308 |
| `fastreid_sbs_r50ibn_veri` | fast-reid SBS(R50-ibn), VeRi | 2048 | 57308 |
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 57308 |
| `yolo26n_reid` | yolo26n-reid.onnx (stand-in: YOLO26n-cls ImageNet embedding, see scripts/export_yolo26n_reid_onnx.py) | ? | 0 |
| `osnet_x1_0_msmt17` | deep-person-reid (torchreid) OSNet x1.0, MSMT17 | ? | 0 |
| `fastreid_sbs_r50ibn_msmt17` | fast-reid SBS(R50-ibn), MSMT17 | ? | 0 |
| `fastreid_bot_s50_msmt17` | fast-reid BoT(S50), MSMT17 | ? | 0 |
| `fastreid_sbs_s50_dance` | fast-reid SBS(S50), DanceTrack | ? | 0 |
| `osnet_ain_x1_0_multi` | torchreid OSNet-AIN x1.0, MSMT17 + Market-1501 + CUHK03 | ? | 0 |
| `osnet_x0_25_msmt17` | torchreid OSNet x0.25, MSMT17 | ? | 0 |

## Per-sequence HOTA

| Tracker | ReID | KITTI-0000 | KITTI-0001 | KITTI-0002 | KITTI-0003 | KITTI-0004 | KITTI-0005 | KITTI-0006 | KITTI-0007 | KITTI-0008 | KITTI-0009 | KITTI-0010 | KITTI-0011 | KITTI-0012 | KITTI-0013 | KITTI-0014 | KITTI-0015 | KITTI-0016 | KITTI-0017 | KITTI-0018 | KITTI-0019 | KITTI-0020 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `fastreid_bot_r50ibn_vehicleid` | 61.0 | 66.0 | 48.7 | 73.2 | 80.8 | 71.7 | 76.4 | 71.3 | 65.5 | 59.5 | 83.9 | 59.6 | 75.5 | 46.9 | 59.7 | 66.3 | 20.9 | 0.0 | 76.6 | 55.6 | 65.2 |
| Deep OC-SORT | `fastreid_bot_r50ibn_veriwild` | 61.0 | 66.0 | 48.7 | 73.2 | 80.8 | 71.7 | 76.4 | 71.3 | 65.5 | 59.5 | 83.9 | 59.6 | 75.5 | 46.9 | 59.7 | 66.3 | 20.4 | 0.0 | 76.6 | 55.6 | 65.2 |
| Deep OC-SORT | `fastreid_sbs_r50ibn_veri` | 61.0 | 65.7 | 48.8 | 73.2 | 80.8 | 71.6 | 76.4 | 71.3 | 65.5 | 59.5 | 83.9 | 59.6 | 75.5 | 46.9 | 59.7 | 66.3 | 21.2 | 0.0 | 76.6 | 55.6 | 65.2 |
| Deep OC-SORT | `none` | 61.0 | 66.0 | 48.7 | 73.2 | 80.7 | 71.7 | 76.4 | 71.2 | 65.5 | 59.5 | 83.9 | 59.6 | 75.5 | 46.9 | 59.7 | 66.3 | 17.1 | 0.0 | 76.6 | 53.6 | 65.2 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 61.0 | 66.0 | 48.7 | 73.2 | 80.8 | 71.6 | 76.4 | 71.3 | 65.5 | 59.5 | 83.9 | 59.7 | 75.5 | 46.9 | 59.7 | 66.3 | 19.2 | 0.0 | 76.6 | 55.6 | 65.2 |
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | 61.4 | 66.0 | 48.7 | 73.2 | 80.0 | 71.6 | 76.4 | 71.3 | 65.5 | 59.5 | 83.9 | 60.0 | 75.5 | 46.9 | 59.7 | 66.3 | 26.7 | 0.0 | 76.6 | 55.6 | 65.2 |
| FastTracker | `fastreid_bot_r50ibn_vehicleid` | 49.2 | 53.1 | 49.5 | 72.9 | 62.0 | 64.4 | 71.8 | 60.8 | 63.5 | 51.9 | 75.2 | 60.2 | 84.9 | 36.7 | 44.6 | 65.5 | 39.2 | 0.0 | 72.3 | 55.1 | 60.5 |
| FastTracker | `fastreid_bot_r50ibn_veriwild` | 50.3 | 52.9 | 49.5 | 72.9 | 62.0 | 64.4 | 71.8 | 60.7 | 63.5 | 51.9 | 75.2 | 60.2 | 84.9 | 36.7 | 44.6 | 65.5 | 39.2 | 0.0 | 72.3 | 55.1 | 60.6 |
| FastTracker | `fastreid_sbs_r50ibn_veri` | 50.3 | 53.0 | 49.3 | 72.9 | 62.0 | 64.4 | 71.8 | 60.9 | 63.5 | 51.8 | 75.2 | 60.2 | 84.9 | 36.7 | 44.6 | 65.5 | 39.2 | 0.0 | 72.3 | 55.1 | 60.5 |
| FastTracker | `none` | 50.3 | 52.9 | 49.5 | 72.9 | 62.0 | 64.0 | 71.8 | 60.9 | 63.5 | 51.2 | 75.2 | 59.8 | 84.9 | 36.7 | 44.6 | 65.5 | 39.2 | 0.0 | 72.3 | 55.1 | 60.3 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 51.5 | 53.0 | 49.3 | 72.9 | 62.0 | 64.4 | 71.8 | 60.9 | 63.5 | 51.9 | 75.2 | 60.2 | 84.9 | 36.7 | 44.6 | 65.5 | 39.2 | 0.0 | 72.3 | 55.1 | 60.6 |
| FastTracker | `osnet_ain_x1_0_vehicle` | 50.3 | 52.9 | 49.3 | 72.9 | 62.0 | 64.4 | 71.8 | 61.0 | 63.5 | 51.9 | 75.2 | 60.2 | 84.9 | 36.7 | 44.6 | 65.5 | 39.2 | 0.0 | 72.3 | 55.1 | 60.5 |
| TrackTrack | `fastreid_bot_r50ibn_vehicleid` | 62.9 | 67.6 | 48.3 | 78.1 | 82.7 | 72.9 | 78.3 | 72.1 | 79.8 | 62.4 | 83.6 | 63.8 | 79.1 | 47.9 | 63.3 | 71.0 | 26.5 | 0.0 | 77.8 | 57.4 | 66.5 |
| TrackTrack | `fastreid_bot_r50ibn_veriwild` | 61.4 | 67.4 | 48.4 | 78.3 | 82.7 | 72.6 | 77.8 | 72.3 | 79.6 | 62.2 | 83.0 | 64.4 | 79.1 | 47.9 | 63.1 | 71.3 | 25.2 | 0.0 | 77.7 | 61.0 | 66.3 |
| TrackTrack | `fastreid_sbs_r50ibn_veri` | 62.3 | 68.0 | 46.8 | 74.5 | 82.6 | 73.6 | 77.6 | 73.9 | 79.7 | 63.1 | 84.1 | 64.6 | 79.1 | 47.9 | 63.4 | 69.0 | 26.3 | 0.0 | 78.1 | 59.3 | 66.6 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 61.7 | 67.5 | 48.0 | 78.1 | 82.7 | 73.4 | 78.2 | 73.1 | 79.7 | 62.1 | 84.3 | 63.7 | 79.1 | 47.1 | 63.1 | 71.2 | 25.2 | 0.0 | 78.0 | 57.2 | 66.4 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 62.0 | 67.6 | 46.9 | 74.8 | 82.0 | 72.6 | 77.8 | 74.2 | 79.3 | 63.2 | 82.1 | 64.8 | 79.1 | 48.8 | 63.4 | 69.1 | 27.7 | 0.0 | 77.9 | 59.9 | 66.9 |
