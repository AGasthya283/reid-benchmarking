# Results - KITTI-train, detector `yolo26n_960`

21 sequences, 8008 frames. Metrics from `reidbench/metrics` (car class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | 46.29 | 56.39 | 59.71 | 95.46 | 43.44 | 38 | 38.18 | 43.95 | 85.35 | 6.0 | 9.14 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | **46.29** | 56.41 | 59.69 | 95.44 | 43.43 | 39 | 38.17 | 43.93 | 85.35 | 4.6 | 11.60 |
| Deep OC-SORT | `none` | 46.29 | 56.40 | 59.68 | 95.43 | 43.42 | 39 | 38.16 | 43.92 | 85.35 | - | 85.72 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 49.48 | 61.08 | 62.54 | 96.32 | 46.30 | 26 | 40.25 | 46.70 | 84.93 | 6.0 | 9.15 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | **49.80** | 61.09 | 62.41 | 94.27 | 46.64 | 31 | 40.76 | 46.98 | 84.82 | 4.6 | 11.61 |
| FastTracker | `osnet_ain_x1_0_vehicle` | **44.84** | 57.26 | 58.88 | 83.54 | 45.45 | 77 | 35.66 | 39.91 | 79.78 | 6.0 | 9.20 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 44.84 | 57.26 | 58.87 | 83.54 | 45.45 | 77 | 35.67 | 39.91 | 79.78 | 4.6 | 11.69 |
| FastTracker | `none` | 44.82 | 57.18 | 58.71 | 83.36 | 45.32 | 82 | 35.70 | 40.03 | 79.72 | - | 91.30 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of KITTI-0000, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.01 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_vehicle` | 48.1 | 6.0 | 6.0 | 10.3 | 98 | 90 | 502 |
| `fastreid_bot_r50ibn_vehicleid` | - | - | - | - | - | - | - |
| `fastreid_bot_r50ibn_veriwild` | - | - | - | - | - | - | - |
| `fastreid_sbs_r50ibn_veri` | - | - | - | - | - | - | - |
| `osnet_ain_x1_0_msmt17` | 36.7 | 4.6 | 4.6 | 10.3 | 75 | 90 | 502 |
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
| `osnet_ain_x1_0_vehicle` | OSNet-AIN x1.0, vehicles (OpenVINO vehicle-reid-0001, ONNX) | 512 | 67346 |
| `fastreid_bot_r50ibn_vehicleid` | fast-reid BoT(R50-ibn), VehicleID | ? | 0 |
| `fastreid_bot_r50ibn_veriwild` | fast-reid BoT(R50-ibn), VERI-Wild | ? | 0 |
| `fastreid_sbs_r50ibn_veri` | fast-reid SBS(R50-ibn), VeRi | ? | 0 |
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 67346 |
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
| Deep OC-SORT | `none` | 50.5 | 44.8 | 26.6 | 51.2 | 35.3 | 50.5 | 51.3 | 52.7 | 50.7 | 38.4 | 71.9 | 44.9 | 19.6 | 2.1 | 35.2 | 47.5 | 18.3 | 0.0 | 59.8 | 37.1 | 48.0 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 50.5 | 44.8 | 26.6 | 51.2 | 35.3 | 50.5 | 51.3 | 52.7 | 50.7 | 38.5 | 71.9 | 44.9 | 19.6 | 2.1 | 35.2 | 47.5 | 18.3 | 0.0 | 59.8 | 37.1 | 48.0 |
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | 50.5 | 44.8 | 26.6 | 51.2 | 35.3 | 50.5 | 51.3 | 52.7 | 50.7 | 38.5 | 71.9 | 45.0 | 19.6 | 2.1 | 35.2 | 47.5 | 18.3 | 0.0 | 59.8 | 37.2 | 47.9 |
| FastTracker | `none` | 44.0 | 37.5 | 25.2 | 60.3 | 49.2 | 48.5 | 60.7 | 44.7 | 50.3 | 33.3 | 67.9 | 41.9 | 46.5 | 0.0 | 26.2 | 48.0 | 3.7 | 0.0 | 59.9 | 36.1 | 48.8 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 44.0 | 37.5 | 26.7 | 60.3 | 49.2 | 48.6 | 60.7 | 44.7 | 50.3 | 33.2 | 67.9 | 41.8 | 46.5 | 0.0 | 26.2 | 48.0 | 3.7 | 0.0 | 59.9 | 36.1 | 48.7 |
| FastTracker | `osnet_ain_x1_0_vehicle` | 44.0 | 37.5 | 26.7 | 60.3 | 49.2 | 48.7 | 60.7 | 44.7 | 50.3 | 33.2 | 67.9 | 41.8 | 46.5 | 0.0 | 26.2 | 48.0 | 3.7 | 0.0 | 59.9 | 36.1 | 48.7 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 53.4 | 44.0 | 29.2 | 63.9 | 62.6 | 52.5 | 66.0 | 52.7 | 66.8 | 37.6 | 70.4 | 44.2 | 52.9 | 0.0 | 38.6 | 62.4 | 5.5 | 0.0 | 63.5 | 39.0 | 50.3 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 53.6 | 44.1 | 27.5 | 64.2 | 62.6 | 51.8 | 63.9 | 53.2 | 55.1 | 37.6 | 69.7 | 44.3 | 53.1 | 0.0 | 38.7 | 62.3 | 21.5 | 0.0 | 63.5 | 38.9 | 51.3 |
