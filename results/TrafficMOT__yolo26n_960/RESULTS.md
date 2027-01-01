# Results - TrafficMOT, detector `yolo26n_960`

27 sequences, 810 frames. Metrics from `reidbench/metrics` (car class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | **43.87** | 79.76 | 40.71 | 88.50 | 26.43 | 1 | 24.16 | 23.01 | 92.62 | 5.9 | 7.02 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | **43.87** | 79.76 | 40.71 | 88.50 | 26.43 | 1 | 24.16 | 23.01 | 92.62 | 4.5 | 8.88 |
| Deep OC-SORT | `none` | 43.84 | 79.72 | 40.63 | 88.32 | 26.38 | 3 | 24.14 | 22.99 | 92.62 | - | 62.75 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 42.17 | 78.35 | 38.79 | 91.72 | 24.60 | 1 | 22.72 | 22.42 | 92.47 | 5.9 | 7.03 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | **42.36** | 78.52 | 39.07 | 91.23 | 24.86 | 0 | 22.88 | 22.47 | 92.41 | 4.5 | 8.87 |
| FastTracker | `osnet_ain_x1_0_vehicle` | **41.28** | 78.29 | 38.94 | 87.30 | 25.06 | 1 | 21.83 | 21.51 | 87.80 | 5.9 | 7.06 |
| FastTracker | `osnet_ain_x1_0_msmt17` | **41.28** | 78.29 | 38.94 | 87.30 | 25.06 | 1 | 21.83 | 21.51 | 87.80 | 4.5 | 8.93 |
| FastTracker | `none` | **41.28** | 78.29 | 38.94 | 87.30 | 25.06 | 1 | 21.83 | 21.51 | 87.80 | - | 65.58 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of TrafficMOT-BLR_1651660240, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.01 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_vehicle` | 47.9 | 5.9 | 5.9 | 15.5 | 126 | 90 | 502 |
| `fastreid_bot_r50ibn_vehicleid` | - | - | - | - | - | - | - |
| `fastreid_bot_r50ibn_veriwild` | - | - | - | - | - | - | - |
| `fastreid_sbs_r50ibn_veri` | - | - | - | - | - | - | - |
| `osnet_ain_x1_0_msmt17` | 36.7 | 4.5 | 4.5 | 15.5 | 97 | 88 | 502 |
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
| `osnet_ain_x1_0_vehicle` | OSNet-AIN x1.0, vehicles (OpenVINO vehicle-reid-0001, ONNX) | 512 | 10453 |
| `fastreid_bot_r50ibn_vehicleid` | fast-reid BoT(R50-ibn), VehicleID | ? | 0 |
| `fastreid_bot_r50ibn_veriwild` | fast-reid BoT(R50-ibn), VERI-Wild | ? | 0 |
| `fastreid_sbs_r50ibn_veri` | fast-reid SBS(R50-ibn), VeRi | ? | 0 |
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 10453 |
| `yolo26n_reid` | yolo26n-reid.onnx (stand-in: YOLO26n-cls ImageNet embedding, see scripts/export_yolo26n_reid_onnx.py) | ? | 0 |
| `osnet_x1_0_msmt17` | deep-person-reid (torchreid) OSNet x1.0, MSMT17 | ? | 0 |
| `fastreid_sbs_r50ibn_msmt17` | fast-reid SBS(R50-ibn), MSMT17 | ? | 0 |
| `fastreid_bot_s50_msmt17` | fast-reid BoT(S50), MSMT17 | ? | 0 |
| `fastreid_sbs_s50_dance` | fast-reid SBS(S50), DanceTrack | ? | 0 |
| `osnet_ain_x1_0_multi` | torchreid OSNet-AIN x1.0, MSMT17 + Market-1501 + CUHK03 | ? | 0 |
| `osnet_x0_25_msmt17` | torchreid OSNet x0.25, MSMT17 | ? | 0 |

## Per-sequence HOTA

| Tracker | ReID | TrafficMOT-BLR_1651660240 | TrafficMOT-BLR_1651660258 | TrafficMOT-BLR_1651660263 | TrafficMOT-BLR_1651661583 | TrafficMOT-BLR_1651661588 | TrafficMOT-BLR_1651661594 | TrafficMOT-BLR_1651661605 | TrafficMOT-BLR_1651661613 | TrafficMOT-BLR_1651661618 | TrafficMOT-BLR_1651661624 | TrafficMOT-BLR_1651661629 | TrafficMOT-Mumbai_1650527391 | TrafficMOT-Nd_O2_1654062120 | TrafficMOT-Nd_O2_1654062143 | TrafficMOT-Nd_O2_1654062396 | TrafficMOT-Nd_O2_1654062402 | TrafficMOT-Nd_O2_1654062407 | TrafficMOT-Nd_O2_1654062415 | TrafficMOT-Nd_O2_1654064405 | TrafficMOT-Nd_O_1654056454 | TrafficMOT-Nd_O_1654056498 | TrafficMOT-Nd_O_1654057349 | TrafficMOT-Nd_O_1654057806 | TrafficMOT-Nd_O_1654057821 | TrafficMOT-NoidaSW_1651002804 | TrafficMOT-Noida_1650520738 | TrafficMOT-Noida_1650520838 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `none` | 31.9 | 52.4 | 13.0 | 43.5 | 50.8 | 18.4 | 48.0 | 10.2 | 61.9 | 50.6 | 17.0 | 13.5 | 16.7 | 55.5 | 58.9 | 62.7 | 2.5 | 69.8 | 38.6 | 10.7 | 40.6 | 50.0 | 56.8 | 55.0 | 87.2 | 15.7 | 30.9 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 31.9 | 52.4 | 13.0 | 43.5 | 50.8 | 18.4 | 48.0 | 10.2 | 61.9 | 50.6 | 17.0 | 13.5 | 16.7 | 55.5 | 58.9 | 62.7 | 2.5 | 69.8 | 38.6 | 10.7 | 40.6 | 50.0 | 56.8 | 55.6 | 87.2 | 15.7 | 30.9 |
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | 31.9 | 52.4 | 13.0 | 43.5 | 50.8 | 18.4 | 48.0 | 10.2 | 61.9 | 50.6 | 17.0 | 13.5 | 16.7 | 55.5 | 58.9 | 62.7 | 2.5 | 69.8 | 38.6 | 10.7 | 40.6 | 50.0 | 56.8 | 55.6 | 87.2 | 15.7 | 30.9 |
| FastTracker | `none` | 26.2 | 45.9 | 6.6 | 36.5 | 45.1 | 15.4 | 44.4 | 6.0 | 65.1 | 40.5 | 28.3 | 32.7 | 13.6 | 46.9 | 55.6 | 58.8 | 0.0 | 68.0 | 34.8 | 3.4 | 43.7 | 39.1 | 55.9 | 54.4 | 94.0 | 26.2 | 26.6 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 26.2 | 45.9 | 6.6 | 36.5 | 45.1 | 15.4 | 44.4 | 6.0 | 65.1 | 40.5 | 28.3 | 32.7 | 13.6 | 46.9 | 55.6 | 58.8 | 0.0 | 68.0 | 34.8 | 3.4 | 43.7 | 39.1 | 55.9 | 54.4 | 94.0 | 26.2 | 26.6 |
| FastTracker | `osnet_ain_x1_0_vehicle` | 26.2 | 45.9 | 6.6 | 36.5 | 45.1 | 15.4 | 44.4 | 6.0 | 65.1 | 40.5 | 28.3 | 32.7 | 13.6 | 46.9 | 55.6 | 58.8 | 0.0 | 68.0 | 34.8 | 3.4 | 43.7 | 39.1 | 55.9 | 54.4 | 94.0 | 26.2 | 26.6 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 25.6 | 47.7 | 16.4 | 39.7 | 49.4 | 19.9 | 42.5 | 5.0 | 61.1 | 47.5 | 31.3 | 29.2 | 34.5 | 47.7 | 56.6 | 61.0 | 0.0 | 65.5 | 39.4 | 3.4 | 41.7 | 41.5 | 55.6 | 53.2 | 92.0 | 27.5 | 30.2 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 26.1 | 47.3 | 16.4 | 39.1 | 49.7 | 19.9 | 42.5 | 5.0 | 61.1 | 46.8 | 25.6 | 29.2 | 34.3 | 48.1 | 57.0 | 62.3 | 0.0 | 65.6 | 39.4 | 3.4 | 41.7 | 41.7 | 55.8 | 53.4 | 92.0 | 22.6 | 30.9 |
