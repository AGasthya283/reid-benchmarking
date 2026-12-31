# Results - TrafficMOT, detector `yolov8n_640`

27 sequences, 810 frames. Metrics from `reidbench/metrics` (car class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | **31.03** | 65.14 | 27.37 | 88.70 | 16.18 | 1 | 14.81 | 14.13 | 91.33 | 6.0 | 8.38 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | **31.03** | 65.14 | 27.37 | 88.70 | 16.18 | 1 | 14.81 | 14.13 | 91.33 | 4.5 | 10.60 |
| Deep OC-SORT | `none` | **31.03** | 65.14 | 27.37 | 88.70 | 16.18 | 1 | 14.81 | 14.13 | 91.33 | - | 69.48 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 34.40 | 72.01 | 30.08 | 91.23 | 18.01 | 0 | 16.45 | 16.27 | 91.19 | 6.0 | 8.39 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | **34.69** | 72.18 | 30.39 | 90.68 | 18.26 | 0 | 16.69 | 16.49 | 91.02 | 4.5 | 10.60 |
| FastTracker | `osnet_ain_x1_0_vehicle` | **34.79** | 71.99 | 32.04 | 88.99 | 19.54 | 0 | 16.88 | 17.12 | 86.20 | 6.0 | 8.43 |
| FastTracker | `osnet_ain_x1_0_msmt17` | **34.79** | 71.99 | 32.04 | 88.99 | 19.54 | 0 | 16.88 | 17.12 | 86.20 | 4.5 | 10.66 |
| FastTracker | `none` | **34.79** | 71.99 | 32.04 | 88.99 | 19.54 | 0 | 16.88 | 17.12 | 86.20 | - | 72.46 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of TrafficMOT-BLR_1651660240, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.01 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_vehicle` | 47.9 | 6.0 | 6.0 | 11.4 | 105 | 91 | 391 |
| `osnet_ain_x1_0_msmt17` | 36.6 | 4.5 | 4.5 | 11.4 | 80 | 88 | 391 |
| `yolo26n_reid` | - | - | - | - | - | - | - |
| `osnet_x1_0_msmt17` | - | - | - | - | - | - | - |
| `fastreid_sbs_r50ibn_msmt17` | - | - | - | - | - | - | - |

## ReID models

| key | model | embedding dim | crops embedded |
|---|---|---:|---:|
| `osnet_ain_x1_0_vehicle` | OSNet-AIN x1.0, vehicles (OpenVINO vehicle-reid-0001, ONNX) | 512 | 11103 |
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 11103 |
| `yolo26n_reid` | yolo26n-reid.onnx (stand-in: YOLO26n-cls ImageNet embedding, see scripts/export_yolo26n_reid_onnx.py) | ? | 0 |
| `osnet_x1_0_msmt17` | deep-person-reid (torchreid) OSNet x1.0, MSMT17 | ? | 0 |
| `fastreid_sbs_r50ibn_msmt17` | fast-reid SBS(R50-ibn), MSMT17 | ? | 0 |

## Per-sequence HOTA

| Tracker | ReID | TrafficMOT-BLR_1651660240 | TrafficMOT-BLR_1651660258 | TrafficMOT-BLR_1651660263 | TrafficMOT-BLR_1651661583 | TrafficMOT-BLR_1651661588 | TrafficMOT-BLR_1651661594 | TrafficMOT-BLR_1651661605 | TrafficMOT-BLR_1651661613 | TrafficMOT-BLR_1651661618 | TrafficMOT-BLR_1651661624 | TrafficMOT-BLR_1651661629 | TrafficMOT-Mumbai_1650527391 | TrafficMOT-Nd_O2_1654062120 | TrafficMOT-Nd_O2_1654062143 | TrafficMOT-Nd_O2_1654062396 | TrafficMOT-Nd_O2_1654062402 | TrafficMOT-Nd_O2_1654062407 | TrafficMOT-Nd_O2_1654062415 | TrafficMOT-Nd_O2_1654064405 | TrafficMOT-Nd_O_1654056454 | TrafficMOT-Nd_O_1654056498 | TrafficMOT-Nd_O_1654057349 | TrafficMOT-Nd_O_1654057806 | TrafficMOT-Nd_O_1654057821 | TrafficMOT-NoidaSW_1651002804 | TrafficMOT-Noida_1650520738 | TrafficMOT-Noida_1650520838 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `none` | 11.7 | 30.3 | 2.4 | 28.7 | 32.5 | 19.6 | 15.9 | 6.5 | 37.2 | 33.9 | 20.4 | 23.8 | 20.5 | 50.0 | 46.2 | 44.4 | 0.0 | 49.2 | 23.9 | 3.1 | 19.0 | 34.0 | 44.1 | 40.7 | 65.3 | 0.0 | 36.5 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 11.7 | 30.3 | 2.4 | 28.7 | 32.5 | 19.6 | 15.9 | 6.5 | 37.2 | 33.9 | 20.4 | 23.8 | 20.5 | 50.0 | 46.2 | 44.4 | 0.0 | 49.2 | 23.9 | 3.1 | 19.0 | 34.0 | 44.1 | 40.7 | 65.3 | 0.0 | 36.5 |
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | 11.7 | 30.3 | 2.4 | 28.7 | 32.5 | 19.6 | 15.9 | 6.5 | 37.2 | 33.9 | 20.4 | 23.8 | 20.5 | 50.0 | 46.2 | 44.4 | 0.0 | 49.2 | 23.9 | 3.1 | 19.0 | 34.0 | 44.1 | 40.7 | 65.3 | 0.0 | 36.5 |
| FastTracker | `none` | 23.9 | 39.2 | 4.6 | 31.2 | 42.7 | 15.7 | 15.5 | 6.8 | 58.1 | 34.4 | 25.8 | 44.3 | 16.9 | 42.4 | 46.1 | 35.0 | 0.0 | 51.7 | 15.5 | 1.4 | 12.0 | 40.1 | 39.9 | 55.5 | 76.6 | 0.0 | 29.8 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 23.9 | 39.2 | 4.6 | 31.2 | 42.7 | 15.7 | 15.5 | 6.8 | 58.1 | 34.4 | 25.8 | 44.3 | 16.9 | 42.4 | 46.1 | 35.0 | 0.0 | 51.7 | 15.5 | 1.4 | 12.0 | 40.1 | 39.9 | 55.5 | 76.6 | 0.0 | 29.8 |
| FastTracker | `osnet_ain_x1_0_vehicle` | 23.9 | 39.2 | 4.6 | 31.2 | 42.7 | 15.7 | 15.5 | 6.8 | 58.1 | 34.4 | 25.8 | 44.3 | 16.9 | 42.4 | 46.1 | 35.0 | 0.0 | 51.7 | 15.5 | 1.4 | 12.0 | 40.1 | 39.9 | 55.5 | 76.6 | 0.0 | 29.8 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 23.2 | 39.7 | 2.4 | 33.3 | 43.8 | 19.5 | 20.1 | 0.0 | 57.5 | 37.3 | 23.6 | 43.3 | 17.0 | 42.2 | 48.3 | 40.8 | 0.0 | 47.8 | 15.4 | 1.0 | 11.1 | 39.9 | 41.6 | 53.7 | 69.2 | 0.0 | 32.8 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 22.9 | 38.1 | 2.4 | 32.5 | 43.1 | 19.5 | 20.1 | 0.0 | 57.5 | 37.3 | 23.6 | 43.3 | 17.4 | 42.5 | 48.3 | 39.4 | 0.0 | 47.3 | 15.4 | 1.0 | 11.1 | 40.0 | 41.6 | 52.7 | 69.2 | 0.0 | 32.8 |
