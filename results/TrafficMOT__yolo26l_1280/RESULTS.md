# Results - TrafficMOT, detector `yolo26l_1280`

27 sequences, 810 frames. Metrics from `reidbench/metrics` (car class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | **69.44** | 87.54 | 74.83 | 87.33 | 65.46 | 2 | 55.33 | 55.98 | 91.88 | 5.9 | 2.80 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | **69.44** | 87.54 | 74.83 | 87.33 | 65.46 | 2 | 55.33 | 55.98 | 91.88 | 4.5 | 3.29 |
| Deep OC-SORT | `none` | **69.44** | 87.54 | 74.83 | 87.33 | 65.46 | 2 | 55.33 | 55.98 | 91.88 | - | 6.79 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 66.57 | 84.12 | 72.84 | 87.70 | 62.29 | 0 | 52.90 | 53.55 | 91.70 | 5.9 | 2.80 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | **66.72** | 84.24 | 73.03 | 87.51 | 62.66 | 0 | 53.06 | 53.71 | 91.64 | 4.5 | 3.29 |
| FastTracker | `osnet_ain_x1_0_vehicle` | **67.54** | 86.15 | 74.33 | 85.22 | 65.90 | 0 | 53.12 | 54.48 | 88.86 | 5.9 | 2.81 |
| FastTracker | `osnet_ain_x1_0_msmt17` | **67.54** | 86.15 | 74.33 | 85.22 | 65.90 | 0 | 53.12 | 54.48 | 88.86 | 4.5 | 3.30 |
| FastTracker | `none` | **67.54** | 86.15 | 74.33 | 85.22 | 65.90 | 0 | 53.12 | 54.48 | 88.86 | - | 6.85 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of TrafficMOT-BLR_1651660240, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.15 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_vehicle` | 47.9 | 5.9 | 5.9 | 25.4 | 210 | 88 | 479 |
| `osnet_ain_x1_0_msmt17` | 36.6 | 4.5 | 4.5 | 25.4 | 157 | 86 | 479 |
| `yolo26n_reid` | - | - | - | - | - | - | - |
| `osnet_x1_0_msmt17` | - | - | - | - | - | - | - |
| `fastreid_sbs_r50ibn_msmt17` | - | - | - | - | - | - | - |

## ReID models

| key | model | embedding dim | crops embedded |
|---|---|---:|---:|
| `osnet_ain_x1_0_vehicle` | OSNet-AIN x1.0, vehicles (OpenVINO vehicle-reid-0001, ONNX) | 512 | 14419 |
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 14419 |
| `yolo26n_reid` | yolo26n-reid.onnx (stand-in: YOLO26n-cls ImageNet embedding, see scripts/export_yolo26n_reid_onnx.py) | ? | 0 |
| `osnet_x1_0_msmt17` | deep-person-reid (torchreid) OSNet x1.0, MSMT17 | ? | 0 |
| `fastreid_sbs_r50ibn_msmt17` | fast-reid SBS(R50-ibn), MSMT17 | ? | 0 |

## Per-sequence HOTA

| Tracker | ReID | TrafficMOT-BLR_1651660240 | TrafficMOT-BLR_1651660258 | TrafficMOT-BLR_1651660263 | TrafficMOT-BLR_1651661583 | TrafficMOT-BLR_1651661588 | TrafficMOT-BLR_1651661594 | TrafficMOT-BLR_1651661605 | TrafficMOT-BLR_1651661613 | TrafficMOT-BLR_1651661618 | TrafficMOT-BLR_1651661624 | TrafficMOT-BLR_1651661629 | TrafficMOT-Mumbai_1650527391 | TrafficMOT-Nd_O2_1654062120 | TrafficMOT-Nd_O2_1654062143 | TrafficMOT-Nd_O2_1654062396 | TrafficMOT-Nd_O2_1654062402 | TrafficMOT-Nd_O2_1654062407 | TrafficMOT-Nd_O2_1654062415 | TrafficMOT-Nd_O2_1654064405 | TrafficMOT-Nd_O_1654056454 | TrafficMOT-Nd_O_1654056498 | TrafficMOT-Nd_O_1654057349 | TrafficMOT-Nd_O_1654057806 | TrafficMOT-Nd_O_1654057821 | TrafficMOT-NoidaSW_1651002804 | TrafficMOT-Noida_1650520738 | TrafficMOT-Noida_1650520838 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `none` | 62.2 | 79.6 | 52.7 | 74.9 | 81.0 | 38.5 | 70.3 | 67.7 | 90.1 | 62.7 | 52.9 | 52.1 | 79.3 | 74.7 | 79.9 | 94.4 | 50.8 | 92.7 | 68.7 | 59.5 | 72.5 | 75.8 | 76.3 | 75.4 | 98.9 | 25.7 | 51.3 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 62.2 | 79.6 | 52.7 | 74.9 | 81.0 | 38.5 | 70.3 | 67.7 | 90.1 | 62.7 | 52.9 | 52.1 | 79.3 | 74.7 | 79.9 | 94.4 | 50.8 | 92.7 | 68.7 | 59.5 | 72.5 | 75.8 | 76.3 | 75.4 | 98.9 | 25.7 | 51.3 |
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | 62.2 | 79.6 | 52.7 | 74.9 | 81.0 | 38.5 | 70.3 | 67.7 | 90.1 | 62.7 | 52.9 | 52.1 | 79.3 | 74.7 | 79.9 | 94.4 | 50.8 | 92.7 | 68.7 | 59.5 | 72.5 | 75.8 | 76.3 | 75.4 | 98.9 | 25.7 | 51.3 |
| FastTracker | `none` | 63.2 | 77.0 | 61.5 | 71.3 | 77.2 | 30.7 | 70.7 | 65.5 | 86.9 | 59.9 | 56.9 | 61.1 | 76.6 | 69.2 | 74.1 | 86.5 | 55.0 | 88.5 | 62.9 | 59.4 | 70.7 | 72.3 | 71.7 | 71.1 | 94.4 | 18.6 | 47.9 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 63.2 | 77.0 | 61.5 | 71.3 | 77.2 | 30.7 | 70.7 | 65.5 | 86.9 | 59.9 | 56.9 | 61.1 | 76.6 | 69.2 | 74.1 | 86.5 | 55.0 | 88.5 | 62.9 | 59.4 | 70.7 | 72.3 | 71.7 | 71.1 | 94.4 | 18.6 | 47.9 |
| FastTracker | `osnet_ain_x1_0_vehicle` | 63.2 | 77.0 | 61.5 | 71.3 | 77.2 | 30.7 | 70.7 | 65.5 | 86.9 | 59.9 | 56.9 | 61.1 | 76.6 | 69.2 | 74.1 | 86.5 | 55.0 | 88.5 | 62.9 | 59.4 | 70.7 | 72.3 | 71.7 | 71.1 | 94.4 | 18.6 | 47.9 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 61.2 | 77.3 | 57.2 | 71.2 | 78.2 | 36.7 | 67.1 | 61.5 | 82.2 | 62.7 | 58.1 | 59.6 | 78.9 | 67.5 | 75.9 | 87.7 | 54.4 | 86.9 | 64.1 | 57.0 | 67.8 | 70.6 | 69.3 | 71.0 | 92.4 | 20.9 | 47.7 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 61.4 | 76.3 | 57.2 | 70.6 | 77.2 | 35.9 | 67.1 | 61.5 | 82.2 | 62.3 | 57.8 | 58.4 | 78.9 | 68.1 | 75.9 | 87.7 | 54.4 | 87.3 | 64.1 | 57.0 | 67.8 | 70.8 | 69.4 | 70.9 | 92.4 | 19.6 | 48.0 |
