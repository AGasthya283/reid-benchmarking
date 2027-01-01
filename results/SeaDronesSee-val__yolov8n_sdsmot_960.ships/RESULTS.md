# Results - SeaDronesSee-val, detector `yolov8n_sdsmot_960`

14 sequences, 5662 frames. Metrics from `reidbench/metrics` (boat class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | 77.00 | 83.69 | 91.37 | 97.44 | 86.02 | 5 | 71.24 | 84.75 | 84.57 | 5.9 | 14.82 |
| Deep OC-SORT | `vit_base_dinov3_vesselreid` | 77.02 | 83.74 | 91.42 | 97.46 | 86.08 | 4 | 71.23 | 84.77 | 84.57 | 25.9 | 4.37 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 76.91 | 83.50 | 91.22 | 97.26 | 85.89 | 5 | 71.22 | 84.75 | 84.57 | 4.5 | 17.96 |
| Deep OC-SORT | `none` | **77.03** | 83.75 | 91.44 | 97.48 | 86.10 | 3 | 71.24 | 84.78 | 84.57 | - | 65.77 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 77.57 | 83.45 | 92.33 | 96.07 | 88.86 | 0 | 72.53 | 86.72 | 84.20 | 5.9 | 14.75 |
| TrackTrack | `vit_base_dinov3_vesselreid` | **77.63** | 83.52 | 92.38 | 96.19 | 88.86 | 0 | 72.59 | 86.83 | 84.20 | 25.9 | 4.37 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 77.55 | 83.45 | 92.32 | 96.06 | 88.86 | 0 | 72.50 | 86.70 | 84.20 | 4.5 | 17.87 |
| FastTracker | `osnet_ain_x1_0_vehicle` | 76.07 | 82.51 | 91.03 | 96.16 | 86.42 | 3 | 70.61 | 84.57 | 83.79 | 5.9 | 14.93 |
| FastTracker | `vit_base_dinov3_vesselreid` | 76.07 | 82.51 | 91.03 | 96.16 | 86.42 | 3 | 70.61 | 84.57 | 83.79 | 25.9 | 4.38 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 76.00 | 82.51 | 90.95 | 95.97 | 86.42 | 3 | 70.49 | 84.39 | 83.79 | 4.5 | 18.10 |
| FastTracker | `none` | **76.07** | 82.51 | 91.04 | 96.17 | 86.42 | 3 | 70.61 | 84.58 | 83.79 | - | 68.26 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of SDS-01, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.01 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_vehicle` | 48.0 | 5.9 | 5.9 | 4.2 | 52 | 90 | 389 |
| `fastreid_bot_r50ibn_vehicleid` | - | - | - | - | - | - | - |
| `fastreid_bot_r50ibn_veriwild` | - | - | - | - | - | - | - |
| `fastreid_sbs_r50ibn_veri` | - | - | - | - | - | - | - |
| `vit_base_dinov3_vesselreid` | 207.6 | 25.9 | 25.9 | 4.2 | 213 | 98 | 647 |
| `osnet_ain_x1_0_msmt17` | 36.9 | 4.5 | 4.5 | 4.2 | 40 | 91 | 389 |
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
| `osnet_ain_x1_0_vehicle` | OSNet-AIN x1.0, vehicles (OpenVINO vehicle-reid-0001, ONNX) | 512 | 36236 |
| `fastreid_bot_r50ibn_vehicleid` | fast-reid BoT(R50-ibn), VehicleID | ? | 0 |
| `fastreid_bot_r50ibn_veriwild` | fast-reid BoT(R50-ibn), VERI-Wild | ? | 0 |
| `fastreid_sbs_r50ibn_veri` | fast-reid SBS(R50-ibn), VeRi | ? | 0 |
| `vit_base_dinov3_vesselreid` | DINOv3 ViT-B/16, VesselReID | 256 | 36236 |
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 36236 |
| `yolo26n_reid` | yolo26n-reid.onnx (stand-in: YOLO26n-cls ImageNet embedding, see scripts/export_yolo26n_reid_onnx.py) | ? | 0 |
| `osnet_x1_0_msmt17` | deep-person-reid (torchreid) OSNet x1.0, MSMT17 | ? | 0 |
| `fastreid_sbs_r50ibn_msmt17` | fast-reid SBS(R50-ibn), MSMT17 | ? | 0 |
| `fastreid_bot_s50_msmt17` | fast-reid BoT(S50), MSMT17 | ? | 0 |
| `fastreid_sbs_s50_dance` | fast-reid SBS(S50), DanceTrack | ? | 0 |
| `osnet_ain_x1_0_multi` | torchreid OSNet-AIN x1.0, MSMT17 + Market-1501 + CUHK03 | ? | 0 |
| `osnet_x0_25_msmt17` | torchreid OSNet x0.25, MSMT17 | ? | 0 |

## Per-sequence HOTA

| Tracker | ReID | SDS-01 | SDS-02 | SDS-04 | SDS-05 | SDS-06 | SDS-09 | SDS-10 | SDS-11 | SDS-12 | SDS-13 | SDS-15 | SDS-16 | SDS-17 | SDS-19 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `none` | 83.4 | 84.8 | 77.0 | 92.3 | 24.6 | 87.1 | 76.4 | 83.3 | 86.3 | 80.0 | 66.2 | 72.6 | 83.4 | 97.9 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 83.4 | 84.8 | 76.7 | 92.3 | 24.2 | 87.1 | 76.4 | 83.3 | 86.3 | 80.0 | 66.2 | 72.6 | 83.4 | 97.9 |
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | 83.2 | 84.8 | 76.9 | 92.3 | 24.2 | 87.1 | 76.4 | 83.3 | 86.3 | 80.0 | 66.2 | 72.6 | 83.4 | 97.9 |
| Deep OC-SORT | `vit_base_dinov3_vesselreid` | 83.5 | 84.8 | 77.0 | 92.3 | 24.2 | 87.1 | 76.4 | 83.3 | 86.3 | 80.0 | 66.2 | 72.6 | 83.4 | 97.9 |
| FastTracker | `none` | 84.6 | 84.8 | 76.3 | 91.0 | 20.0 | 84.9 | 80.5 | 82.9 | 86.1 | 79.6 | 55.7 | 72.3 | 80.5 | 98.3 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 84.6 | 84.8 | 76.3 | 91.0 | 19.9 | 84.9 | 80.5 | 82.9 | 86.1 | 79.6 | 55.7 | 72.3 | 80.5 | 98.3 |
| FastTracker | `osnet_ain_x1_0_vehicle` | 84.6 | 84.8 | 76.3 | 91.0 | 20.0 | 84.9 | 80.5 | 82.9 | 86.1 | 79.6 | 55.7 | 72.3 | 80.5 | 98.3 |
| FastTracker | `vit_base_dinov3_vesselreid` | 84.6 | 84.8 | 76.3 | 91.0 | 20.0 | 84.9 | 80.5 | 82.9 | 86.1 | 79.6 | 55.7 | 72.3 | 80.5 | 98.3 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 83.2 | 83.7 | 77.1 | 90.9 | 44.9 | 86.9 | 79.4 | 81.9 | 85.0 | 77.4 | 66.2 | 73.5 | 80.6 | 97.0 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 83.3 | 83.7 | 77.1 | 90.9 | 45.0 | 86.9 | 79.4 | 81.9 | 85.0 | 77.4 | 66.2 | 73.5 | 80.6 | 97.0 |
| TrackTrack | `vit_base_dinov3_vesselreid` | 83.2 | 83.7 | 77.1 | 90.9 | 45.4 | 86.9 | 79.4 | 81.9 | 85.0 | 77.4 | 66.2 | 74.0 | 80.6 | 97.0 |
