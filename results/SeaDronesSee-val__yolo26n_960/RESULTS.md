# Results - SeaDronesSee-val, detector `yolo26n_960`

14 sequences, 5662 frames. Metrics from `reidbench/metrics` (boat class). Hardware: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz, 4 CPU threads; speed measured on cuda (NVIDIA GeForce GTX 1050 Ti).

## Main table

| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | **39.19** | 51.88 | 46.61 | 85.38 | 32.06 | 11 | 30.00 | 37.09 | 80.59 | 6.0 | 11.18 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | **39.19** | 51.88 | 46.61 | 85.38 | 32.06 | 11 | 30.00 | 37.09 | 80.59 | 4.5 | 13.92 |
| Deep OC-SORT | `none` | **39.19** | 51.88 | 46.61 | 85.38 | 32.06 | 11 | 30.00 | 37.09 | 80.59 | - | 60.16 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 53.94 | 72.23 | 66.37 | 96.41 | 50.60 | 0 | 40.53 | 49.61 | 80.14 | 6.0 | 11.17 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | **53.94** | 72.18 | 66.31 | 96.25 | 50.58 | 0 | 40.55 | 49.50 | 80.22 | 4.5 | 13.90 |
| FastTracker | `osnet_ain_x1_0_vehicle` | **49.24** | 69.80 | 57.24 | 90.67 | 41.82 | 2 | 35.23 | 44.19 | 79.91 | 6.0 | 11.23 |
| FastTracker | `osnet_ain_x1_0_msmt17` | **49.24** | 69.80 | 57.24 | 90.67 | 41.82 | 2 | 35.23 | 44.19 | 79.91 | 4.5 | 13.99 |
| FastTracker | `none` | **49.24** | 69.80 | 57.24 | 90.67 | 41.82 | 2 | 35.23 | 44.19 | 79.91 | - | 61.64 |

Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the same detections; differences between ReID models show up in AssA / IDF1 / IDSW.

**Speed columns** (from `speed.json`, measured in isolation on 30 frames of SDS-01, device cuda, 4 CPU threads): `ReID ms/crop` = model forward time per crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's detections + association). The detector alone takes 0.02 s/frame on this GPU. Compare the ReID models relative to each other. Association-only FPS is in `results.csv`. `-` = not measured. GPU figures cover every process on the GPU.

| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame | GPU util mean % | peak VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `osnet_ain_x1_0_vehicle` | 48.0 | 6.0 | 6.0 | 7.8 | 73 | 90 | 502 |
| `fastreid_bot_r50ibn_vehicleid` | - | - | - | - | - | - | - |
| `fastreid_bot_r50ibn_veriwild` | - | - | - | - | - | - | - |
| `fastreid_sbs_r50ibn_veri` | - | - | - | - | - | - | - |
| `vit_base_dinov3_vesselreid` | - | - | - | - | - | - | - |
| `osnet_ain_x1_0_msmt17` | 36.5 | 4.5 | 4.5 | 7.8 | 55 | 87 | 502 |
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
| `osnet_ain_x1_0_vehicle` | OSNet-AIN x1.0, vehicles (OpenVINO vehicle-reid-0001, ONNX) | 512 | 22931 |
| `fastreid_bot_r50ibn_vehicleid` | fast-reid BoT(R50-ibn), VehicleID | ? | 0 |
| `fastreid_bot_r50ibn_veriwild` | fast-reid BoT(R50-ibn), VERI-Wild | ? | 0 |
| `fastreid_sbs_r50ibn_veri` | fast-reid SBS(R50-ibn), VeRi | ? | 0 |
| `vit_base_dinov3_vesselreid` | DINOv3 ViT-B/16, VesselReID | ? | 0 |
| `osnet_ain_x1_0_msmt17` | OSNet-AIN x1.0, MSMT17 (ONNX) | 512 | 22931 |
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
| Deep OC-SORT | `none` | 13.4 | 43.2 | 40.4 | 0.0 | 0.8 | 57.8 | 0.0 | 94.3 | 58.6 | 0.0 | 13.9 | 20.0 | 14.8 | 0.0 |
| Deep OC-SORT | `osnet_ain_x1_0_msmt17` | 13.4 | 43.2 | 40.4 | 0.0 | 0.8 | 57.8 | 0.0 | 94.3 | 58.6 | 0.0 | 13.9 | 20.0 | 14.8 | 0.0 |
| Deep OC-SORT | `osnet_ain_x1_0_vehicle` | 13.4 | 43.2 | 40.4 | 0.0 | 0.8 | 57.8 | 0.0 | 94.3 | 58.6 | 0.0 | 13.9 | 20.0 | 14.8 | 0.0 |
| FastTracker | `none` | 0.0 | 46.6 | 53.6 | 0.0 | 6.2 | 70.4 | 0.0 | 91.0 | 62.3 | 0.0 | 27.2 | 34.7 | 22.1 | 0.0 |
| FastTracker | `osnet_ain_x1_0_msmt17` | 0.0 | 46.6 | 53.6 | 0.0 | 6.2 | 70.4 | 0.0 | 91.0 | 62.3 | 0.0 | 27.2 | 34.7 | 22.1 | 0.0 |
| FastTracker | `osnet_ain_x1_0_vehicle` | 0.0 | 46.6 | 53.6 | 0.0 | 6.2 | 70.4 | 0.0 | 91.0 | 62.3 | 0.0 | 27.2 | 34.7 | 22.1 | 0.0 |
| TrackTrack | `osnet_ain_x1_0_msmt17` | 12.6 | 45.7 | 59.6 | 0.0 | 6.9 | 75.9 | 0.0 | 90.8 | 61.0 | 0.0 | 32.2 | 40.3 | 34.5 | 0.0 |
| TrackTrack | `osnet_ain_x1_0_vehicle` | 12.6 | 45.7 | 59.6 | 0.0 | 6.6 | 75.9 | 0.0 | 90.8 | 61.0 | 0.0 | 32.2 | 40.3 | 34.3 | 0.0 |
