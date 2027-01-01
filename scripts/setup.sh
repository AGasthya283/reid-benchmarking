#!/usr/bin/env bash
# Fetch third-party ReID code (pinned), weights and the MOT17-50 dataset, and verify checksums.
# Most files come from GitHub; the default ReID model is on Hugging Face, the vehicle one at OpenVINO, and some of the
# optional models are on Hugging Face or Google Drive.
# KITTI, TrafficMOT and SeaDronesSee are not fetched: see scripts/prepare_dataset.py.
set -euo pipefail
extra="" vehicle="" ship=""
for option in "$@"; do
  case "$option" in
    --extra-reid) extra=1 ;;
    --vehicle-reid) vehicle=1 ;;
    --ship-reid) ship=1 ;;
    *) echo "usage: bash scripts/setup.sh [--extra-reid] [--vehicle-reid] [--ship-reid]"; exit 2 ;;
  esac
done
cd "$(dirname "$0")/.."

clone() {  # url dir commit
  if [ ! -d "third_party/$2" ]; then
    git clone -q "$1" "third_party/$2"
    git -C "third_party/$2" checkout -q "$3"
    rm -rf "third_party/$2/.git"
  fi
}
mkdir -p third_party weights data
clone https://github.com/KaiyangZhou/deep-person-reid deep-person-reid f8cd150fdf77e8d9e1ed143b7f308c2c609ded50
clone https://github.com/JDAI-CV/fast-reid           fast-reid        c9bc3ceb2f7a6438b62fb515ea3df6d1e999e95d

fetch() {  # url out sha256
  local file="$2"
  if [ ! -f "$2" ]; then  # renamed only after the check, so that a failed download is fetched again next time
    file="$2.part"
    curl -fsSL --retry 3 -o "$file" "$1"
  fi
  echo "$3  $file" | sha256sum -c --quiet - || { echo "checksum mismatch: $file"; exit 1; }
  if [ "$file" != "$2" ]; then mv "$file" "$2"; fi
}
# detectors (yolov8n: default; yolo26l: main published grid; yolo26n) + YOLO26n-cls (for the yolo26n-reid.onnx stand-in)
fetch https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt      weights/yolov8n.pt      f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36
fetch https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt      weights/yolo26l.pt      9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26
fetch https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt      weights/yolo26n.pt      9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef
fetch https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-cls.pt  weights/yolo26n-cls.pt  0dd6f8dbc448870ac98a3cbb7156f923f7ce21fed3755d4019169ffffd279e81
# default ReID model: OSNet-AIN x1.0 MSMT17, ONNX export at a fixed revision (this one is on Hugging Face)
fetch https://huggingface.co/mprib/osnet-ain-x1-0-msmt17-onnx/resolve/306c3dca7875c91a7cbffe48dadc673de73fbb1b/osnet_ain_x1_0_msmt17.onnx \
      weights/osnet_ain_x1_0_msmt17.onnx f11a8fa82c3980f13f563210ddf197346bbd8d1bd0dca364c4ad6c4e39794116
# vehicle ReID model: OSNet-AIN x1.0, OpenVINO Open Model Zoo vehicle-reid-0001
fetch https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx \
      weights/osnet_ain_x1_0_vehicle_reid.onnx 4aaad3e5db648618b0df3d2ff21c61323985ff9e50194c3d2edd4fb87c92d91f
# fast-reid model zoo: SBS(R50-ibn) MSMT17
fetch https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/msmt_sbs_R50-ibn.pth weights/msmt_sbs_R50-ibn.pth 4e10cfb5dc667df0ff448838df6f9b56c9d10a95b5349bb9afebaf241a16de4a
# torchreid OSNet x1.0 MSMT17. The official link is on Google Drive; this is a byte-identical copy
# (same sha256 found in two independent GitHub repositories; 1041-way MSMT17 classifier).
fetch https://media.githubusercontent.com/media/JongHoonJang/SSS/HEAD/backend/yolo7deep/strong_sort/deep/checkpoint/osnet_x1_0_msmt17.pth \
      weights/osnet_x1_0_msmt17.pth b7d73dc67c016fd044e4027ff856019496392a7aca8fa0ed56d862a1632c1cf2

register() {  # name weights description options; checks the model and writes configs/checkpoints/<name>.yaml
  [ -f "configs/checkpoints/$1.yaml" ] && return
  python scripts/add_checkpoint.py --config configs/benchmark.yaml --runtime onnx --name "$1" --weights "weights/$2" --description "$3" "${@:4}"
}

# more person ReID models, about 710 MB, only with: bash scripts/setup.sh --extra-reid
if [ -n "$extra" ]; then
  # OSNet-AIN x1.0, MSMT17 + Market-1501 + CUHK03 (torchreid model zoo)
  fetch 'https://drive.usercontent.google.com/download?id=1YjJ1ZprCmaKG6MH2P9nScB9FL_Utf9t1&export=download&confirm=t' \
        weights/osnet_ain_ms_m_c.pth 65230b1b447240c8b9ee57bad249f63cad12e60c92f8511c427b4740fbf2f7f5
  # OSNet x0.25, all MSMT17 images (torchreid author's weights repository)
  fetch 'https://huggingface.co/kaiyangzhou/osnet/resolve/a5c5cc037c24235cda3b21085b93ad77c9616224/osnet_x0_25_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth' \
        weights/osnet_x0_25_msmt17.pth cf55163d78fc44c62c82f85ab62d39f10438679b5abe8c698ae08cfa84aa6e18
  # fast-reid BoT(S50), MSMT17
  fetch 'https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/msmt_bot_S50.pth' \
        weights/msmt_bot_S50.pth a3e52441729f368667fac9402cf6aa72cdd466595cd1e2a89aebcfb4c993abe8
  # fast-reid SBS(S50), DanceTrack (the Deep OC-SORT model, copy in the DiffMOT release)
  fetch 'https://github.com/Kroery/DiffMOT/releases/download/v1.0/dance_sbs_S50.pth' \
        weights/dance_sbs_S50.pth 004beb12f0dd9dcf355bc57f5b8cc66b6904fc6d5599fb41ee9403c4c659ab29
  register osnet_ain_x1_0_multi osnet_ain_ms_m_c.pth "torchreid OSNet-AIN x1.0, MSMT17 + Market-1501 + CUHK03" \
           --backend torchreid --arch osnet_ain_x1_0 --input-size 256 128
  register osnet_x0_25_msmt17 osnet_x0_25_msmt17.pth "torchreid OSNet x0.25, MSMT17" \
           --backend torchreid --arch osnet_x0_25 --input-size 256 128
  register fastreid_bot_s50_msmt17 msmt_bot_S50.pth "fast-reid BoT(S50), MSMT17" \
           --backend fastreid --fastreid-config configs/MSMT17/bagtricks_S50.yml --input-size 256 128
  # trained on DanceTrack; fast-reid has no config of that name, and this one has the same architecture
  register fastreid_sbs_s50_dance dance_sbs_S50.pth "fast-reid SBS(S50), DanceTrack" \
           --backend fastreid --fastreid-config configs/MSMT17/sbs_S50.yml --input-size 384 128
fi

# vehicle ReID models of the fast-reid model zoo, about 1.8 GB, only with: bash scripts/setup.sh --vehicle-reid
if [ -n "$vehicle" ]; then
  fetch 'https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/veri_sbs_R50-ibn.pth' \
        weights/veri_sbs_R50-ibn.pth 57fb9c17d88911ea64390bf5427f43511435e7f88f6eed9dbc969d4b611e53cd
  fetch 'https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/vehicleid_bot_R50-ibn.pth' \
        weights/vehicleid_bot_R50-ibn.pth 48992dbfdb99b93c9a0c2f15dd27b7a738f8b8a7e49dd231391ed211f88d759a
  fetch 'https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/veriwild_bot_R50-ibn.pth' \
        weights/veriwild_bot_R50-ibn.pth f591e4f7f31ce0be2f4079171cfc03fcbecab5ea5b40f9148c753b9c6f061e8e
  register fastreid_sbs_r50ibn_veri veri_sbs_R50-ibn.pth "fast-reid SBS(R50-ibn), VeRi" --objects car boat \
           --backend fastreid --fastreid-config configs/VeRi/sbs_R50-ibn.yml --input-size 256 256
  register fastreid_bot_r50ibn_vehicleid vehicleid_bot_R50-ibn.pth "fast-reid BoT(R50-ibn), VehicleID" --objects car boat \
           --backend fastreid --fastreid-config configs/VehicleID/bagtricks_R50-ibn.yml --input-size 256 256
  register fastreid_bot_r50ibn_veriwild veriwild_bot_R50-ibn.pth "fast-reid BoT(R50-ibn), VERI-Wild" --objects car boat \
           --backend fastreid --fastreid-config configs/VERIWild/bagtricks_R50-ibn.yml --input-size 256 256
fi

# ReID model trained on ships, 346 MB, only with: bash scripts/setup.sh --ship-reid
if [ -n "$ship" ]; then
  # DINOv3 ViT-B/16, VesselReID, at a fixed revision. DINOv3 License: read it before use
  fetch 'https://huggingface.co/sangioai/vessel-reid-vit-base-dinov3/resolve/a6293d632f94e3fc62a6b558e9ead71eb0e4e176/model.safetensors' \
        weights/vessel_reid_vit_base_dinov3.safetensors e3b8a2f14eee687d043f7c522fbdc217c78888b6a3a15d0c8a68bb40695be262
  register vit_base_dinov3_vesselreid vessel_reid_vit_base_dinov3.safetensors "DINOv3 ViT-B/16, VesselReID" --objects boat \
           --factory reidbench.reid.ships:vit_base_dinov3 --input-size 224 224
fi

# MOT17-50: MOT17 train, 7 sequences, first 50% of frames of each (BoxMOT release asset)
if [ ! -d data/MOT17-50 ]; then
  fetch https://github.com/mikel-brostrom/boxmot/releases/download/v10.0.83/MOT17-50.zip data/MOT17-50.zip \
        6a84f4c5db50b6b8268838fc76bde8eddd2dff3008f7dc744f5cd761997dc614
  unzip -q data/MOT17-50.zip -d data -x '__MACOSX/*' && rm data/MOT17-50.zip
fi

# yolo26n-reid.onnx stand-in (skip if you dropped your own model in weights/)
[ -f weights/yolo26n-reid.onnx ] || python scripts/export_yolo26n_reid_onnx.py
echo "setup done"
