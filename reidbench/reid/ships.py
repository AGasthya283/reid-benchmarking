"""Factory for a ReID model trained on ships (backend ``custom``, see scripts/setup.sh --ship-reid)."""
from __future__ import annotations


def vit_base_dinov3(weights):
    """DINOv3 ViT-B/16 with a projection to 256 features. Input 224x224, RGB, ImageNet mean and std.

    The file holds plain tensors, and every one of them must fit: a missing or unknown name is an error."""
    import timm
    from torch import nn

    encoder = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0)
    dim = encoder.num_features
    model = nn.Sequential()
    model.add_module("encoder", encoder)
    model.add_module("projector", nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 256)))
    if weights:
        from safetensors.torch import load_file

        model.load_state_dict(load_file(weights))
    return model
