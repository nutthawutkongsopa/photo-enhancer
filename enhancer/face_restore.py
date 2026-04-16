import sys

import numpy as np
from PIL import Image

import torchvision.transforms.functional as _tvf
sys.modules.setdefault("torchvision.transforms.functional_tensor", _tvf)

_MODEL_URL = (
    "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
)


def restore_faces(img: Image.Image) -> Image.Image:
    """Restore and enhance faces using GFPGAN."""
    import torch
    from gfpgan import GFPGANer

    from .utils import download_model, get_device

    model_path = download_model(_MODEL_URL, "GFPGANv1.4.pth")
    device = torch.device(get_device())

    restorer = GFPGANer(
        model_path=str(model_path),
        upscale=1,
        arch="clean",
        channel_multiplier=2,
        device=device,
    )

    arr = np.array(img.convert("RGB"))
    _, _, restored_img = restorer.enhance(
        arr,
        has_aligned=False,
        only_center_face=False,
        paste_back=True,
    )
    return Image.fromarray(restored_img)
