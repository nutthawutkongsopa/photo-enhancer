import sys

import numpy as np
from PIL import Image

# basicsr < 1.4.3 imports from torchvision.transforms.functional_tensor which was
# removed in torchvision 0.16. Patch it before basicsr is imported.
import torchvision.transforms.functional as _tvf
sys.modules.setdefault("torchvision.transforms.functional_tensor", _tvf)

_MODEL_URLS = {
    2: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    4: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
}


def upscale(img: Image.Image, scale: int = 4) -> Image.Image:
    """Upscale image using Real-ESRGAN."""
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    from .utils import download_model, get_device

    if scale not in _MODEL_URLS:
        raise ValueError(f"Unsupported scale {scale}. Choose 2 or 4.")

    model_path = download_model(_MODEL_URLS[scale], f"RealESRGAN_x{scale}plus.pth")

    import torch

    device = get_device()

    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64,
        num_block=23, num_grow_ch=32, scale=scale,
    )
    upsampler = RealESRGANer(
        scale=scale,
        model_path=str(model_path),
        model=model,
        tile=512,
        tile_pad=10,
        pre_pad=0,
        half=device == "cuda",
        device=torch.device(device),
    )

    arr = np.array(img.convert("RGB"))
    output, _ = upsampler.enhance(arr, outscale=scale)
    return Image.fromarray(output)
