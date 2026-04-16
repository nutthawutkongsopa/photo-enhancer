import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .utils import download_model, get_device

# PyTorch weights hosted on S3 (official source used by the `colorizers` package)
_WEIGHTS_URL = (
    "https://colorizers.s3.us-east-2.amazonaws.com/"
    "colorization_release_v2-9b330a0b.pth"
)


class _ECCVGenerator(nn.Module):
    """ECCV16 colorization network (Zhang et al., 2016)."""

    def __init__(self):
        super().__init__()
        norm = nn.BatchNorm2d
        self.model1 = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(True), norm(64),
        )
        self.model2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, 2, 1), nn.ReLU(True), norm(128),
        )
        self.model3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 2, 1), nn.ReLU(True), norm(256),
        )
        self.model4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), norm(512),
        )
        self.model5 = nn.Sequential(
            nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True), norm(512),
        )
        self.model6 = nn.Sequential(
            nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 2, dilation=2), nn.ReLU(True), norm(512),
        )
        self.model7 = nn.Sequential(
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), norm(512),
        )
        self.model8 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(256, 313, 1),
        )
        self.softmax = nn.Softmax(dim=1)
        self.model_out = nn.Conv2d(313, 2, 1, bias=False)
        self.upsample4 = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)

    def forward(self, x):
        x = self.model8(self.model7(self.model6(self.model5(
            self.model4(self.model3(self.model2(self.model1(x))))
        )))
        )
        return self.upsample4(self.model_out(self.softmax(x)))


def _load_model(device: str) -> _ECCVGenerator:
    weights_path = download_model(_WEIGHTS_URL, "colorization_release_v2.pth")
    model = _ECCVGenerator()
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def colorize(img: Image.Image) -> Image.Image:
    """Colorize a grayscale photo using the ECCV16 model (Zhang et al., 2016)."""
    device = get_device()
    model = _load_model(device)

    img_rgb = np.array(img.convert("RGB")).astype(np.float32) / 255.0
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    img_l = img_lab[:, :, 0]  # range [0, 100]
    h, w = img_l.shape

    # Model input: L channel resized to 256×256, mean-centered
    img_l_rs = cv2.resize(img_l, (256, 256))
    tens_l = torch.from_numpy((img_l_rs - 50.0)[np.newaxis, np.newaxis]).float().to(device)

    with torch.no_grad():
        out_ab = model(tens_l)[0].cpu().permute(1, 2, 0).numpy()

    # Upsample predicted ab back to original resolution
    out_ab = cv2.resize(out_ab, (w, h))

    img_lab_out = np.concatenate((img_l[:, :, np.newaxis], out_ab), axis=2)
    img_rgb_out = np.clip(cv2.cvtColor(img_lab_out.astype(np.float32), cv2.COLOR_LAB2RGB), 0.0, 1.0)
    return Image.fromarray((img_rgb_out * 255).astype(np.uint8))
