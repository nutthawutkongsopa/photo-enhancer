import cv2
import numpy as np
from PIL import Image


def denoise(img: Image.Image) -> Image.Image:
    """Remove noise and scratches using Non-Local Means denoising."""
    arr = np.array(img.convert("RGB"))
    denoised = cv2.fastNlMeansDenoisingColored(arr, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21)
    return Image.fromarray(denoised)
