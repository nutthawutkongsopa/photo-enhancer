import numpy as np
import pytest
from PIL import Image

from enhancer.pipeline import EnhancementOptions, enhance


@pytest.fixture
def sample_rgb():
    arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    return Image.fromarray(arr)


@pytest.fixture
def sample_gray():
    arr = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
    return Image.fromarray(arr).convert("L")


def test_no_enhancements_returns_same_image(sample_rgb):
    opts = EnhancementOptions(denoise=False, upscale=False, colorize=False, face_restore=False)
    result = enhance(sample_rgb, opts)
    assert result is sample_rgb


def test_denoise_preserves_size(sample_rgb):
    opts = EnhancementOptions(denoise=True, upscale=False, colorize=False, face_restore=False)
    result = enhance(sample_rgb, opts)
    assert result.size == sample_rgb.size


def test_denoise_returns_rgb(sample_rgb):
    opts = EnhancementOptions(denoise=True, upscale=False, colorize=False, face_restore=False)
    result = enhance(sample_rgb, opts)
    assert result.mode == "RGB"


@pytest.mark.slow
def test_upscale_doubles_size(sample_rgb):
    opts = EnhancementOptions(denoise=False, upscale=True, upscale_factor=2, colorize=False, face_restore=False)
    result = enhance(sample_rgb, opts)
    assert result.size == (128, 128)


@pytest.mark.slow
def test_colorize_returns_rgb(sample_gray):
    opts = EnhancementOptions(denoise=False, upscale=False, colorize=True, face_restore=False)
    result = enhance(sample_gray, opts)
    assert result.mode == "RGB"
