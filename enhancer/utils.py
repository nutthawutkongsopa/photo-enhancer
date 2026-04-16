import urllib.request
from pathlib import Path

MODELS_DIR = Path.home() / ".cache" / "photo-enhancer"

# Minimum CUDA compute capability required by the installed PyTorch build.
# GTX 10xx series (sm_61) is below this threshold.
_MIN_CUDA_CC = (7, 5)


def get_device() -> str:
    """Return 'cuda' only when the GPU's compute capability is actually supported."""
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    cc = torch.cuda.get_device_capability()
    if cc < _MIN_CUDA_CC:
        return "cpu"
    return "cuda"


def download_model(url: str, filename: str) -> Path:
    """Download a model file to the shared cache directory if not already present."""
    path = MODELS_DIR / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {filename} ...")
        urllib.request.urlretrieve(url, path)
    return path
