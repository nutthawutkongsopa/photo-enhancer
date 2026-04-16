# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Heavy ML dependencies (`torch`, `basicsr`, `realesrgan`, `gfpgan`, `colorizers`) are installed via `requirements.txt`. Models are downloaded automatically on first use and cached in `~/.cache/photo-enhancer/`.

## Commands

```bash
# Run the enhancer
python app.py photo.jpg                          # all features on (except colorize)
python app.py photo.jpg --colorize               # add colorization
python app.py photo.jpg --scale 2 -o out.jpg    # 2x upscale, explicit output

# Run tests (fast only)
pytest tests/

# Run including slow model-download tests
pytest tests/ -m slow

# Run a single test
pytest tests/test_pipeline.py::test_denoise_preserves_size -v

# Lint / format
ruff check .
ruff format .
```

## Architecture

```
app.py                  # Click CLI entry point
enhancer/
  pipeline.py           # EnhancementOptions dataclass + enhance() orchestrator
  denoiser.py           # OpenCV Non-Local Means denoising
  upscaler.py           # Real-ESRGAN super-resolution (2x or 4x)
  colorizer.py          # ECCV16 colorization (colorizers package)
  face_restore.py       # GFPGAN face restoration
  utils.py              # Shared model download helper → ~/.cache/photo-enhancer/
tests/
  test_pipeline.py      # pytest; slow tests (model downloads) marked @pytest.mark.slow
```

### Pipeline order

`denoise → colorize → upscale → face_restore`

Colorization happens before upscaling because the ECCV16 model works on the original-resolution L channel. Face restoration runs last to work at the highest available resolution.

### Adding a new enhancement step

1. Create `enhancer/<step>.py` with a function `def <step>(img: Image.Image, ...) -> Image.Image`.
2. Add it to `EnhancementOptions` in `pipeline.py` and insert the call in `enhance()`.
3. Add CLI flags in `app.py`.

### Model caching

`enhancer/utils.py:download_model(url, filename)` handles all model downloads. Models land in `~/.cache/photo-enhancer/<filename>`. Check this directory if a model download needs to be force-refreshed.
