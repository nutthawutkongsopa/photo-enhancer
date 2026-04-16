.PHONY: install install-dev build dist clean lint format test test-all

# ─── Development ───────────────────────────────────────────────

install:
	pip install .

install-dev:
	pip install -e ".[dev]"

# ─── Build ─────────────────────────────────────────────────────

## Build wheel (.whl) and source distribution (.tar.gz) → dist/
build:
	pip install --quiet build
	python -m build

## Build standalone binary with PyInstaller → dist/photo-enhancer
binary:
	pip install --quiet pyinstaller
	pyinstaller app.py \
		--name photo-enhancer \
		--onefile \
		--hidden-import=basicsr \
		--hidden-import=realesrgan \
		--hidden-import=gfpgan \
		--hidden-import=colorizers \
		--collect-all basicsr \
		--collect-all realesrgan \
		--collect-all gfpgan \
		--collect-all colorizers \
		--exclude-module _tkinter \
		--exclude-module matplotlib

## Install from the built wheel (smoke-test the package)
install-wheel:
	pip install dist/photo_enhancer-*.whl --force-reinstall

# ─── Quality ───────────────────────────────────────────────────

lint:
	ruff check .

format:
	ruff format .

test:
	pytest tests/ -v

test-all:
	pytest tests/ -v -m "slow or not slow"

# ─── Clean ─────────────────────────────────────────────────────

clean:
	rm -rf dist/ build/ *.egg-info .eggs __pycache__ **/__pycache__ .pytest_cache
