#!/usr/bin/env python3
import warnings

# Suppress noisy UserWarnings from third-party libraries that are irrelevant
# to end users (GPU CC mismatch handled by get_device(); torchvision deprecations
# are internal to gfpgan/realesrgan and not actionable by us).
warnings.filterwarnings("ignore", category=UserWarning, module=r"torch\.cuda")
warnings.filterwarnings("ignore", category=UserWarning, module=r"torchvision\.models\._utils")

import click
from pathlib import Path
from PIL import Image

from enhancer.pipeline import EnhancementOptions, enhance


@click.command()
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o", "--output", "output_path",
    type=click.Path(path_type=Path), default=None,
    help="Output path (default: <input>_enhanced.<ext>)",
)
@click.option("--denoise/--no-denoise", default=True, show_default=True,
              help="Remove noise and scratches")
@click.option("--upscale/--no-upscale", default=True, show_default=True,
              help="Upscale resolution with Real-ESRGAN")
@click.option("--scale", default="4", type=click.Choice(["2", "4"]), show_default=True,
              help="Upscale factor")
@click.option("--colorize/--no-colorize", default=False, show_default=True,
              help="Colorize a black-and-white photo")
@click.option("--face-restore/--no-face-restore", default=True, show_default=True,
              help="Restore faces with GFPGAN")
def main(input_path, output_path, denoise, upscale, scale, colorize, face_restore):
    """Enhance an old or degraded photo using AI."""
    if output_path is None:
        output_path = input_path.parent / f"{input_path.stem}_enhanced{input_path.suffix}"

    click.echo(f"Input:  {input_path}")
    click.echo(f"Output: {output_path}")

    img = Image.open(input_path)

    opts = EnhancementOptions(
        denoise=denoise,
        upscale=upscale,
        upscale_factor=int(scale),
        colorize=colorize,
        face_restore=face_restore,
    )

    result = enhance(img, opts)
    result.save(output_path)
    click.echo(click.style("Done.", fg="green"))


if __name__ == "__main__":
    main()
