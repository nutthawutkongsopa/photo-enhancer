from dataclasses import dataclass

import click
from PIL import Image


@dataclass
class EnhancementOptions:
    denoise: bool = True
    upscale: bool = True
    upscale_factor: int = 4
    colorize: bool = False
    face_restore: bool = True


def enhance(img: Image.Image, opts: EnhancementOptions) -> Image.Image:
    """Run the enhancement pipeline in the recommended order."""
    if opts.denoise:
        click.echo("  [1/4] Denoising...")
        from .denoiser import denoise
        img = denoise(img)

    if opts.colorize:
        click.echo("  [2/4] Colorizing...")
        from .colorizer import colorize
        img = colorize(img)

    if opts.upscale:
        click.echo(f"  [3/4] Upscaling {opts.upscale_factor}x...")
        from .upscaler import upscale
        img = upscale(img, scale=opts.upscale_factor)

    if opts.face_restore:
        click.echo("  [4/4] Restoring faces...")
        from .face_restore import restore_faces
        img = restore_faces(img)

    return img
