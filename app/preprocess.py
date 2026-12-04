"""Clean up a notebook photo before the model reads it."""
import numpy as np
from PIL import Image, ImageFilter, ImageOps


def flatten(img: Image.Image) -> Image.Image:
    """Remove shadows and darken the ink."""
    gray = ImageOps.grayscale(img)
    # A heavy blur keeps only the lighting. Dividing by it flattens shadows.
    light = np.asarray(gray.filter(ImageFilter.GaussianBlur(radius=max(gray.size) // 40)), dtype=float)
    flat = np.clip(np.asarray(gray, dtype=float) / np.maximum(light, 1) * 255, 0, 255)
    flat = np.clip((flat - 80) * 255 / (235 - 80), 0, 255)  # stretch contrast
    return Image.fromarray(flat.astype(np.uint8))


def clean(img: Image.Image) -> Image.Image:
    """Flattened copy, cropped to the writing."""
    out = flatten(img)
    ink = out.point(lambda v: 255 if v < 128 else 0).filter(ImageFilter.MedianFilter(3)).getbbox()
    if ink:
        pad = 40
        out = out.crop((max(ink[0] - pad, 0), max(ink[1] - pad, 0),
                        min(ink[2] + pad, out.width), min(ink[3] + pad, out.height)))
    return out.convert("RGB")
