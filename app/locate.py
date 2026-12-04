"""Find where each handwritten line sits on the photo, without a model.

Straighten the page, add up the ink in every row, and treat each run of inked
rows as one line of writing.
"""
import math

import numpy as np
from PIL import Image

from . import preprocess


def ink_mask(img: Image.Image) -> Image.Image:
    return preprocess.flatten(img).point(lambda v: 255 if v < 128 else 0)


def straighten(mask: Image.Image) -> float:
    """The rotation (degrees) that makes the rows of ink sharpest."""
    small = mask.resize((mask.width // 3, mask.height // 3))
    def sharpness(angle):
        rows = np.asarray(small.rotate(angle), dtype=float).sum(axis=1)
        return (rows ** 2).sum()
    return max(range(-12, 13), key=sharpness)


def bands(rows: np.ndarray) -> list[list[int]]:
    found, start = [], None
    for y, inked in enumerate(list(rows > 3) + [False]):
        if inked and start is None:
            start = y
        elif not inked and start is not None:
            found.append([start, y])
            start = None
    return found


def line_boxes(img: Image.Image, count: int) -> list[dict]:
    """One ellipse per written line, as fractions of the photo. Empty if unsure."""
    mask = ink_mask(img)
    angle = straighten(mask)
    pixels = np.asarray(mask.rotate(angle)) > 0
    found = bands(pixels.sum(axis=1))
    if not found:
        return []
    ink = [pixels[a:b].sum() for a, b in found]
    found = [band for band, amount in zip(found, ink) if amount > 0.08 * np.median(ink)]  # specks

    # A raised "2" can form its own thin band: join it to the nearest neighbour.
    while len(found) > count:
        gaps = [found[i + 1][0] - found[i][1] for i in range(len(found) - 1)]
        i = int(np.argmin(gaps))
        found[i:i + 2] = [[found[i][0], found[i + 1][1]]]
    if len(found) != count:
        return []  # better no circle than a circle on the wrong line

    width, height = img.size
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    boxes = []
    for top, bottom in found:
        columns = np.flatnonzero(pixels[top:bottom].sum(axis=0) > 1)
        if not len(columns):
            return []
        left, right = columns[0], columns[-1]
        # Rotate the centre back onto the original photo.
        dx, dy = (left + right) / 2 - width / 2, (top + bottom) / 2 - height / 2
        boxes.append({
            "cx": float(width / 2 + dx * cos - dy * sin) / width,
            "cy": float(height / 2 + dx * sin + dy * cos) / height,
            "rx": float((right - left) / 2 + 25) / width,
            "ry": float((bottom - top) / 2 + 12) / height,
            "angle": angle,
        })
    return boxes
