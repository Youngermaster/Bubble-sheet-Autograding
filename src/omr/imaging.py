"""Image loading and the canonical page frame.

The whole pipeline works in a *canonical frame*: the rectified page resampled so
that its long side is :data:`CANONICAL_LONG_SIDE` pixels. The source sheets are
small (a v3 sheet is 616x990, its bubbles roughly 10x7 px) which is far too
coarse for reliable blob detection, so upsampling to the canonical frame is what
makes the rest of the pipeline work.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CANONICAL_LONG_SIDE = 2000


def load_image(path: str | Path) -> np.ndarray:
    """Read an image from disk as BGR, raising a clear error if it is unreadable."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def decode_image(data: bytes) -> np.ndarray:
    """Decode image bytes (e.g. an HTTP upload) as BGR."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image data")
    return image


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_long_side(image: np.ndarray, long_side: int = CANONICAL_LONG_SIDE) -> np.ndarray:
    """Resample so the longer dimension equals `long_side`, preserving aspect."""
    height, width = image.shape[:2]
    scale = long_side / max(height, width)
    if abs(scale - 1.0) < 1e-3:
        return image.copy()
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=interpolation)


def enhance_for_features(gray: np.ndarray) -> np.ndarray:
    """Boost local contrast before feature detection.

    Phone photos of a sheet have soft, unevenly lit edges; CLAHE gives ORB
    enough texture to work with. It is deliberately *not* used for bubble
    scoring, which relies on a local background estimate instead.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def estimate_background(gray: np.ndarray, kernel_size: int) -> np.ndarray:
    """Morphological-close background estimate, used for debug visualisations."""
    size = kernel_size | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)


def write_image(path: str | Path, image: np.ndarray) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), image):
        raise OSError(f"Could not write image: {out}")
    return out


def encode_png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Could not encode image as PNG")
    return buffer.tobytes()
