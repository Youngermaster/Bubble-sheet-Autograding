"""Bubble candidate detection.

This runs **once**, on the reference sheet, to discover where the bubbles are.
Student sheets are never re-detected — they are registered onto the template and
sampled at fixed positions — because at the resolution of a real answer sheet
blob detection is not reliable enough to trust per-image.

Empty and filled bubbles must both be found. The outline of an empty bubble's
ring encloses the same area as a filled bubble's disc, so both look like the
same round blob. Contours are retrieved with ``RETR_LIST`` rather than
``RETR_EXTERNAL`` because sheets like the UEX one are enclosed in a solid
border: with ``RETR_EXTERNAL`` that single frame is the only contour returned
and every bubble hides inside it. ``RETR_LIST`` also yields the inner boundary
of each ring, which :func:`_deduplicate` collapses back onto the outer one.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BubbleCandidate:
    """A round blob that could be a bubble, in canonical-frame pixels."""

    cx: float
    cy: float
    w: float
    h: float

    @property
    def center(self) -> tuple[float, float]:
        return self.cx, self.cy


@dataclass
class DetectionConfig:
    """Shape gates for what counts as a bubble-like blob."""

    min_side: int = 6
    min_extent: float = 0.45  # contour area vs bounding-box area; a disc is ~0.79
    max_extent: float = 1.05
    min_aspect: float = 0.45
    max_aspect: float = 2.4
    min_circularity: float = 0.50
    size_tolerance_low: float = 0.68  # keep blobs within this band of the modal size
    size_tolerance_high: float = 1.45
    max_area_ratio: float = 0.005  # a bubble never covers more than 0.5% of the page
    ink_ratio: float = 0.72  # a pixel is ink below this share of its local background


@dataclass
class DetectionResult:
    candidates: list[BubbleCandidate]
    mask: np.ndarray
    modal_w: float
    modal_h: float


def background_of(gray: np.ndarray) -> np.ndarray:
    """Estimate the paper level behind the ink with a morphological close.

    The kernel is ~1/20th of the page, i.e. several times a bubble, so ink is
    erased while the paper's own shading is preserved.
    """
    size = int(np.clip(min(gray.shape[:2]) // 20, 31, 151)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return np.maximum(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel), 1)


def binarize(gray: np.ndarray, ink_ratio: float = 0.72) -> np.ndarray:
    """Ink-as-white binary mask, robust to grey row bands and camera shadows.

    Marking a pixel as ink when it is *relatively* darker than its local
    background — rather than by an absolute or adaptive-mean threshold — is what
    keeps the grey row bands of the UEX sheet out of the mask: a band sits at
    ~78% of the paper level, while any printed or pencilled mark is far below.
    """
    ratio = gray.astype(np.float32) / background_of(gray).astype(np.float32)
    mask = ((ratio < ink_ratio) * 255).astype(np.uint8)
    # Seal hairline gaps in anti-aliased rings so each bubble is one closed outline.
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _modal_value(values: np.ndarray, bin_width: float = 1.0) -> float:
    """Peak of a smoothed histogram, falling back to the median."""
    if values.size == 0:
        return 0.0
    low, high = float(values.min()), float(values.max())
    if high - low < bin_width:
        return float(np.median(values))
    bins = max(4, int((high - low) / bin_width))
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    # A 3-tap smooth stops a single noisy bin from winning the vote.
    smoothed = np.convolve(counts.astype(float), np.array([1.0, 2.0, 1.0]), mode="same")
    peak = int(np.argmax(smoothed))
    return float((edges[peak] + edges[peak + 1]) / 2)


def _shape_filter(contour: np.ndarray, config: DetectionConfig, max_area: float) -> bool:
    _, _, w, h = cv2.boundingRect(contour)
    if w < config.min_side or h < config.min_side:
        return False
    area = cv2.contourArea(contour)
    if area <= 0 or area > max_area:
        return False
    if not config.min_extent <= area / (w * h) <= config.max_extent:
        return False
    if not config.min_aspect <= w / h <= config.max_aspect:
        return False
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return False
    circularity = 4 * np.pi * area / (perimeter * perimeter)
    return circularity >= config.min_circularity


def _deduplicate(rough: list[BubbleCandidate]) -> list[BubbleCandidate]:
    """Collapse concentric contours (a ring's inner and outer boundary) into one.

    Candidates are visited largest first and a smaller one is dropped when it
    sits inside an already-kept blob, so each bubble is represented by its outer
    boundary — the same thing a filled bubble's single contour gives.
    """
    if not rough:
        return []
    cell = max(8, int(np.median([max(c.w, c.h) for c in rough])))
    grid: dict[tuple[int, int], list[BubbleCandidate]] = {}
    kept: list[BubbleCandidate] = []

    for candidate in sorted(rough, key=lambda c: c.w * c.h, reverse=True):
        gx, gy = int(candidate.cx // cell), int(candidate.cy // cell)
        overlaps = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in grid.get((gx + dx, gy + dy), ()):
                    if (
                        abs(other.cx - candidate.cx) < 0.6 * other.w
                        and abs(other.cy - candidate.cy) < 0.6 * other.h
                    ):
                        overlaps = True
                        break
                if overlaps:
                    break
            if overlaps:
                break
        if not overlaps:
            kept.append(candidate)
            grid.setdefault((gx, gy), []).append(candidate)
    return kept


def detect_bubbles(gray: np.ndarray, config: DetectionConfig | None = None) -> DetectionResult:
    """Find every bubble-like blob in a canonical-frame grayscale page."""
    config = config or DetectionConfig()
    mask = binarize(gray, config.ink_ratio)
    max_area = config.max_area_ratio * gray.shape[0] * gray.shape[1]

    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rough: list[BubbleCandidate] = []
    for contour in contours:
        if not _shape_filter(contour, config, max_area):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        rough.append(BubbleCandidate(cx=x + w / 2, cy=y + h / 2, w=float(w), h=float(h)))

    rough = _deduplicate(rough)
    if not rough:
        return DetectionResult([], mask, 0.0, 0.0)

    # Bubbles massively outnumber every other round blob on a sheet, so the modal
    # blob size *is* the bubble size. Anything off that scale is punctuation,
    # letters, logo fragments or noise.
    widths = np.array([c.w for c in rough])
    heights = np.array([c.h for c in rough])
    modal_w, modal_h = _modal_value(widths), _modal_value(heights)

    candidates = [
        c
        for c in rough
        if config.size_tolerance_low * modal_w <= c.w <= config.size_tolerance_high * modal_w
        and config.size_tolerance_low * modal_h <= c.h <= config.size_tolerance_high * modal_h
    ]
    return DetectionResult(candidates, mask, modal_w, modal_h)
