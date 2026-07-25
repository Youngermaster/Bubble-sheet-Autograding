"""Reading marks out of a registered sheet.

Every bubble is measured against a **local** background taken from a ring just
outside it, not against a global threshold. That is what lets the same
thresholds work on a sheet with alternating grey row bands, on a photo with a
shadow across the page, and on a clean digital render: whatever the paper looks
like right there is the reference, and the mark is what is much darker than it.

The printed letter inside each empty bubble means darkness alone is ambiguous,
so a second, per-block robust z-score is required as well. Since at most one
bubble in `n_choices` is ever filled, the median across a block tracks the
empty state and a filled bubble stands out as a strong outlier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .models import BubbleReading, MarkState, QuestionReading, Template
from .template import bubble_centers, bubble_radii


@dataclass
class ScoringConfig:
    """Everything that decides "is this bubble filled?" in one place."""

    sample_radius: float = 0.72  # share of the bubble radius that is sampled
    annulus_inner: float = 1.30  # local background ring, as a share of the radius
    annulus_outer: float = 2.10
    ink_ratio: float = 0.62  # a pixel is ink below this share of its local background
    min_dark_frac: float = 0.55  # ink coverage needed to call a bubble filled
    strong_dark_frac: float = 0.80  # coverage that is convincing on its own
    min_z: float = 3.0  # robust z-score against the block baseline
    multi_margin: float = 0.75  # a runner-up this close to the winner means multi-marked


class BubbleScorer(Protocol):
    """Measures one bubble. Implemented here by pixel statistics.

    Kept as a protocol so a learned classifier can replace the heuristic later
    without any other part of the pipeline changing.
    """

    def measure(self, gray: np.ndarray, center: np.ndarray, rx: float, ry: float) -> tuple[
        float, float
    ]:
        """Return (dark_frac, ink) for the bubble at `center`."""
        ...


@dataclass
class PixelScorer:
    config: ScoringConfig

    def measure(
        self, gray: np.ndarray, center: np.ndarray, rx: float, ry: float
    ) -> tuple[float, float]:
        config = self.config
        height, width = gray.shape[:2]
        outer_x = max(2, int(np.ceil(rx * config.annulus_outer)))
        outer_y = max(2, int(np.ceil(ry * config.annulus_outer)))
        cx, cy = int(round(float(center[0]))), int(round(float(center[1])))

        x0, x1 = max(0, cx - outer_x), min(width, cx + outer_x + 1)
        y0, y1 = max(0, cy - outer_y), min(height, cy + outer_y + 1)
        patch = gray[y0:y1, x0:x1]
        if patch.size == 0:
            return 0.0, 0.0

        local = (cx - x0, cy - y0)
        disc = np.zeros(patch.shape, dtype=np.uint8)
        cv2.ellipse(
            disc,
            local,
            (max(1, int(rx * config.sample_radius)), max(1, int(ry * config.sample_radius))),
            0,
            0,
            360,
            255,
            -1,
        )
        ring = np.zeros(patch.shape, dtype=np.uint8)
        cv2.ellipse(ring, local, (outer_x, outer_y), 0, 0, 360, 255, -1)
        cv2.ellipse(
            ring,
            local,
            (
                max(1, int(rx * config.annulus_inner)),
                max(1, int(ry * config.annulus_inner)),
            ),
            0,
            0,
            360,
            0,
            -1,
        )

        disc_pixels = patch[disc > 0]
        ring_pixels = patch[ring > 0]
        if disc_pixels.size == 0:
            return 0.0, 0.0

        # The ring is paper (and whatever shading is on it) around this bubble.
        background = float(np.median(ring_pixels)) if ring_pixels.size else 255.0
        background = max(background, 1.0)

        dark_frac = float(np.mean(disc_pixels < config.ink_ratio * background))
        ink = float(np.clip(1.0 - np.mean(disc_pixels) / background, 0.0, 1.0))
        return dark_frac, ink


def _robust_z(values: np.ndarray) -> np.ndarray:
    """Median/MAD z-scores; a flat block yields zeros rather than infinities."""
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = 1.4826 * mad
    if scale < 1e-6:
        # No spread at all: fall back to the standard deviation so a lone filled
        # bubble in an otherwise pristine block is still an outlier.
        scale = float(np.std(values))
    if scale < 1e-6:
        return np.zeros_like(values)
    return (values - median) / scale


def _decide(
    readings: list[BubbleReading], config: ScoringConfig
) -> tuple[MarkState, list[str], float]:
    """Turn one question's bubble measurements into a verdict."""
    ordered = sorted(readings, key=lambda r: r.dark_frac, reverse=True)
    top = ordered[0]
    runner_up = ordered[1].dark_frac if len(ordered) > 1 else 0.0

    filled = [r for r in ordered if r.filled]
    if not filled:
        # Confidence grows the further the darkest bubble sits below the bar.
        margin = (config.min_dark_frac - top.dark_frac) / max(config.min_dark_frac, 1e-6)
        return MarkState.BLANK, [], float(np.clip(margin, 0.0, 1.0))

    if len(filled) > 1 and filled[1].dark_frac >= config.multi_margin * filled[0].dark_frac:
        marked = [
            r.choice for r in filled if r.dark_frac >= config.multi_margin * filled[0].dark_frac
        ]
        separation = filled[1].dark_frac / max(filled[0].dark_frac, 1e-6)
        confidence = float(np.clip(1.0 - separation, 0.0, 1.0))
        return MarkState.MULTI, marked, confidence

    confidence = float(np.clip((top.dark_frac - runner_up) / max(top.dark_frac, 1e-6), 0.0, 1.0))
    return MarkState.FILLED, [filled[0].choice], confidence


def read_sheet(
    gray: np.ndarray,
    template: Template,
    config: ScoringConfig | None = None,
    scorer: BubbleScorer | None = None,
) -> list[QuestionReading]:
    """Measure every bubble of a registered sheet and decide each question."""
    config = config or ScoringConfig()
    scorer = scorer or PixelScorer(config)

    height, width = gray.shape[:2]
    centers = bubble_centers(template, (width, height))
    rx, ry = bubble_radii(template, (width, height))

    measurements = np.array(
        [[scorer.measure(gray, center, rx, ry) for center in row] for row in centers],
        dtype=np.float64,
    )  # shape: (questions, choices, 2) holding (dark_frac, ink)

    # Baselines are per column-block: print density and paper shading vary more
    # between blocks than within one.
    z_scores = np.zeros(measurements.shape[:2], dtype=np.float64)
    blocks = np.array([q.block for q in template.questions])
    for block in np.unique(blocks):
        rows = blocks == block
        z_scores[rows] = _robust_z(measurements[rows, :, 1].ravel()).reshape(
            measurements[rows, :, 1].shape
        )

    questions: list[QuestionReading] = []
    for index, question in enumerate(template.questions):
        readings = []
        for choice_index, choice in enumerate(template.choices):
            dark_frac, ink = measurements[index, choice_index]
            z = float(z_scores[index, choice_index])
            filled = dark_frac >= config.strong_dark_frac or (
                dark_frac >= config.min_dark_frac and z >= config.min_z
            )
            readings.append(
                BubbleReading(
                    choice=choice,
                    dark_frac=float(dark_frac),
                    ink=float(ink),
                    z=z,
                    filled=bool(filled),
                )
            )
        state, marked, confidence = _decide(readings, config)
        questions.append(
            QuestionReading(
                number=question.number,
                state=state,
                marked=marked,
                confidence=confidence,
                bubbles=readings,
            )
        )
    return questions
