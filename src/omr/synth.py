"""Synthesising filled answer sheets with known ground truth.

There is no corpus of scanned student sheets to test against, so tests generate
their own: take a blank sheet, mark it with answers that are recorded as they
are drawn, then degrade the image the way a phone camera would. Grading the
result and comparing against what was drawn measures the pipeline end to end.

Marks are deliberately imperfect — jittered, under-sized, lightly pencilled —
because a generator that draws a perfect disc in the middle of every bubble
would only ever prove that the easy case works.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .models import Template
from .page import rectify
from .template import bubble_centers, bubble_radii


@dataclass
class MarkStyle:
    """How a pencil mark deviates from a perfect fill."""

    radius_range: tuple[float, float] = (0.70, 1.05)
    center_jitter: float = 0.22  # share of the bubble radius
    darkness_range: tuple[int, int] = (10, 85)  # grey level of the graphite
    strokes: tuple[int, int] = (1, 3)  # overlapping ellipses per mark


@dataclass
class SheetStyle:
    """How often a student misbehaves."""

    blank_rate: float = 0.03
    multi_rate: float = 0.02


@dataclass
class AugmentStyle:
    """Capture conditions to simulate."""

    rotation_deg: float = 4.0
    perspective: float = 0.012  # corner displacement, share of the frame
    blur_sigma: float = 1.1
    shadow_strength: float = 0.30
    noise_sigma: float = 4.0
    jpeg_quality: tuple[int, int] = (55, 92)
    capture_long_side: tuple[int, int] = (900, 1600)


@dataclass
class SyntheticSheet:
    image: np.ndarray
    truth: dict[int, list[str]] = field(default_factory=dict)

    @property
    def answers(self) -> dict[int, str]:
        """Only the unambiguous single marks, i.e. what grading should recover."""
        return {q: marks[0] for q, marks in self.truth.items() if len(marks) == 1}


def choose_answers(
    template: Template,
    rng: np.random.Generator,
    questions: list[int] | None = None,
    style: SheetStyle | None = None,
) -> dict[int, list[str]]:
    """Pick what the student marked for each question in scope."""
    style = style or SheetStyle()
    numbers = questions if questions is not None else [q.number for q in template.questions]

    truth: dict[int, list[str]] = {}
    for number in numbers:
        roll = rng.random()
        if roll < style.blank_rate:
            truth[number] = []
        elif roll < style.blank_rate + style.multi_rate:
            picks = rng.choice(template.choices, size=2, replace=False)
            truth[number] = sorted(picks.tolist())
        else:
            truth[number] = [str(rng.choice(template.choices))]
    return truth


def draw_marks(
    canonical: np.ndarray,
    template: Template,
    truth: dict[int, list[str]],
    rng: np.random.Generator,
    style: MarkStyle | None = None,
) -> np.ndarray:
    """Pencil in the given answers on a canonical-frame sheet."""
    style = style or MarkStyle()
    canvas = canonical.copy()
    height, width = canvas.shape[:2]
    centers = bubble_centers(template, (width, height))
    rx, ry = bubble_radii(template, (width, height))
    index_of = {q.number: i for i, q in enumerate(template.questions)}
    choice_index = {choice: i for i, choice in enumerate(template.choices)}

    for number, marks in truth.items():
        row = index_of.get(number)
        if row is None:
            continue
        for mark in marks:
            column = choice_index.get(mark)
            if column is None:
                continue
            center = centers[row][column]
            grey = int(rng.integers(*style.darkness_range))
            for _ in range(int(rng.integers(*style.strokes)) if style.strokes[1] > 1 else 1):
                scale = rng.uniform(*style.radius_range)
                offset = rng.uniform(-style.center_jitter, style.center_jitter, size=2)
                cv2.ellipse(
                    canvas,
                    (int(center[0] + offset[0] * rx), int(center[1] + offset[1] * ry)),
                    (max(1, int(rx * scale)), max(1, int(ry * scale))),
                    0,
                    0,
                    360,
                    (grey, grey, grey),
                    -1,
                    cv2.LINE_AA,
                )
    return canvas


def _perspective_matrix(
    size: tuple[int, int], rng: np.random.Generator, style: AugmentStyle
) -> np.ndarray:
    """A homography combining a small rotation with a small perspective tilt."""
    width, height = size
    corners = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32
    )
    shift = style.perspective * max(width, height)
    jittered = corners + rng.uniform(-shift, shift, size=corners.shape).astype(np.float32)

    angle = rng.uniform(-style.rotation_deg, style.rotation_deg)
    rotation = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotation = np.vstack([rotation, [0, 0, 1]]).astype(np.float32)

    return rotation @ cv2.getPerspectiveTransform(corners, jittered)


def _apply_shadow(image: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    """Multiply by a linear brightness gradient, as if lit from one side."""
    height, width = image.shape[:2]
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    direction = rng.uniform(-1, 1, size=2)
    field_ = direction[0] * xs / width + direction[1] * ys / height
    field_ = (field_ - field_.min()) / max(float(np.ptp(field_)), 1e-6)
    gain = (1.0 - strength * field_)[:, :, None]
    return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def augment(
    image: np.ndarray, rng: np.random.Generator, style: AugmentStyle | None = None
) -> np.ndarray:
    """Degrade a clean sheet into something that looks photographed."""
    style = style or AugmentStyle()
    height, width = image.shape[:2]

    warped = cv2.warpPerspective(
        image,
        _perspective_matrix((width, height), rng, style),
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    long_side = int(rng.integers(*style.capture_long_side))
    scale = long_side / max(width, height)
    captured = cv2.resize(
        warped,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )

    sigma = rng.uniform(0.2, style.blur_sigma)
    captured = cv2.GaussianBlur(captured, (0, 0), sigma)
    captured = _apply_shadow(captured, rng, rng.uniform(0.0, style.shadow_strength))

    noise = rng.normal(0, style.noise_sigma, captured.shape)
    captured = np.clip(captured.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    quality = int(rng.integers(*style.jpeg_quality))
    ok, encoded = cv2.imencode(".jpg", captured, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else captured


def synthesize(
    blank: np.ndarray,
    template: Template,
    rng: np.random.Generator,
    *,
    questions: list[int] | None = None,
    apply_augmentation: bool = True,
    mark_style: MarkStyle | None = None,
    sheet_style: SheetStyle | None = None,
    augment_style: AugmentStyle | None = None,
) -> SyntheticSheet:
    """Produce one filled-in sheet together with what was drawn on it."""
    canonical = rectify(blank).bgr
    truth = choose_answers(template, rng, questions, sheet_style)
    marked = draw_marks(canonical, template, truth, rng, mark_style)
    image = augment(marked, rng, augment_style) if apply_augmentation else marked
    return SyntheticSheet(image=image, truth=truth)
