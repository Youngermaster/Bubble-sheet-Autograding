"""The mark/blank/multi decision, and the pixel measurement behind it."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from omr.models import BubbleReading, MarkState
from omr.score import PixelScorer, ScoringConfig, _decide, _robust_z


def reading(choice: str, dark_frac: float, z: float = 10.0, filled: bool | None = None):
    config = ScoringConfig()
    if filled is None:
        filled = dark_frac >= config.strong_dark_frac or (
            dark_frac >= config.min_dark_frac and z >= config.min_z
        )
    return BubbleReading(choice=choice, dark_frac=dark_frac, ink=dark_frac, z=z, filled=filled)


def test_single_clear_mark() -> None:
    state, marked, confidence = _decide(
        [reading("A", 0.95), reading("B", 0.18), reading("C", 0.20)], ScoringConfig()
    )
    assert state is MarkState.FILLED
    assert marked == ["A"]
    assert confidence > 0.5


def test_nothing_marked_is_blank() -> None:
    state, marked, _ = _decide(
        [reading("A", 0.20), reading("B", 0.22), reading("C", 0.19)], ScoringConfig()
    )
    assert state is MarkState.BLANK
    assert marked == []


def test_two_strong_marks_are_multi() -> None:
    state, marked, _ = _decide(
        [reading("A", 0.93), reading("B", 0.91), reading("C", 0.20)], ScoringConfig()
    )
    assert state is MarkState.MULTI
    assert sorted(marked) == ["A", "B"]


def test_a_smudge_next_to_a_real_mark_is_not_multi() -> None:
    """A faint second mark well below the winner should not invalidate the answer."""
    state, marked, _ = _decide(
        [reading("A", 0.98), reading("B", 0.60, z=4.0), reading("C", 0.15)], ScoringConfig()
    )
    assert state is MarkState.FILLED
    assert marked == ["A"]


def test_a_dark_bubble_without_block_support_stays_blank() -> None:
    """Above the coverage bar but not an outlier for its block: not a mark."""
    state, _, _ = _decide(
        [reading("A", 0.60, z=0.4), reading("B", 0.58, z=0.2)], ScoringConfig()
    )
    assert state is MarkState.BLANK


def test_robust_z_flags_the_outlier() -> None:
    values = np.array([0.2, 0.21, 0.19, 0.2, 0.22, 0.9])
    z = _robust_z(values)
    assert z[-1] > 5
    assert np.all(np.abs(z[:-1]) < 3)


def test_robust_z_of_a_flat_block_is_finite() -> None:
    assert np.all(np.isfinite(_robust_z(np.full(8, 0.3))))


def _bubble_image(fill: int | None, background: int = 255) -> np.ndarray:
    """A 60x60 patch holding one bubble, optionally filled."""
    image = np.full((60, 60), background, dtype=np.uint8)
    cv2.circle(image, (30, 30), 12, 60, 2)  # the printed ring
    cv2.putText(image, "A", (25, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.3, 60, 1)
    if fill is not None:
        cv2.circle(image, (30, 30), 11, fill, -1)
    return image


@pytest.mark.parametrize("background", [255, 205])  # white paper and a grey row band
def test_filled_and_empty_bubbles_separate_cleanly(background: int) -> None:
    scorer = PixelScorer(ScoringConfig())
    center = np.array([30.0, 30.0])

    empty_dark, _ = scorer.measure(_bubble_image(None, background), center, 12, 12)
    filled_dark, _ = scorer.measure(_bubble_image(30, background), center, 12, 12)

    assert empty_dark < ScoringConfig().min_dark_frac
    assert filled_dark > ScoringConfig().strong_dark_frac


def test_a_light_pencil_mark_still_reads_as_filled() -> None:
    scorer = PixelScorer(ScoringConfig())
    dark_frac, _ = scorer.measure(_bubble_image(120), np.array([30.0, 30.0]), 12, 12)
    assert dark_frac > ScoringConfig().min_dark_frac


def test_measuring_outside_the_frame_is_safe() -> None:
    scorer = PixelScorer(ScoringConfig())
    assert scorer.measure(_bubble_image(None), np.array([500.0, 500.0]), 12, 12) == (0.0, 0.0)
