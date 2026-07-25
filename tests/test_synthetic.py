"""Accuracy against generated sheets, where the ground truth is known exactly.

These are the only tests that cover photographed input: perspective, rotation,
blur, uneven lighting, sensor noise and JPEG artifacts, on all three layouts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from omr.grade import extract_key, grade_reading, read_image
from omr.imaging import load_image
from omr.models import MarkState
from omr.synth import SheetStyle, synthesize
from omr.template import build_template

from .conftest import LAYOUTS

SHEETS_PER_LAYOUT = 4


def _score_sheets(
    blank_path: Path, layout: str, augment: bool, seed: int, n_questions: int = 24
) -> tuple[int, int]:
    """Return (mistakes, questions) over a few generated sheets."""
    blank = load_image(blank_path)
    bundle = build_template(blank, layout).bundle
    questions = [q.number for q in bundle.template.questions][:n_questions]

    rng = np.random.default_rng(seed)
    mistakes = total = 0
    for index in range(SHEETS_PER_LAYOUT):
        sheet = synthesize(
            blank, bundle.template, rng, questions=questions, apply_augmentation=augment
        )
        reading = read_image(sheet.image, bundle, f"{layout}-{index}").reading
        got = {q.number: sorted(q.marked) for q in reading.questions}
        for number in questions:
            total += 1
            if got[number] != sorted(sheet.truth[number]):
                mistakes += 1
    return mistakes, total


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_clean_sheets_are_read_perfectly(assets: Path, layout: str) -> None:
    mistakes, total = _score_sheets(assets / LAYOUTS[layout][0], layout, augment=False, seed=1)
    assert mistakes == 0, f"{mistakes}/{total} questions misread on clean {layout} sheets"


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_photographed_sheets_stay_accurate(assets: Path, layout: str) -> None:
    mistakes, total = _score_sheets(assets / LAYOUTS[layout][0], layout, augment=True, seed=2)
    assert mistakes / total <= 0.03, f"{mistakes}/{total} questions misread on {layout} photos"


def test_blank_and_multi_marks_are_detected(assets: Path) -> None:
    """A sheet generated with heavy misbehaviour should surface both states."""
    blank = load_image(assets / LAYOUTS["uex120"][0])
    bundle = build_template(blank, "uex120").bundle
    questions = [q.number for q in bundle.template.questions][:30]

    rng = np.random.default_rng(7)
    sheet = synthesize(
        blank,
        bundle.template,
        rng,
        questions=questions,
        apply_augmentation=False,
        sheet_style=SheetStyle(blank_rate=0.2, multi_rate=0.2),
    )
    reading = read_image(sheet.image, bundle, "misbehaving").reading
    by_number = {q.number: q for q in reading.questions}

    expected_blank = {q for q in questions if len(sheet.truth[q]) == 0}
    expected_multi = {q for q in questions if len(sheet.truth[q]) > 1}
    assert expected_blank and expected_multi  # the generator actually produced both

    got_blank = {q for q in questions if by_number[q].state is MarkState.BLANK}
    got_multi = {q for q in questions if by_number[q].state is MarkState.MULTI}
    assert got_blank == expected_blank
    assert got_multi == expected_multi


def test_grading_a_synthetic_class(assets: Path) -> None:
    """A generated key plus generated students, graded the way the CLI does it."""
    blank = load_image(assets / LAYOUTS["uex120"][0])
    bundle = build_template(blank, "uex120").bundle
    questions = [q.number for q in bundle.template.questions][:20]

    rng = np.random.default_rng(11)
    key_sheet = synthesize(
        blank,
        bundle.template,
        rng,
        questions=questions,
        apply_augmentation=False,
        sheet_style=SheetStyle(blank_rate=0.0, multi_rate=0.0),
    )
    key = extract_key(read_image(key_sheet.image, bundle, "key").reading, "synthetic-key")
    assert key.answers == key_sheet.answers

    for index in range(3):
        student = synthesize(blank, bundle.template, rng, questions=questions)
        result = grade_reading(read_image(student.image, bundle, f"s{index}").reading, key)

        expected_correct = sum(
            1 for q in questions if student.answers.get(q) == key.answers.get(q)
        )
        assert result.total == len(questions)
        assert result.correct == expected_correct
