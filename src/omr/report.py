"""Human- and machine-readable output: annotated sheets, JSON and CSV."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from .models import QuestionStatus, SheetReading, SheetResult, Template
from .template import bubble_centers, bubble_radii

# BGR. Chosen so the meaning survives a black-and-white printout too: correct is
# a filled-in ring, everything needing attention is a heavier mark.
COLOR_CORRECT = (60, 170, 60)
COLOR_INCORRECT = (60, 60, 220)
COLOR_EXPECTED = (60, 170, 60)
COLOR_BLANK = (40, 190, 220)
COLOR_MULTI = (30, 120, 250)

_STATUS_COLORS = {
    QuestionStatus.CORRECT: COLOR_CORRECT,
    QuestionStatus.INCORRECT: COLOR_INCORRECT,
    QuestionStatus.BLANK: COLOR_BLANK,
    QuestionStatus.MULTI: COLOR_MULTI,
}


def _ellipse(canvas, center, rx: float, ry: float, color, thickness: int) -> None:
    cv2.ellipse(
        canvas,
        (int(round(float(center[0]))), int(round(float(center[1])))),
        (max(2, int(round(rx))), max(2, int(round(ry)))),
        0,
        0,
        360,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _banner(canvas: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    """Prepend a caption strip so the score is readable without the JSON."""
    pad = 12
    line_height = 34
    strip = np.full(
        (line_height * len(lines) + pad * 2, canvas.shape[1], 3), 255, dtype=np.uint8
    )
    for index, (text, color) in enumerate(lines):
        cv2.putText(
            strip,
            text,
            (pad, pad + line_height * index + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2,
            cv2.LINE_AA,
        )
    return np.vstack([strip, canvas])


def annotate_result(
    registered: np.ndarray, template: Template, result: SheetResult
) -> np.ndarray:
    """Draw the grading outcome over the registered sheet.

    Green ring = the student's correct answer. Red ring = what they marked when
    it was wrong, with a thin green ring on the answer that was expected.
    Amber = left blank, orange = more than one mark.
    """
    canvas = registered.copy()
    height, width = canvas.shape[:2]
    centers = bubble_centers(template, (width, height))
    rx, ry = bubble_radii(template, (width, height))
    index_of = {q.number: i for i, q in enumerate(template.questions)}
    choice_index = {choice: i for i, choice in enumerate(template.choices)}

    for question in result.questions:
        row = index_of.get(question.number)
        if row is None:
            continue
        color = _STATUS_COLORS[question.status]

        for choice in question.marked:
            if choice in choice_index:
                _ellipse(canvas, centers[row][choice_index[choice]], rx * 1.35, ry * 1.35, color, 2)

        if question.status is not QuestionStatus.CORRECT and question.expected in choice_index:
            _ellipse(
                canvas,
                centers[row][choice_index[question.expected]],
                rx * 1.7,
                ry * 1.7,
                COLOR_EXPECTED,
                1,
            )
        if question.status is QuestionStatus.BLANK:
            _ellipse(canvas, centers[row][0], rx * 1.35, ry * 1.35, COLOR_BLANK, 2)

    flagged = len(result.flagged)
    return _banner(
        canvas,
        [
            (
                f"{Path(result.source).name}  —  {result.percentage:.1f}%  "
                f"({result.correct}/{result.total})",
                (30, 30, 30),
            ),
            (
                f"correct {result.correct}   incorrect {result.incorrect}   "
                f"blank {result.blank}   multi {result.multi}"
                + (f"   flagged for review: {flagged}" if flagged else ""),
                (90, 90, 90),
            ),
        ],
    )


def annotate_reading(
    registered: np.ndarray, template: Template, reading: SheetReading
) -> np.ndarray:
    """Draw what was read from a sheet, with no key involved (used for keys)."""
    canvas = registered.copy()
    height, width = canvas.shape[:2]
    centers = bubble_centers(template, (width, height))
    rx, ry = bubble_radii(template, (width, height))
    choice_index = {choice: i for i, choice in enumerate(template.choices)}

    for row, question in enumerate(reading.questions):
        color = COLOR_MULTI if len(question.marked) > 1 else COLOR_CORRECT
        for choice in question.marked:
            if choice in choice_index:
                _ellipse(canvas, centers[row][choice_index[choice]], rx * 1.35, ry * 1.35, color, 2)

    answered = sum(1 for q in reading.questions if q.marked)
    return _banner(
        canvas,
        [(f"{Path(reading.source).name}  —  {answered} answered", (30, 30, 30))],
    )


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #


def write_json(model, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out


CSV_COLUMNS = [
    "sheet",
    "percentage",
    "points",
    "max_points",
    "correct",
    "incorrect",
    "blank",
    "multi",
    "flagged_questions",
    "alignment",
]


def write_csv(results: list[SheetResult], path: str | Path) -> Path:
    """One row per graded sheet, with the questions needing review spelled out."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "sheet": Path(result.source).name,
                    "percentage": f"{result.percentage:.2f}",
                    "points": f"{result.points:g}",
                    "max_points": f"{result.max_points:g}",
                    "correct": result.correct,
                    "incorrect": result.incorrect,
                    "blank": result.blank,
                    "multi": result.multi,
                    "flagged_questions": " ".join(str(q.number) for q in result.flagged),
                    "alignment": result.alignment.method,
                }
            )
    return out
