"""Reading a sheet end to end, and grading it against an answer key.

The professor's key goes through exactly the same reader as every student
sheet, so a mark is interpreted identically on both sides.

Questions the key leaves blank are not part of the exam. That is what lets a
professor answer the first ten rows of a 120-question form and get a
ten-question exam without configuring anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .align import AlignConfig, register
from .models import (
    AnswerKey,
    MarkState,
    QuestionResult,
    QuestionStatus,
    SheetReading,
    SheetResult,
)
from .score import ScoringConfig, read_sheet
from .template import TemplateBundle


@dataclass
class GradingPolicy:
    """How each outcome converts into points.

    Blank and multi-marked questions score zero and are flagged for review
    rather than being guessed at.
    """

    points_correct: float = 1.0
    points_incorrect: float = 0.0
    points_blank: float = 0.0
    points_multi: float = 0.0


@dataclass
class ReadResult:
    """A sheet reading plus the registered image it was measured on."""

    reading: SheetReading
    registered: np.ndarray  # BGR, in the template's canonical frame


def read_image(
    image: np.ndarray,
    bundle: TemplateBundle,
    source: str = "<memory>",
    scoring: ScoringConfig | None = None,
    alignment: AlignConfig | None = None,
) -> ReadResult:
    """Register `image` onto the template and read every question on it."""
    registration = register(image, bundle.reference, alignment)
    questions = read_sheet(registration.gray, bundle.template, scoring)
    reading = SheetReading(
        source=source,
        template=bundle.template.name,
        alignment=registration.alignment,
        questions=questions,
    )
    return ReadResult(reading=reading, registered=registration.bgr)


def read_file(
    path: str | Path,
    bundle: TemplateBundle,
    scoring: ScoringConfig | None = None,
    alignment: AlignConfig | None = None,
) -> ReadResult:
    from .imaging import load_image

    return read_image(load_image(path), bundle, str(path), scoring, alignment)


def extract_key(reading: SheetReading, name: str, source_image: str | None = None) -> AnswerKey:
    """Build an answer key from a reading of the professor's sheet.

    Multi-marked questions are left out: an ambiguous key entry would silently
    mis-grade every student, so it is better to have the question excluded and
    visible in the flagged list than wrong.
    """
    return AnswerKey(
        name=name,
        template=reading.template,
        answers=reading.answers(),
        source_image=source_image,
    )


def grade_reading(
    reading: SheetReading,
    key: AnswerKey,
    policy: GradingPolicy | None = None,
) -> SheetResult:
    """Compare a student's reading against the key."""
    policy = policy or GradingPolicy()
    by_number = {q.number: q for q in reading.questions}

    results: list[QuestionResult] = []
    for number, expected in sorted(key.answers.items()):
        question = by_number.get(number)
        if question is None:
            # The sheet has no such question — treat it as unanswered rather
            # than dropping it, so the total always matches the key.
            results.append(
                QuestionResult(
                    number=number,
                    expected=expected,
                    marked=[],
                    status=QuestionStatus.BLANK,
                    confidence=0.0,
                    points=policy.points_blank,
                )
            )
            continue

        if question.state is MarkState.BLANK:
            status, points = QuestionStatus.BLANK, policy.points_blank
        elif question.state is MarkState.MULTI:
            status, points = QuestionStatus.MULTI, policy.points_multi
        elif question.marked[0] == expected:
            status, points = QuestionStatus.CORRECT, policy.points_correct
        else:
            status, points = QuestionStatus.INCORRECT, policy.points_incorrect

        results.append(
            QuestionResult(
                number=number,
                expected=expected,
                marked=list(question.marked),
                status=status,
                confidence=question.confidence,
                points=points,
            )
        )

    counts = {status: 0 for status in QuestionStatus}
    for result in results:
        counts[result.status] += 1

    points = sum(r.points for r in results)
    max_points = len(results) * policy.points_correct
    return SheetResult(
        source=reading.source,
        template=reading.template,
        alignment=reading.alignment,
        questions=results,
        total=len(results),
        correct=counts[QuestionStatus.CORRECT],
        incorrect=counts[QuestionStatus.INCORRECT],
        blank=counts[QuestionStatus.BLANK],
        multi=counts[QuestionStatus.MULTI],
        points=points,
        max_points=max_points,
        percentage=(points / max_points * 100) if max_points else 0.0,
    )
