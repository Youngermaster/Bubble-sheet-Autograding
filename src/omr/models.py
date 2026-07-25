"""Data models shared across the OMR pipeline.

Everything the pipeline produces is a pydantic model so it can be serialised to
JSON for the CLI, the HTTP service and the web UI without any extra glue.

Geometry convention
-------------------
A *template* stores bubble positions in **normalised** coordinates (0..1) of the
canonical page frame. The canonical frame is the rectified page resampled to a
fixed size (see :mod:`omr.imaging`). Normalised coordinates keep templates
resolution independent and readable/editable by hand.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Template
# --------------------------------------------------------------------------- #


class Point(BaseModel):
    """A normalised (0..1) position inside the canonical page frame."""

    x: float
    y: float


class Question(BaseModel):
    """One question: a row of bubbles, one per answer choice."""

    number: int
    block: int = Field(description="Index of the column-block this question lives in")
    row: int = Field(description="Row index inside its block")
    bubbles: list[Point] = Field(description="One position per choice, in choice order")


class Template(BaseModel):
    """The frozen geometry of a sheet layout."""

    name: str
    canonical_width: int
    canonical_height: int
    choices: list[str] = Field(description="Choice labels, e.g. ['A','B','C','D','E']")
    radius_x: float = Field(description="Bubble radius along x, normalised")
    radius_y: float = Field(description="Bubble radius along y, normalised")
    questions: list[Question]
    source_image: str | None = None
    numbering: str = "column-major"
    reference_file: str | None = Field(
        default=None,
        description="Canonical reference page saved next to the template, used to register sheets",
    )

    @property
    def n_questions(self) -> int:
        return len(self.questions)

    @property
    def n_choices(self) -> int:
        return len(self.choices)

    def question(self, number: int) -> Question | None:
        for q in self.questions:
            if q.number == number:
                return q
        return None


# --------------------------------------------------------------------------- #
# Reading a sheet
# --------------------------------------------------------------------------- #


class MarkState(StrEnum):
    """What the reader saw in a question row, before any grading happens."""

    FILLED = "filled"
    BLANK = "blank"
    MULTI = "multi"


class BubbleReading(BaseModel):
    """Raw measurements for a single bubble."""

    choice: str
    dark_frac: float = Field(description="Fraction of the sampled disc that is ink")
    ink: float = Field(description="Mean darkness of the disc, 0..1")
    z: float = Field(description="Robust z-score of `ink` against the block baseline")
    filled: bool


class QuestionReading(BaseModel):
    """What the reader concluded for one question."""

    number: int
    state: MarkState
    marked: list[str] = Field(default_factory=list)
    confidence: float = Field(
        default=0.0,
        description="Separation between the winning bubble and the runner-up, 0..1",
    )
    bubbles: list[BubbleReading] = Field(default_factory=list)


class Alignment(BaseModel):
    """How an input image was mapped onto the canonical frame."""

    method: str = Field(description="homography | ecc | rectify-only")
    inliers: int = 0
    matches: int = 0
    page_detected: bool = False


class SheetReading(BaseModel):
    """The full result of reading one sheet, independent of any answer key."""

    source: str
    template: str
    alignment: Alignment
    questions: list[QuestionReading]

    def answers(self) -> dict[int, str]:
        """Questions with exactly one mark, as {question number: choice}."""
        return {q.number: q.marked[0] for q in self.questions if q.state is MarkState.FILLED}


# --------------------------------------------------------------------------- #
# Grading
# --------------------------------------------------------------------------- #


class AnswerKey(BaseModel):
    """The correct answers. Questions absent from `answers` are not graded."""

    name: str
    template: str
    answers: dict[int, str]
    source_image: str | None = None

    @property
    def n_questions(self) -> int:
        return len(self.answers)


class QuestionStatus(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    BLANK = "blank"
    MULTI = "multi"


class QuestionResult(BaseModel):
    number: int
    expected: str
    marked: list[str]
    status: QuestionStatus
    confidence: float
    points: float

    @property
    def flagged(self) -> bool:
        """Blank and multi-marked questions are surfaced for manual review."""
        return self.status in (QuestionStatus.BLANK, QuestionStatus.MULTI)


class SheetResult(BaseModel):
    """A graded student sheet."""

    source: str
    template: str
    alignment: Alignment
    questions: list[QuestionResult]
    total: int
    correct: int
    incorrect: int
    blank: int
    multi: int
    points: float
    max_points: float
    percentage: float

    @property
    def flagged(self) -> list[QuestionResult]:
        return [q for q in self.questions if q.flagged]
