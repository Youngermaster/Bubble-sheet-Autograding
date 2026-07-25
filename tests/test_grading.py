"""End-to-end grading on the real sheets in `assets/`.

The expected answers below were read off the images by hand: the key sheet
(v3-2) is answered A-E twice down the diagonal, and the student sheet (v3-3)
matches it on questions 2 and 5 only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omr.grade import GradingPolicy, extract_key, grade_reading, read_file
from omr.models import MarkState, QuestionStatus
from omr.report import annotate_result, write_csv

KEY_ANSWERS = {1: "A", 2: "B", 3: "C", 4: "D", 5: "E", 6: "A", 7: "B", 8: "C", 9: "D", 10: "E"}
STUDENT_ANSWERS = {1: "C", 2: "B", 3: "D", 4: "E", 5: "E", 6: "B", 7: "C", 8: "A", 9: "E", 10: "A"}


@pytest.fixture(scope="module")
def key(uex_bundle, key_image: Path):
    return extract_key(read_file(key_image, uex_bundle).reading, "exam1", str(key_image))


def test_key_sheet_reads_exactly_the_marked_answers(key) -> None:
    assert key.answers == KEY_ANSWERS


def test_blank_sheet_has_no_false_positives(uex_bundle, assets: Path) -> None:
    """600 empty bubbles must yield 600 empty bubbles."""
    reading = read_file(assets / "bubble-answer-sheet-v3.png", uex_bundle).reading
    assert all(q.state is MarkState.BLANK for q in reading.questions)


def test_student_sheet_reads_correctly(uex_bundle, student_image: Path) -> None:
    reading = read_file(student_image, uex_bundle).reading
    answered = {q.number: q.marked[0] for q in reading.questions if q.marked}
    assert answered == STUDENT_ANSWERS


def test_grading_scores_the_student(uex_bundle, student_image: Path, key) -> None:
    result = grade_reading(read_file(student_image, uex_bundle).reading, key)

    assert result.total == 10
    assert result.correct == 2
    assert result.incorrect == 8
    assert result.blank == 0 and result.multi == 0
    assert result.percentage == pytest.approx(20.0)

    correct = {q.number for q in result.questions if q.status is QuestionStatus.CORRECT}
    assert correct == {2, 5}


def test_key_defines_the_exam(uex_bundle, student_image: Path, key) -> None:
    """The form has 120 questions; a 10-question key grades 10 questions."""
    assert uex_bundle.template.n_questions == 120
    assert grade_reading(read_file(student_image, uex_bundle).reading, key).total == 10


def test_the_key_sheet_scores_full_marks_against_itself(uex_bundle, key_image: Path, key) -> None:
    result = grade_reading(read_file(key_image, uex_bundle).reading, key)
    assert result.percentage == pytest.approx(100.0)


def test_blank_answers_score_zero_and_are_flagged(uex_bundle, assets: Path, key) -> None:
    result = grade_reading(
        read_file(assets / "bubble-answer-sheet-v3.png", uex_bundle).reading, key
    )
    assert result.blank == 10
    assert result.points == 0
    assert [q.number for q in result.flagged] == list(range(1, 11))


def test_points_per_question_is_configurable(uex_bundle, student_image: Path, key) -> None:
    result = grade_reading(
        read_file(student_image, uex_bundle).reading, key, GradingPolicy(points_correct=5.0)
    )
    assert result.max_points == 50
    assert result.points == 10
    assert result.percentage == pytest.approx(20.0)


def test_annotated_overlay_and_csv_are_produced(
    uex_bundle, student_image: Path, key, tmp_path: Path
) -> None:
    read = read_file(student_image, uex_bundle)
    result = grade_reading(read.reading, key)

    overlay = annotate_result(read.registered, uex_bundle.template, result)
    assert overlay.shape[0] > read.registered.shape[0]  # the score banner was added

    csv_path = write_csv([result], tmp_path / "results.csv")
    body = csv_path.read_text(encoding="utf-8")
    assert "percentage" in body and "20.00" in body
