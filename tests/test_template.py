"""Grid inference must recover each layout exactly, with no hardcoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from omr.detect import BubbleCandidate
from omr.grid import Grid, GridConfig, GridInferenceError, _fit_row_lattice, infer_grid
from omr.imaging import load_image
from omr.template import build_template, load_template, save_template

from .conftest import LAYOUTS


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_infers_each_layout(assets: Path, layout: str) -> None:
    filename, questions, choices, rows_per_block = LAYOUTS[layout]
    build = build_template(load_image(assets / filename), layout)

    assert build.template.n_questions == questions
    assert build.template.n_choices == choices
    assert [block.n_rows for block in build.grid.blocks] == rows_per_block


def test_questions_are_numbered_column_major(assets: Path) -> None:
    """The 50-question sheet runs 1-17, 18-34, 35-50 down its three columns."""
    build = build_template(load_image(assets / LAYOUTS["kami50"][0]), "kami50")
    by_block: dict[int, list[int]] = {}
    for question in build.template.questions:
        by_block.setdefault(question.block, []).append(question.number)

    assert by_block[0] == list(range(1, 18))
    assert by_block[1] == list(range(18, 35))
    assert by_block[2] == list(range(35, 51))


def test_row_major_numbering_walks_across_blocks(assets: Path) -> None:
    build = build_template(
        load_image(assets / LAYOUTS["kami50"][0]), "kami50", numbering="row-major"
    )
    first_three = build.template.questions[:3]
    assert [q.block for q in first_three] == [0, 1, 2]
    assert [q.row for q in first_three] == [0, 0, 0]


def test_bubbles_form_a_regular_lattice(uex_bundle) -> None:
    """Positions are regenerated from a fit, so spacing must be near-perfect."""
    template = uex_bundle.template
    block_zero = [q for q in template.questions if q.block == 0]
    pitches = np.diff([q.bubbles[0].y for q in block_zero])
    assert np.std(pitches) < 1e-6

    spacings = np.diff([b.x for b in block_zero[0].bubbles])
    assert np.std(spacings) / np.mean(spacings) < 0.05


def test_template_round_trips_with_its_reference(tmp_path: Path, uex_bundle) -> None:
    path = save_template(uex_bundle, tmp_path / "uex.json")
    loaded = load_template(path)

    assert loaded.template.n_questions == uex_bundle.template.n_questions
    assert loaded.template.questions[0].bubbles[0].x == pytest.approx(
        uex_bundle.template.questions[0].bubbles[0].x
    )
    assert loaded.reference.shape == uex_bundle.reference.shape


def test_forcing_the_choice_count(assets: Path) -> None:
    build = build_template(
        load_image(assets / LAYOUTS["uex120"][0]), "uex120", n_choices=5, choice_labels="VWXYZ"
    )
    assert build.template.choices == list("VWXYZ")


def test_too_few_candidates_is_an_error() -> None:
    with pytest.raises(GridInferenceError):
        infer_grid([BubbleCandidate(0, 0, 10, 10)], 10, 10)


def test_row_lattice_survives_a_missing_row() -> None:
    """A gap in the observed rows must not distort the fitted pitch."""
    ys = [100.0, 140.0, 180.0, 260.0, 300.0]  # the row at 220 is missing
    y0, pitch = _fit_row_lattice(ys)
    assert pitch == pytest.approx(40.0, abs=0.5)
    assert y0 == pytest.approx(100.0, abs=0.5)


def _lattice_candidates(rows: int, cols: int, blocks: int) -> list[BubbleCandidate]:
    return [
        BubbleCandidate(cx=100 + block * 400 + col * 40, cy=100 + row * 30, w=20, h=20)
        for block in range(blocks)
        for row in range(rows)
        for col in range(cols)
    ]


def test_synthetic_lattice_is_recovered() -> None:
    grid: Grid = infer_grid(_lattice_candidates(12, 5, 3), 20, 20, GridConfig())
    assert grid.n_choices == 5
    assert [block.n_rows for block in grid.blocks] == [12, 12, 12]
    assert grid.n_questions == 36
