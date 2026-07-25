"""Turning a cloud of detected bubbles into a question grid.

The pipeline is: cluster candidates into rows, split each row into groups of
answer choices, keep the groups whose size matches the sheet's modal number of
choices, cluster those groups into column-blocks, then **fit a lattice per
block and regenerate every bubble position from it**.

That last step is the important one. Detection always misses a handful of
bubbles (a ring that touched a row band, an anti-aliased outline that broke),
and a template with holes in it would silently drop questions. Fitting a
regular lattice and re-deriving all positions yields a complete, evenly spaced
grid even from imperfect detections.

Blocks are fitted independently rather than assuming every row spans the whole
page, because sheets do not fill their last column: the 50-question sheet is
17 + 17 + 16, so its bottom row has no third block.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detect import BubbleCandidate

DEFAULT_CHOICE_LABELS = "ABCDEFGHIJKLMNOP"


class GridInferenceError(RuntimeError):
    """Raised when no plausible answer grid can be found on a sheet."""


@dataclass
class Group:
    """A run of horizontally adjacent bubbles — a candidate question row."""

    bubbles: list[BubbleCandidate]

    @property
    def size(self) -> int:
        return len(self.bubbles)

    @property
    def cy(self) -> float:
        return float(np.mean([b.cy for b in self.bubbles]))

    @property
    def cx(self) -> float:
        return float(np.mean([b.cx for b in self.bubbles]))

    @property
    def width(self) -> float:
        return self.bubbles[-1].cx - self.bubbles[0].cx


@dataclass
class Block:
    """One column-block of questions, described by its fitted lattice."""

    index: int
    y0: float
    pitch: float
    n_rows: int
    xs: list[float] = field(default_factory=list)

    def row_y(self, row: int) -> float:
        return self.y0 + row * self.pitch


@dataclass
class Grid:
    blocks: list[Block]
    n_choices: int
    bubble_w: float
    bubble_h: float

    @property
    def n_questions(self) -> int:
        return sum(block.n_rows for block in self.blocks)


@dataclass
class GridConfig:
    row_tolerance: float = 0.6  # share of bubble height that still counts as one row
    group_gap_factor: float = 1.8  # x-gap multiple that separates two questions
    block_gap_factor: float = 0.5  # share of group width that separates two blocks
    row_snap_tolerance: float = 0.35  # share of row pitch a row may deviate by
    min_rows_per_block: int = 3


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #


def _cluster_rows(
    candidates: list[BubbleCandidate], tolerance: float
) -> list[list[BubbleCandidate]]:
    """Split candidates into horizontal bands, walking down the page."""
    rows: list[list[BubbleCandidate]] = []
    current: list[BubbleCandidate] = []
    reference = None
    for candidate in sorted(candidates, key=lambda c: c.cy):
        if reference is None or abs(candidate.cy - reference) <= tolerance:
            current.append(candidate)
            reference = float(np.mean([c.cy for c in current]))
        else:
            rows.append(current)
            current = [candidate]
            reference = candidate.cy
    if current:
        rows.append(current)
    return rows


def _split_groups(row: list[BubbleCandidate], gap_factor: float) -> list[Group]:
    """Split one row into groups wherever the horizontal gap widens."""
    ordered = sorted(row, key=lambda c: c.cx)
    if len(ordered) < 2:
        return [Group(ordered)] if ordered else []

    gaps = np.diff([c.cx for c in ordered])
    # The median gap is the spacing between two choices: even a row spanning
    # several blocks has far more within-question gaps than between-block ones.
    threshold = float(np.median(gaps)) * gap_factor

    groups: list[Group] = []
    current = [ordered[0]]
    for gap, candidate in zip(gaps, ordered[1:], strict=True):
        if gap > threshold:
            groups.append(Group(current))
            current = [candidate]
        else:
            current.append(candidate)
    groups.append(Group(current))
    return groups


def _cluster_blocks(groups: list[Group], gap_factor: float) -> list[list[Group]]:
    """Cluster same-size groups into column-blocks by their horizontal position."""
    ordered = sorted(groups, key=lambda g: g.cx)
    threshold = max(float(np.median([g.width for g in ordered])) * gap_factor, 1.0)

    blocks: list[list[Group]] = []
    current = [ordered[0]]
    for group in ordered[1:]:
        if group.cx - current[-1].cx > threshold:
            blocks.append(current)
            current = [group]
        else:
            current.append(group)
    blocks.append(current)
    return blocks


# --------------------------------------------------------------------------- #
# Lattice fitting
# --------------------------------------------------------------------------- #


def _fit_row_lattice(ys: list[float]) -> tuple[float, float]:
    """Least-squares fit of `y = y0 + row * pitch` over observed row positions."""
    values = np.sort(np.asarray(ys, dtype=float))
    if values.size == 1:
        return float(values[0]), 0.0

    diffs = np.diff(values)
    positive = diffs[diffs > 1e-6]
    pitch = float(np.median(positive)) if positive.size else 0.0
    if pitch <= 0:
        return float(values[0]), 0.0

    # Two passes: assign each row an index using a rough pitch, then refit both
    # offset and pitch so a missing row in the middle cannot bias the spacing.
    for _ in range(2):
        indices = np.round((values - values[0]) / pitch)
        slope, intercept = np.polyfit(indices, values, 1)
        pitch = float(slope)
        if pitch <= 0:
            return float(values[0]), 0.0
    return float(intercept), pitch


def _fit_block(index: int, groups: list[Group], config: GridConfig) -> Block | None:
    """Fit one column-block's lattice from its complete groups."""
    y0, pitch = _fit_row_lattice([g.cy for g in groups])
    if pitch <= 0:
        return None
    if len({round((g.cy - y0) / pitch) for g in groups}) < config.min_rows_per_block:
        return None

    # Column positions are shared down the block, so the median across rows is a
    # far better estimate than any single row.
    xs = [
        float(np.median([g.bubbles[slot].cx for g in groups]))
        for slot in range(len(groups[0].bubbles))
    ]
    return Block(index=index, y0=y0, pitch=pitch, n_rows=1, xs=xs)


def _row_index(block: Block, y: float, config: GridConfig) -> int | None:
    """Snap a y position to a block row, or None if it does not sit on the lattice."""
    row = round((y - block.y0) / block.pitch)
    if abs(y - block.row_y(row)) > config.row_snap_tolerance * block.pitch:
        return None
    return int(row)


def _aligned_rows(
    block: Block, groups: list[Group], bubble_w: float, config: GridConfig
) -> set[int]:
    """Rows of `block` that at least two bubbles of some group land on."""
    tolerance = max(bubble_w * 0.6, 1.0)
    rows: set[int] = set()
    for group in groups:
        aligned = sum(1 for b in group.bubbles if min(abs(b.cx - x) for x in block.xs) <= tolerance)
        if aligned < 2:
            continue
        row = _row_index(block, group.cy, config)
        if row is not None:
            rows.add(row)
    return rows


def _set_extent(
    block: Block,
    reference: list[Group],
    groups: list[Group],
    bubble_w: float,
    config: GridConfig,
) -> None:
    """Grow the block to cover rows whose group was incomplete.

    The lattice is fitted from complete groups only, but its *extent* must
    consider incomplete ones too: when detection misses a bubble in the very
    first or last row of a block, fitting alone would silently truncate the
    block and drop a real question.

    Growth is strictly contiguous. A stray blob elsewhere on the page can land
    on the block's columns by coincidence — a bubble in the ID grid above the
    answers, say — and an unconstrained extent would swallow every empty row in
    between.
    """
    complete = _aligned_rows(block, reference, bubble_w, config)
    if not complete:
        return
    candidates = _aligned_rows(block, groups, bubble_w, config)

    first, last = min(complete), max(complete)
    while first - 1 in candidates:
        first -= 1
    while last + 1 in candidates:
        last += 1

    block.y0 = block.row_y(first)
    block.n_rows = last - first + 1


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def infer_grid(
    candidates: list[BubbleCandidate],
    bubble_w: float,
    bubble_h: float,
    config: GridConfig | None = None,
    n_choices: int | None = None,
) -> Grid:
    """Infer the answer grid from detected bubble candidates.

    `n_choices` forces the number of answer choices per question; by default it
    is the modal group size, which is correct whenever answer rows outnumber
    every other repeated structure on the sheet.
    """
    config = config or GridConfig()
    if len(candidates) < 4:
        raise GridInferenceError(f"Too few bubble candidates to infer a grid: {len(candidates)}")

    rows = _cluster_rows(candidates, config.row_tolerance * bubble_h)
    groups = [g for row in rows for g in _split_groups(row, config.group_gap_factor)]
    if not groups:
        raise GridInferenceError("No bubble groups found")

    sizes = np.array([g.size for g in groups])
    if n_choices is None:
        counts = np.bincount(sizes)
        n_choices = int(np.argmax(counts))
    if n_choices < 2:
        raise GridInferenceError(f"Inferred an implausible number of choices: {n_choices}")

    # Only perfectly sized groups drive the fit; incomplete rows are recovered
    # afterwards from the lattice itself.
    reference = [g for g in groups if g.size == n_choices]
    if not reference:
        raise GridInferenceError(f"No groups with the expected {n_choices} choices")

    blocks: list[Block] = []
    for index, block_groups in enumerate(_cluster_blocks(reference, config.block_gap_factor)):
        block = _fit_block(index, block_groups, config)
        if block is not None:
            _set_extent(block, block_groups, groups, bubble_w, config)
            blocks.append(block)
    if not blocks:
        raise GridInferenceError("No column-block produced a usable lattice")

    blocks.sort(key=lambda b: b.xs[0])
    for position, block in enumerate(blocks):
        block.index = position
    return Grid(blocks=blocks, n_choices=n_choices, bubble_w=bubble_w, bubble_h=bubble_h)


def number_questions(grid: Grid, numbering: str, start: int) -> list[tuple[int, int, int]]:
    """Assign question numbers, returning (number, block index, row index) triples.

    Every sheet in `assets/` numbers questions **column-major** — 1..30 down the
    first block, 31..60 down the second — which is why that is the default.
    """
    if numbering == "column-major":
        order = [(block.index, row) for block in grid.blocks for row in range(block.n_rows)]
    elif numbering == "row-major":
        max_rows = max(block.n_rows for block in grid.blocks)
        order = [
            (block.index, row)
            for row in range(max_rows)
            for block in grid.blocks
            if row < block.n_rows
        ]
    else:
        raise ValueError(f"Unknown numbering scheme: {numbering}")
    return [(start + i, block, row) for i, (block, row) in enumerate(order)]
