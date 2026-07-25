"""Building, persisting and visualising sheet templates."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .detect import DetectionConfig, DetectionResult, detect_bubbles
from .grid import DEFAULT_CHOICE_LABELS, Grid, GridConfig, infer_grid, number_questions
from .models import Point, Question, Template
from .page import RectifiedPage, rectify


@dataclass
class TemplateBundle:
    """A template together with the page it was built from.

    Registration needs something to match against, so the canonical reference
    page travels with the geometry rather than being re-derived.
    """

    template: Template
    reference: np.ndarray  # canonical-frame grayscale


@dataclass
class TemplateBuild:
    """A built template plus the intermediates, kept for debugging."""

    template: Template
    page: RectifiedPage
    detection: DetectionResult
    grid: Grid

    @property
    def bundle(self) -> TemplateBundle:
        return TemplateBundle(template=self.template, reference=self.page.gray)


def build_template(
    image: np.ndarray,
    name: str,
    *,
    numbering: str = "column-major",
    start_number: int = 1,
    n_choices: int | None = None,
    choice_labels: str | None = None,
    source_image: str | None = None,
    detection_config: DetectionConfig | None = None,
    grid_config: GridConfig | None = None,
) -> TemplateBuild:
    """Discover the bubble grid of a sheet and freeze it as a template."""
    page = rectify(image)
    detection = detect_bubbles(page.gray, detection_config)
    grid = infer_grid(
        detection.candidates,
        detection.modal_w,
        detection.modal_h,
        config=grid_config,
        n_choices=n_choices,
    )

    width, height = page.size
    labels = list(choice_labels or DEFAULT_CHOICE_LABELS[: grid.n_choices])
    if len(labels) != grid.n_choices:
        raise ValueError(
            f"Got {len(labels)} choice labels for a sheet with {grid.n_choices} choices"
        )

    blocks = {block.index: block for block in grid.blocks}
    questions = [
        Question(
            number=number,
            block=block_index,
            row=row,
            bubbles=[
                Point(x=x / width, y=blocks[block_index].row_y(row) / height)
                for x in blocks[block_index].xs
            ],
        )
        for number, block_index, row in number_questions(grid, numbering, start_number)
    ]

    template = Template(
        name=name,
        canonical_width=width,
        canonical_height=height,
        choices=labels,
        radius_x=grid.bubble_w / 2 / width,
        radius_y=grid.bubble_h / 2 / height,
        questions=questions,
        source_image=source_image,
        numbering=numbering,
    )
    return TemplateBuild(template=template, page=page, detection=detection, grid=grid)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #


def _reference_path(path: Path) -> Path:
    return path.with_suffix(".reference.png")


def save_template(bundle: TemplateBundle, path: str | Path) -> Path:
    """Write the template JSON plus the reference page it registers against."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    reference = _reference_path(out)
    cv2.imwrite(str(reference), bundle.reference)

    template = bundle.template.model_copy(update={"reference_file": reference.name})
    out.write_text(template.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out


def load_template(path: str | Path) -> TemplateBundle:
    """Load a template and its reference page."""
    source = Path(path)
    template = Template.model_validate(json.loads(source.read_text(encoding="utf-8")))

    reference_path = source.parent / (template.reference_file or _reference_path(source).name)
    reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
    if reference is None:
        raise FileNotFoundError(
            f"Template {source} has no reference page at {reference_path}; "
            "rebuild it with `omr template build`"
        )
    return TemplateBundle(template=template, reference=reference)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #


def bubble_centers(template: Template, size: tuple[int, int]) -> np.ndarray:
    """Bubble centres in pixels for a frame of `size`, shaped (questions, choices, 2)."""
    width, height = size
    return np.array(
        [[[b.x * width, b.y * height] for b in q.bubbles] for q in template.questions],
        dtype=np.float32,
    )


def bubble_radii(template: Template, size: tuple[int, int]) -> tuple[float, float]:
    width, height = size
    return template.radius_x * width, template.radius_y * height


# --------------------------------------------------------------------------- #
# Debug overlay
# --------------------------------------------------------------------------- #


def render_template_overlay(build: TemplateBuild) -> np.ndarray:
    """Draw the inferred grid over the sheet so a bad inference is obvious."""
    canvas = build.page.bgr.copy()
    template = build.template
    size = build.page.size
    centers = bubble_centers(template, size)
    rx, ry = bubble_radii(template, size)

    for question, row in zip(template.questions, centers, strict=True):
        for center in row:
            cv2.ellipse(
                canvas,
                (int(round(center[0])), int(round(center[1]))),
                (max(1, int(round(rx))), max(1, int(round(ry)))),
                0,
                0,
                360,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        label_x = int(round(row[0][0] - rx - 6))
        label_y = int(round(row[0][1] + ry * 0.6))
        cv2.putText(
            canvas,
            str(question.number),
            (max(2, label_x - 26), label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 0, 0),
            1,
            cv2.LINE_AA,
        )

    summary = (
        f"{template.name}: {template.n_questions} questions x "
        f"{template.n_choices} choices, {len(build.grid.blocks)} blocks"
    )
    cv2.putText(
        canvas, summary, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 0), 2, cv2.LINE_AA
    )
    return canvas
