#!/usr/bin/env python
"""Generate filled answer sheets with known ground truth.

Useful for exercising the grader without a stack of real scans::

    uv run python tools/synthesize.py \
        --sheet assets/bubble-answer-sheet-v3.png \
        --template templates/uex120.json \
        --questions 1-20 -n 25 -o data/generated/

Writes `<name>.jpg` per sheet plus a `truth.json` mapping each file to the
answers that were drawn on it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from omr.imaging import load_image
from omr.synth import synthesize
from omr.template import build_template, load_template


def parse_range(text: str | None) -> list[int] | None:
    """Parse `1-20` or `1,3,5` into a list of question numbers."""
    if not text:
        return None
    numbers: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            start, end = (int(value) for value in part.split("-", 1))
            numbers.extend(range(start, end + 1))
        elif part:
            numbers.append(int(part))
    return numbers


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sheet", required=True, type=Path, help="Blank sheet image")
    parser.add_argument(
        "--template", type=Path, help="Template JSON (inferred from the sheet if omitted)"
    )
    parser.add_argument("-n", "--count", type=int, default=10, help="How many sheets to generate")
    parser.add_argument("-o", "--output", type=Path, default=Path("data/generated"))
    parser.add_argument("--questions", help="Question range to answer, e.g. 1-20")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clean", action="store_true", help="Skip camera augmentation")
    args = parser.parse_args()

    blank = load_image(args.sheet)
    template = (
        load_template(args.template).template
        if args.template
        else build_template(blank, args.sheet.stem).template
    )

    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    questions = parse_range(args.questions)

    truth: dict[str, dict[int, list[str]]] = {}
    for index in range(args.count):
        sheet = synthesize(
            blank, template, rng, questions=questions, apply_augmentation=not args.clean
        )
        name = f"student_{index:03d}.jpg"
        cv2.imwrite(str(args.output / name), sheet.image)
        truth[name] = sheet.truth

    (args.output / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    print(f"wrote {args.count} sheets to {args.output}")


if __name__ == "__main__":
    main()
