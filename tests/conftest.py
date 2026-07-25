from __future__ import annotations

from pathlib import Path

import pytest

from omr.imaging import load_image
from omr.template import TemplateBundle, build_template

ASSETS = Path(__file__).resolve().parents[1] / "assets"

# name -> (file, expected questions, expected choices, expected rows per block)
LAYOUTS = {
    "uex120": ("bubble-answer-sheet-v3.png", 120, 5, [30, 30, 30, 30]),
    "vandevall100": ("bubble-answer-sheet-v2.jpg", 100, 4, [25, 25, 25, 25]),
    "kami50": ("bubble-answer-sheet.png", 50, 4, [17, 17, 16]),
}


@pytest.fixture(scope="session")
def assets() -> Path:
    return ASSETS


@pytest.fixture(scope="session")
def key_image(assets: Path) -> Path:
    """The professor's sheet: a UEX form with questions 1-10 answered."""
    return assets / "bubble-answer-sheet-v3-2.png"


@pytest.fixture(scope="session")
def student_image(assets: Path) -> Path:
    return assets / "bubble-answer-sheet-v3-3.png"


@pytest.fixture(scope="session")
def uex_bundle(key_image: Path) -> TemplateBundle:
    """Template inferred from the key image — the zero-config path."""
    return build_template(load_image(key_image), "uex120").bundle
