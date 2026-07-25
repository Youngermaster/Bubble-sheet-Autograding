"""The HTTP surface the web UI (and later a mobile app) talks to."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from omr.service import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def _upload(path: Path) -> tuple[str, bytes, str]:
    return (path.name, path.read_bytes(), "image/png")


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_template_endpoint_returns_grid_and_overlay(client: TestClient, assets: Path) -> None:
    response = client.post(
        "/template", files={"sheet": _upload(assets / "bubble-answer-sheet-v3.png")}
    )
    assert response.status_code == 200

    payload = response.json()
    assert len(payload["template"]["questions"]) == 120
    assert payload["template"]["choices"] == list("ABCDE")
    assert payload["overlay"].startswith("data:image/png;base64,")


def test_grade_endpoint(client: TestClient, key_image: Path, student_image: Path) -> None:
    response = client.post(
        "/grade",
        files=[("key", _upload(key_image)), ("students", _upload(student_image))],
    )
    assert response.status_code == 200

    payload = response.json()
    assert payload["key"]["answers"] == {str(i): c for i, c in enumerate("ABCDEABCDE", start=1)}

    result = payload["results"][0]
    assert result["source"] == student_image.name
    assert result["correct"] == 2
    assert result["percentage"] == pytest.approx(20.0)
    assert payload["overlays"][student_image.name].startswith("data:image/png;base64,")


def test_points_per_question_is_honoured(
    client: TestClient, key_image: Path, student_image: Path
) -> None:
    response = client.post(
        "/grade?points=5",
        files=[("key", _upload(key_image)), ("students", _upload(student_image))],
    )
    result = response.json()["results"][0]
    assert result["max_points"] == 50
    assert result["points"] == 10


def test_a_key_with_no_marks_is_rejected(
    client: TestClient, assets: Path, student_image: Path
) -> None:
    """A blank sheet as the key is a user mistake, not a 500."""
    response = client.post(
        "/grade",
        files=[
            ("key", _upload(assets / "bubble-answer-sheet-v3.png")),
            ("students", _upload(student_image)),
        ],
    )
    assert response.status_code == 422
    assert "No answers" in response.json()["detail"]


def test_a_non_image_upload_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/template", files={"sheet": ("notes.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 400
