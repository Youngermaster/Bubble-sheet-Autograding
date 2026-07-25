"""HTTP API around the grading pipeline.

Exists so clients that should not carry a computer-vision stack — the web UI
here, and a React Native/Expo app later — can grade by uploading images.
Annotated sheets come back as data URLs so a client can render them directly.
"""

from __future__ import annotations

import base64

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from omr.grade import GradingPolicy, extract_key, grade_reading, read_image
from omr.grid import GridInferenceError
from omr.imaging import decode_image, encode_png
from omr.models import AnswerKey, SheetResult, Template
from omr.report import annotate_reading, annotate_result
from omr.template import TemplateBundle, build_template, render_template_overlay

app = FastAPI(
    title="Bubble Sheet Autograding",
    version="0.1.0",
    description="Upload a professor's answered sheet and student sheets; get grades back.",
)

# The UI is served separately during development (Vite on :5173).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _data_url(image) -> str:
    return "data:image/png;base64," + base64.b64encode(encode_png(image)).decode("ascii")


async def _decode(upload: UploadFile):
    try:
        return decode_image(await upload.read())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=f"{upload.filename}: {error}") from error


def _build(image, name: str) -> TemplateBundle:
    try:
        return build_template(image, name).bundle
    except GridInferenceError as error:
        raise HTTPException(
            status_code=422,
            detail=f"Could not find an answer grid on {name}: {error}",
        ) from error


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class TemplateResponse(BaseModel):
    template: Template
    overlay: str


class GradeResponse(BaseModel):
    key: AnswerKey
    key_overlay: str
    template: Template
    results: list[SheetResult]
    overlays: dict[str, str]


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/template", response_model=TemplateResponse)
async def create_template(sheet: UploadFile = File(...)) -> TemplateResponse:
    """Infer a sheet's bubble grid and return it with an overlay to verify it."""
    image = await _decode(sheet)
    name = (sheet.filename or "sheet").rsplit(".", 1)[0]
    build = build_template(image, name)
    return TemplateResponse(
        template=build.template, overlay=_data_url(render_template_overlay(build))
    )


@app.post("/grade", response_model=GradeResponse)
async def grade(
    key: UploadFile = File(..., description="The professor's answered sheet"),
    students: list[UploadFile] = File(..., description="One or more student sheets"),
    points: float = 1.0,
) -> GradeResponse:
    """Grade student sheets against the professor's sheet.

    The layout and the correct answers are both inferred from the key, so no
    template has to be prepared in advance.
    """
    key_image = await _decode(key)
    key_name = (key.filename or "key").rsplit(".", 1)[0]
    bundle = _build(key_image, key_name)

    key_read = read_image(key_image, bundle, key.filename or "key")
    answer_key = extract_key(key_read.reading, key_name, key.filename)
    if not answer_key.answers:
        raise HTTPException(
            status_code=422,
            detail="No answers were detected on the key sheet; is it the right image?",
        )

    policy = GradingPolicy(points_correct=points)
    results: list[SheetResult] = []
    overlays: dict[str, str] = {}
    for upload in students:
        name = upload.filename or f"student-{len(results)}"
        read = read_image(await _decode(upload), bundle, name)
        result = grade_reading(read.reading, answer_key, policy)
        results.append(result)
        overlays[name] = _data_url(annotate_result(read.registered, bundle.template, result))

    return GradeResponse(
        key=answer_key,
        key_overlay=_data_url(
            annotate_reading(key_read.registered, bundle.template, key_read.reading)
        ),
        template=bundle.template,
        results=results,
        overlays=overlays,
    )
