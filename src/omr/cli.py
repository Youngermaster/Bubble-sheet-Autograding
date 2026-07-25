"""Command line interface.

The headline command needs nothing but two images::

    omr grade --key-image key.png student.png -o out/

Everything else exists to inspect or reuse the pieces of that flow: build a
template once and check its overlay, save a key, grade a whole folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .align import AlignConfig
from .grade import GradingPolicy, extract_key, grade_reading, read_file
from .imaging import load_image, write_image
from .models import AnswerKey, QuestionStatus, SheetResult
from .report import annotate_reading, annotate_result, write_csv, write_json
from .score import ScoringConfig
from .template import (
    TemplateBundle,
    build_template,
    load_template,
    render_template_overlay,
    save_template,
)

app = typer.Typer(help="Autograde bubble answer sheets.", no_args_is_help=True)
template_app = typer.Typer(help="Build and inspect sheet templates.", no_args_is_help=True)
key_app = typer.Typer(help="Extract answer keys.", no_args_is_help=True)
app.add_typer(template_app, name="template")
app.add_typer(key_app, name="key")

console = Console()

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _fail(message: str) -> typer.Exit:
    console.print(f"[bold red]error:[/] {message}")
    return typer.Exit(code=1)


def _collect_images(paths: list[Path]) -> list[Path]:
    """Expand directories into the image files they contain."""
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found.extend(
                sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            )
        elif path.suffix.lower() in IMAGE_SUFFIXES:
            found.append(path)
    return found


def _resolve_bundle(
    template_path: Path | None,
    key_image: Path | None,
    n_choices: int | None = None,
    labels: str | None = None,
    numbering: str = "column-major",
) -> TemplateBundle:
    """Load a saved template, or infer one from the key image on the fly."""
    if template_path is not None:
        return load_template(template_path)
    if key_image is None:
        raise _fail("provide either --template or --key-image")
    build = build_template(
        load_image(key_image),
        name=key_image.stem,
        n_choices=n_choices,
        choice_labels=labels,
        numbering=numbering,
        source_image=str(key_image),
    )
    return build.bundle


def _scoring(min_dark_frac: float, min_z: float) -> ScoringConfig:
    return ScoringConfig(min_dark_frac=min_dark_frac, min_z=min_z)


# --------------------------------------------------------------------------- #
# template
# --------------------------------------------------------------------------- #


@template_app.command("build")
def template_build(
    image: Path = typer.Argument(..., exists=True, help="A sheet of the layout to learn"),
    output: Path = typer.Option(..., "--output", "-o", help="Where to write the template JSON"),
    name: str | None = typer.Option(None, help="Template name (defaults to the file stem)"),
    choices: int | None = typer.Option(
        None, help="Force the number of answer choices per question"
    ),
    labels: str | None = typer.Option(None, help="Choice labels, e.g. ABCDE"),
    numbering: str = typer.Option("column-major", help="column-major | row-major"),
    start_number: int = typer.Option(1, help="Number of the first question"),
    debug_dir: Path | None = typer.Option(None, help="Write an overlay of the inferred grid"),
) -> None:
    """Discover a sheet's bubble grid and save it as a reusable template."""
    build = build_template(
        load_image(image),
        name=name or image.stem,
        n_choices=choices,
        choice_labels=labels,
        numbering=numbering,
        start_number=start_number,
        source_image=str(image),
    )
    path = save_template(build.bundle, output)

    template = build.template
    console.print(
        f"[green]built[/] {template.name}: [bold]{template.n_questions}[/] questions x "
        f"[bold]{template.n_choices}[/] choices in {len(build.grid.blocks)} blocks "
        f"({', '.join(str(b.n_rows) for b in build.grid.blocks)} rows) -> {path}"
    )
    if debug_dir is not None:
        overlay = write_image(
            debug_dir / f"{template.name}_template.png", render_template_overlay(build)
        )
        console.print(f"[dim]overlay:[/] {overlay}")


@template_app.command("show")
def template_show(
    template: Path = typer.Argument(..., exists=True, help="Template JSON"),
) -> None:
    """Print a summary of a saved template."""
    bundle = load_template(template)
    t = bundle.template
    blocks: dict[int, int] = {}
    for question in t.questions:
        blocks[question.block] = blocks.get(question.block, 0) + 1
    console.print(
        f"[bold]{t.name}[/]: {t.n_questions} questions x {t.n_choices} choices "
        f"({''.join(t.choices)}), {len(blocks)} blocks "
        f"({', '.join(str(v) for _, v in sorted(blocks.items()))} rows), "
        f"canonical {t.canonical_width}x{t.canonical_height}, numbering {t.numbering}"
    )


# --------------------------------------------------------------------------- #
# key
# --------------------------------------------------------------------------- #


@key_app.command("extract")
def key_extract(
    image: Path = typer.Argument(..., exists=True, help="The professor's answered sheet"),
    output: Path = typer.Option(..., "--output", "-o", help="Where to write the key JSON"),
    template: Path | None = typer.Option(
        None, "--template", "-t", help="Template JSON (inferred from the image when omitted)"
    ),
    name: str | None = typer.Option(None, help="Key name (defaults to the file stem)"),
    debug_dir: Path | None = typer.Option(None, help="Write an overlay of what was read"),
) -> None:
    """Read the correct answers off the professor's sheet."""
    bundle = _resolve_bundle(template, image)
    result = read_file(image, bundle)
    key = extract_key(result.reading, name or image.stem, str(image))

    if not key.answers:
        raise _fail("no answers were found on the key sheet")

    write_json(key, output)
    multi = [q.number for q in result.reading.questions if len(q.marked) > 1]
    console.print(
        f"[green]key[/] {key.name}: [bold]{key.n_questions}[/] answered questions -> {output}"
    )
    if multi:
        console.print(
            f"[yellow]warning:[/] questions {multi} have several marks and were left out of the key"
        )
    if debug_dir is not None:
        overlay = write_image(
            debug_dir / f"{key.name}_key.png",
            annotate_reading(result.registered, bundle.template, result.reading),
        )
        console.print(f"[dim]overlay:[/] {overlay}")


# --------------------------------------------------------------------------- #
# grade
# --------------------------------------------------------------------------- #


def _print_results(results: list[SheetResult], detail: bool) -> None:
    table = Table(show_header=True, header_style="bold")
    table.add_column("sheet")
    table.add_column("score", justify="right")
    table.add_column("correct", justify="right")
    table.add_column("wrong", justify="right")
    table.add_column("blank", justify="right")
    table.add_column("multi", justify="right")
    table.add_column("align")
    for result in results:
        table.add_row(
            Path(result.source).name,
            f"{result.percentage:.1f}%",
            str(result.correct),
            str(result.incorrect),
            str(result.blank),
            str(result.multi),
            result.alignment.method,
        )
    console.print(table)

    if not detail:
        return
    for result in results:
        wrong = [q for q in result.questions if q.status is not QuestionStatus.CORRECT]
        if not wrong:
            continue
        console.print(f"\n[bold]{Path(result.source).name}[/]")
        for question in wrong:
            marked = ",".join(question.marked) or "-"
            flag = " [yellow](review)[/]" if question.flagged else ""
            console.print(
                f"  Q{question.number:<4} expected [green]{question.expected}[/]  "
                f"got [red]{marked}[/]  ({question.status.value}){flag}"
            )


@app.command()
def grade(
    sheets: list[Path] = typer.Argument(..., exists=True, help="Student images or folders"),
    output: Path = typer.Option(Path("out"), "--output", "-o", help="Output directory"),
    template: Path | None = typer.Option(None, "--template", "-t", help="Template JSON"),
    key: Path | None = typer.Option(None, "--key", "-k", help="Answer key JSON"),
    key_image: Path | None = typer.Option(
        None, "--key-image", help="The professor's answered sheet; template and key are inferred"
    ),
    choices: int | None = typer.Option(None, help="Force the number of answer choices"),
    labels: str | None = typer.Option(None, help="Choice labels, e.g. ABCDE"),
    numbering: str = typer.Option("column-major", help="column-major | row-major"),
    min_dark_frac: float = typer.Option(0.55, help="Ink coverage needed to call a bubble filled"),
    min_z: float = typer.Option(3.0, help="Robust z-score needed against the block baseline"),
    points: float = typer.Option(1.0, help="Points awarded per correct answer"),
    no_overlays: bool = typer.Option(False, "--no-overlays", help="Skip annotated images"),
    detail: bool = typer.Option(False, "--detail", help="List every non-correct question"),
) -> None:
    """Grade student sheets against a key.

    With only --key-image, the sheet layout and the correct answers are both
    inferred from the professor's sheet.
    """
    images = _collect_images(sheets)
    if not images:
        raise _fail("no images found in the given paths")

    bundle = _resolve_bundle(template, key_image, choices, labels, numbering)
    scoring = _scoring(min_dark_frac, min_z)
    alignment = AlignConfig()

    if key is not None:
        answer_key = AnswerKey.model_validate(json.loads(key.read_text(encoding="utf-8")))
    elif key_image is not None:
        key_result = read_file(key_image, bundle, scoring, alignment)
        answer_key = extract_key(key_result.reading, key_image.stem, str(key_image))
        write_json(answer_key, output / "key.json")
    else:
        raise _fail("provide either --key or --key-image")

    if not answer_key.answers:
        raise _fail("the answer key is empty; nothing to grade against")

    policy = GradingPolicy(points_correct=points)
    results: list[SheetResult] = []
    for image_path in images:
        read = read_file(image_path, bundle, scoring, alignment)
        result = grade_reading(read.reading, answer_key, policy)
        results.append(result)

        write_json(result, output / f"{image_path.stem}.json")
        if not no_overlays:
            write_image(
                output / f"{image_path.stem}_graded.png",
                annotate_result(read.registered, bundle.template, result),
            )

    csv_path = write_csv(results, output / "results.csv")
    console.print(
        f"[green]graded[/] {len(results)} sheet(s) against "
        f"{answer_key.n_questions} question(s) -> {output}"
    )
    _print_results(results, detail)
    console.print(f"[dim]summary:[/] {csv_path}")


@app.command()
def batch(
    folder: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Folder of student sheets"
    ),
    output: Path = typer.Option(Path("out"), "--output", "-o", help="Output directory"),
    template: Path | None = typer.Option(None, "--template", "-t", help="Template JSON"),
    key: Path | None = typer.Option(None, "--key", "-k", help="Answer key JSON"),
    key_image: Path | None = typer.Option(None, "--key-image", help="The professor's sheet"),
    no_overlays: bool = typer.Option(False, "--no-overlays", help="Skip annotated images"),
) -> None:
    """Grade every image in a folder (a thin wrapper around `grade`)."""
    grade(
        sheets=[folder],
        output=output,
        template=template,
        key=key,
        key_image=key_image,
        choices=None,
        labels=None,
        numbering="column-major",
        min_dark_frac=0.55,
        min_z=3.0,
        points=1.0,
        no_overlays=no_overlays,
        detail=False,
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind address"),
    port: int = typer.Option(8000, help="Port"),
    reload: bool = typer.Option(False, help="Reload on code changes"),
) -> None:
    """Run the HTTP API used by the web UI."""
    import uvicorn

    uvicorn.run("omr.service:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
