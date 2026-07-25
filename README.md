# Bubble Sheet Autograding

Grade multiple-choice answer sheets from images. A professor uploads **one sheet
filled in with the correct answers**; every student sheet of the same layout is
then graded against it.

There is nothing to configure per sheet design. The bubble grid is discovered
from the image itself, so the same code handles the three very different layouts
in `assets/` — 50 questions × A–D, 100 × A–D, 120 × A–E — and any other sheet
built the same way.

```bash
uv run omr grade --key-image assets/bubble-answer-sheet-v3-2.png \
                 assets/bubble-answer-sheet-v3-3.png -o out/
```

```
graded 1 sheet(s) against 10 question(s) -> out
┏━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━┓
┃ sheet                 ┃ score ┃ correct ┃ wrong ┃ blank ┃ multi ┃ align      ┃
┡━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━┩
│ bubble-answer-sheet-… │ 20.0% │       2 │     8 │     0 │     0 │ homography │
└───────────────────────┴───────┴─────────┴───────┴───────┴───────┴────────────┘
```

You get `out/<sheet>.json` per student, `out/results.csv` for the class, and an
annotated image showing what was marked and what was expected.

## How it works

The naive approach — find the bubbles on every student image and read them —
falls apart on real sheets. On the UEX form each bubble is about **10 × 7
pixels**, the rows sit on alternating grey bands, and the page has a solid black
border that swallows every contour. So detection happens **once**:

```
reference sheet ─▶ rectify page ─▶ upscale to canonical ─▶ detect bubbles ─▶ fit lattice ─▶ template
                                                                                              │
student sheet ──▶ rectify page ─▶ register onto the reference ─▶ sample each bubble ◀─────────┘
                                                     │
                                             score ─▶ compare to key ─▶ report
```

The pieces, each in its own module under `src/omr/`:

| Module | Job |
| --- | --- |
| `page.py` | Find the sheet in the photo and flatten it (4-point perspective transform) |
| `imaging.py` | Resample to the canonical frame — long side 2000 px, so bubbles become ~30 px |
| `detect.py` | Find bubble-like blobs; ink is decided *relative to a local background*, which is what keeps the grey row bands out of the mask |
| `grid.py` | Cluster blobs into rows → questions → column-blocks, then **fit a lattice per block and regenerate every position from it** |
| `align.py` | Put a student sheet in the template's frame: ORB + RANSAC homography, falling back to ECC, then to rectification alone |
| `score.py` | Measure each bubble against a ring of paper just outside it, and decide filled / blank / multi |
| `grade.py` | Read the key, compare, apply the points policy |
| `report.py` | Annotated PNG, JSON, CSV |

Three decisions carry most of the weight:

**The lattice is fitted, not detected.** Detection always misses a few bubbles.
Rather than living with holes, each block's row pitch and column positions are
least-squares fitted and every bubble position is re-derived from the fit. A
partially failed detection still yields a complete, perfectly regular grid.
Blocks are fitted independently because sheets do not fill their last column —
the 50-question sheet is 17 + 17 + 16.

**Marks are measured locally.** Each bubble is compared against a ring of paper
immediately around it, never a global threshold. Alternating grey bands, a
shadow across a photo and a clean render all look the same to the reader. A
second per-block robust z-score guards against the printed letter inside every
empty bubble being mistaken for a mark.

**The key defines the exam.** Questions the key leaves blank are not graded, so
answering the first ten rows of a 120-question form gives a ten-question exam
with no configuration.

## Setup

```bash
uv sync                 # Python 3.11+
cd web && npm install   # only for the web UI
```

## CLI

```bash
# Grade with nothing but two images — layout and answers both come from the key
uv run omr grade --key-image key.png student.png -o out/

# Grade a whole folder, with per-question detail printed
uv run omr grade --key-image key.png data/students/ -o out/ --detail

# Or prepare the pieces once and reuse them across a batch
uv run omr template build assets/bubble-answer-sheet-v3.png -o templates/uex120.json --debug-dir out/
uv run omr key extract assets/bubble-answer-sheet-v3-2.png -t templates/uex120.json -o keys/exam1.json
uv run omr batch data/students/ -t templates/uex120.json -k keys/exam1.json -o out/

uv run omr template show templates/uex120.json
uv run omr serve                       # the HTTP API on :8000
```

Useful flags: `--points` (points per correct answer), `--choices` / `--labels`
(force the answer choices), `--numbering row-major`, and `--min-dark-frac` /
`--min-z` to loosen or tighten what counts as a mark.

**Always look at `--debug-dir` output when adding a new sheet design.** The
overlay circles every bubble the template thinks exists and prints the question
number next to each row; a bad inference is obvious at a glance. Template JSON is
plain normalised coordinates and can be corrected by hand.

## Web UI

```bash
uv run omr serve            # terminal 1 — API on :8000
cd web && npm run dev       # terminal 2 — UI on :5173
```

Drop the key sheet and the student sheets, press Grade: score, per-question
breakdown with blank/multi flagged, and the annotated sheet. Vite proxies `/api`
to the Python service, so there is no CORS setup in development.

## API

| Route | Purpose |
| --- | --- |
| `GET /health` | liveness |
| `POST /template` | image → inferred grid + overlay (as a data URL) |
| `POST /grade` | key image + student images → results + annotated overlays |

```bash
curl -X POST localhost:8000/grade \
  -F "key=@assets/bubble-answer-sheet-v3-2.png" \
  -F "students=@assets/bubble-answer-sheet-v3-3.png"
```

### Path to a mobile app

The API is the mobile story. A React Native / Expo app takes a photo and POSTs it
to `/grade`; no computer vision ships on the device and there is nothing to
reimplement. The pipeline is classical CV — no TensorFlow, no training data, no
model to convert — and it already handles the perspective, blur and uneven
lighting a phone camera introduces. If a learned bubble classifier is ever
wanted, `score.BubbleScorer` is the seam to replace; nothing else changes.

## Testing

```bash
uv run pytest
uv run ruff check .
```

Beyond unit coverage of the grid fit and the mark decision, two things are
checked end to end:

- **The real sheets.** The key reads exactly `A B C D E A B C D E`, the student
  sheet reads `C B D E E B C A E A`, grading gives 2/10, and the blank 120-question
  form produces zero false positives across all 600 bubbles.
- **Generated sheets**, where the ground truth is known exactly. `tools/synthesize.py`
  pencils in answers — jittered, undersized, lightly shaded — then degrades the
  image with rotation, perspective, blur, uneven lighting, sensor noise and JPEG
  artifacts before downscaling it to phone resolution. This is the only coverage
  of photographed input, since every image in `assets/` is a clean render.

```bash
uv run python tools/synthesize.py \
    --sheet assets/bubble-answer-sheet-v3.png \
    --template templates/uex120.json --questions 1-20 -n 25 -o data/generated/
uv run omr batch data/generated/ -t templates/uex120.json --key-image data/generated/student_000.jpg -o out/
```

## Known limits

- One sheet per image; multi-page PDFs are not read yet (convert to images first).
- A new layout should be checked once through `--debug-dir` before a batch run.
- Handwritten names and ID grids are not read; sheets are identified by filename.
