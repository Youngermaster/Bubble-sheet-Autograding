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

```mermaid
flowchart TB
    subgraph learn["Phase 1 — learn the layout, once per sheet design"]
        direction LR
        K["Reference sheet"] --> K1["page.rectify<br/>find the page, flatten perspective"]
        K1 --> K2["imaging<br/>resample to the canonical frame"]
        K2 --> K3["detect.detect_bubbles<br/>round blobs at the modal size"]
        K3 --> K4["grid.infer_grid<br/>rows, questions, blocks, lattice fit"]
    end

    K4 --> T[("Template<br/>normalised bubble positions<br/>+ canonical reference page")]

    subgraph read["Phase 2 — read every sheet through that template"]
        direction LR
        S["Student sheet"] --> S1["page.rectify"]
        S1 --> S2["align.register<br/>put it in the template's frame"]
        S2 --> S3["score.read_sheet<br/>measure each known position"]
        S3 --> S4["grade.grade_reading<br/>compare against the key"]
    end

    T -.-> S2
    T -.-> S3
    S4 --> R["report<br/>score, JSON, CSV, annotated PNG"]
```

The professor's answered sheet plays both roles: it is the reference the template
is learned from, **and** the first sheet read through it — which is how the
correct answers are obtained. Nothing else has to be prepared.

The pieces, each in its own module under `src/omr/`:

| Module | Job |
| --- | --- |
| `page.py` | Find the sheet in the photo and flatten it (4-point perspective transform) |
| `imaging.py` | Resample to the canonical frame — long side 2000 px, so bubbles become ~30 px |
| `detect.py` | Find bubble-like blobs; ink is decided *relative to a local background*, which is what keeps the grey row bands out of the mask |
| `grid.py` | Cluster blobs into rows → questions → column-blocks, then **fit a lattice per block and regenerate every position from it** |
| `template.py` | Build, save, load and draw the template; the reference page travels with it |
| `align.py` | Put a student sheet in the template's frame: ORB + RANSAC homography, falling back to ECC, then to rectification alone |
| `score.py` | Measure each bubble against a ring of paper just outside it, and decide filled / blank / multi |
| `grade.py` | Read the key, compare, apply the points policy |
| `report.py` | Annotated PNG, JSON, CSV |
| `models.py` | The pydantic types every stage passes around, and what gets serialised |
| `synth.py` | Generate filled sheets with known ground truth, for the tests |
| `cli.py`, `service.py` | The two shells around the library |

Three decisions carry most of the weight, plus one mechanism that makes them
work on a photograph rather than a scan.

### The lattice is fitted, not detected

Detection always misses a few bubbles — a ring that touched a row band, an
outline that broke under anti-aliasing. Rather than living with holes, each
block's row pitch and column positions are least-squares fitted and **every**
bubble position is re-derived from that fit, so a partially failed detection
still yields a complete, perfectly regular grid.

```mermaid
flowchart TB
    A["Bubble candidates<br/>600 round blobs on the UEX sheet"] --> B["Cluster by y<br/>into row bands"]
    B --> C["Split each band on wide x-gaps<br/>into groups of choices"]
    C --> D{"Group holds the modal<br/>number of choices N?"}
    D -->|yes| E["Reference groups<br/>these drive the fit"]
    D -->|no| F["Kept only to measure extent<br/>rows with a missed bubble"]
    E --> G["Cluster groups by x<br/>into column-blocks"]
    G --> H["Fit y = y0 + row · pitch<br/>least squares, per block"]
    H --> I["Median x per column slot"]
    I --> J["Grow the block contiguously<br/>to cover incomplete rows"]
    F --> J
    J --> K["Regenerate every bubble<br/>from the lattice"]
    K --> L["Number the questions<br/>column-major by default"]
```

Two details in there matter more than they look. Groups that are *not* the modal
size still get a say in how far a block reaches — otherwise a bubble missed in a
block's very first row would silently delete a real question. And that growth is
strictly contiguous, because a stray blob in the ID grid above the answers lands
on the same columns by coincidence and would otherwise swallow every empty row in
between.

Blocks are fitted independently because sheets do not fill their last column: the
50-question sheet is 17 + 17 + 16.

### Marks are measured locally

Each bubble is compared against a ring of paper immediately around it, never a
global threshold. Alternating grey bands, a shadow across a photo and a clean
render all look the same to the reader. A second per-block robust z-score guards
against the printed letter inside every empty bubble being read as a mark.

```mermaid
flowchart TB
    A["Bubble at a known position"] --> B["background = median of the ring<br/>1.30r to 2.10r out"]
    B --> C["dark_frac = share of the inner disc<br/>darker than 0.62 × background"]
    C --> D["z = robust z-score of the disc's ink<br/>against every bubble in the block"]
    D --> E{"dark_frac ≥ 0.80<br/>or<br/>dark_frac ≥ 0.55 and z ≥ 3.0"}
    E -->|no| F["bubble is empty"]
    E -->|yes| G["bubble is filled"]
    F --> H{"how many filled<br/>in this question?"}
    G --> H
    H -->|none| I["BLANK<br/>0 points, flagged for review"]
    H -->|exactly one| J["FILLED<br/>graded against the key"]
    H -->|"two or more, runner-up<br/>within 75% of the winner"| K["MULTI<br/>0 points, flagged for review"]
```

A faint second mark well below the winner does **not** invalidate the answer;
only a genuine rival does. Every threshold in that diagram lives in one
`ScoringConfig` dataclass, and the whole measurement sits behind a
`BubbleScorer` protocol.

### The key defines the exam

Questions the key leaves blank are not graded, so answering the first ten rows of
a 120-question form gives a ten-question exam with no configuration.

### Getting a sheet into the template's frame

Rectification alone already does most of the work — your two v3 sheets are
616 × 990 and 665 × 1057 yet land within three pixels of each other. Registration
handles what is left, and degrades rather than failing:

```mermaid
flowchart LR
    A["Rectified sheet"] --> B{"ORB + RANSAC:<br/>≥ 25 inliers and a sane homography?"}
    B -->|yes| C["method: homography"]
    B -->|no| D{"ECC euclidean refinement<br/>converges and is sane?"}
    D -->|yes| E["method: ecc"]
    D -->|no| F["method: rectify-only"]
    C --> G["Sample the bubbles"]
    E --> G
    F --> G
```

"Sane" means the warped page corners move less than 25% of the diagonal, the area
stays within half to double, and the quad is still convex — a fold or a mirror is
rejected rather than quietly producing nonsense. The method that won is recorded
in every result JSON and in the CSV.

## How the parts fit together

The grading logic lives in one library. Every surface — the CLI, the HTTP API,
and later a phone — is a thin shell around it, so there is exactly one
implementation of "read this sheet".

```mermaid
flowchart TB
    subgraph surfaces["Surfaces"]
        CLI["omr CLI<br/>typer + rich"]
        WEB["Web UI<br/>Vite + React + TypeScript"]
        MOB["Expo app<br/>future"]
    end

    subgraph api["omr.service — FastAPI"]
        E1["POST /template"]
        E2["POST /grade"]
    end

    subgraph core["omr — core library"]
        direction LR
        C1["page<br/>imaging"]
        C2["detect<br/>grid<br/>template"]
        C3["align<br/>score"]
        C4["grade<br/>report"]
        C1 --> C2 --> C3 --> C4
    end

    WEB -->|"multipart upload"| api
    MOB -->|"multipart upload"| api
    api --> core
    CLI --> core
    core --> OUT["JSON · CSV · annotated PNG"]
```

A grading request from the browser, end to end:

```mermaid
sequenceDiagram
    participant P as Professor
    participant W as Web UI
    participant A as FastAPI
    participant O as omr core

    P->>W: drop the key sheet + student sheets
    W->>A: POST /grade (multipart)
    A->>O: build_template(key image)
    O-->>A: template — grid inferred from the key
    A->>O: read_image(key image)
    O-->>A: the correct answers
    Note over A: an empty key is a 422, not a silent zero
    loop each student sheet
        A->>O: read_image + grade_reading
        O-->>A: result + annotated overlay
    end
    A-->>W: scores, per-question detail, overlays as data URLs
    W-->>P: score, table coloured by status, annotated sheet
```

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
- **Generated sheets**, where the ground truth is known exactly. This is the only
  coverage of photographed input, since every image in `assets/` is a clean render.

```mermaid
flowchart LR
    A["Blank sheet"] --> B["draw_marks<br/>jittered, undersized, light pencil"]
    B --> C["augment<br/>rotation, perspective, blur,<br/>shadow, noise, JPEG, downscale"]
    B --> T[("Ground truth<br/>exactly what was drawn")]
    C --> D["Generated sheet<br/>~600 px, looks photographed"]
    D --> E["The full grading pipeline"]
    E --> F{"Compare"}
    T --> F
    F --> G["Accuracy, per question"]
```

A generator that drew a perfect disc in the middle of every bubble would only
prove that the easy case works, so marks are deliberately imperfect and blanks
and double-marks are injected on purpose.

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
