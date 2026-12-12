# IContext

**Context-aware computer vision that understands scenes, objects, and human actions.**

IContext detects and tracks objects, reads what hands are doing to them, and
explains the scene. It runs entirely on your machine: no frames leave it.

---

## What makes it more than a detector

A phone lying on a table looks like a remote to any COCO-trained detector. What
makes it a phone is what someone does with it. IContext watches hand and pose
landmarks, scores an action per object, and only changes a label once the
evidence has accumulated.

| Capability | How it works |
|---|---|
| **Object detection and tracking** | YOLO with persistent track IDs |
| **Person analysis** | MediaPipe pose, hands and face landmarks |
| **Hand-object interaction** | Hand proximity, nose distance and finger curl decide *holding*, *typing* or *phone to ear* |
| **Action-based reclassification** | A `remote` held to an ear becomes a `cell phone` after sustained evidence |
| **Re-identification** | An object that is briefly occluded keeps its identity and history |
| **Scene reasoning** | An auditable rule engine, plus optional Florence-2 descriptions |
| **Never a wrong label** | A name is shown only when the detector is confident *and* the runner-up is clearly worse |

---

## Quick start

```bash
git clone https://github.com/RishvanthAmsaraj/IContext.git
cd IContext
uv venv --python 3.12 && uv pip install -e ".[dev]"
```

Run with no models at all. The fake detector needs no weights:

```bash
uv run uvicorn icontext.backend.app:app --port 8000
```

Then build the frontend and open <http://localhost:8000>:

```bash
cd frontend && npm install && npm run build
```

For the real detector and the optional stages:

```bash
uv pip install -e ".[detect,pose,describe]"
```

Every stage is optional. The server starts regardless, and `/health` reports
which ones are live:

```json
{"status":"ok","detector":"ultralytics-yolo26n.pt","pose":"mediapipe",
 "describer":"florence-2","interaction":"on","frames":0,"store":":memory:"}
```

There is also a mock server that speaks the entire contract from memory, with
no models and no database, for working on the frontend:

```bash
uv run uvicorn icontext.mock.app:app --port 8000
```

### Platform notes

The pins in `pyproject.toml` were each found by running the stack, not by
reading version tables. On Intel Mac specifically:

- **torch** stops at 2.2.2: PyTorch no longer publishes x86_64 macOS wheels.
- **transformers** must be 4.46: 5.x requires torch ≥ 2.6 and refuses to load,
  and 4.47+ breaks Florence-2's remote code.
- **sentencepiece** must be below 0.2.3, which dropped its macOS x86_64 wheel.

On Apple Silicon or Linux none of these apply. Measured on a 2-core i5-7360U:
detection and pose about 0.35 s per frame, Florence-2 about 23 s per caption.

---

## The live view

The browser draws every tag, bracket and panel as a DOM element over a clean
video frame, so text is crisp at any resolution and tags glide rather than jump.

- **Frames** go over a WebSocket at about three a second, with at most two
  awaiting an answer, and an unanswered frame is dropped after 2 seconds. A slow
  server can never make the client fall behind.
- **Tags** ease toward the latest box at animation-frame rate, so they follow
  smoothly even though detections arrive only a few times a second.
- **Confirmed** detections get a class name. **Tentative** ones are dimmed and
  unnamed, because a guess must never look like a fact.

Tune the display from the URL, with no rebuild:

| Parameter | Effect |
|---|---|
| `?demo=1` | Draw a fixed scene instead of opening the camera |
| `?tag=0.45` | Tag background opacity, 0.2 to 0.85 |
| `?glass=0.5` | Panel tint opacity, 0.1 to 0.85 |
| `?accent=yellow\|cyan\|green\|white` | Accent colour |
| `?boxes=0` | Hide the corner brackets |
| `?detail=0` | Hide confidence and track ID |
| `?mirror=1` | Mirror the video and its boxes |

The other pages are reached from the navigation: `#queue` for things to name and
`#sessions` for run history.

---

## The label-later queue

Every object the pipeline sees is stored with a **nullable** owner, so an
unrecognised thing is a normal row rather than a special case. The queue is then
a query (`WHERE owner IS NULL`), not a migration.

Name a sighting and it leaves the queue for good; a second name is refused with
a 409, because one thing cannot be two things. Discard removes it entirely.

Only the first sighting of each tracked object is written: at three frames a
second a stream would otherwise produce 180 identical rows a minute and bury
the queue.

---

## Architecture

```
browser camera ──JPEG──▶ FastAPI /live WebSocket
                              │
                    detector ──▶ tracker ──▶ interaction ──▶ rules
                              │
                    present ◀─┘  (every frame gets exactly one answer)
```

```
src/icontext/
├── contract/          The wire types both sides agree on
│   ├── geometry.py    Box, FrameGeometry
│   ├── live.py        The WebSocket protocol, both directions
│   ├── detector.py    The Detector protocol and its validators
│   └── fakes.py       A deterministic detector that needs no weights
├── backend/
│   ├── app.py         FastAPI app, /health, /api/analyze, the queue
│   ├── live.py        One WebSocket, one pipeline, one writer
│   ├── store.py       SQLite sessions, sightings and the fact log
│   ├── perception/    Detector, pose, tracker, interaction, pipeline
│   └── context/       Rule engine, Florence-2 describer
└── mock/              In-memory server that speaks the contract

frontend/src/
├── api/contract.ts    The TypeScript copy of contract/
├── api/queue.ts       The label-later queue
├── hud/               The live view: geometry, tracker, tags, panel
├── pages/             The label-later queue and session history
└── styles/tokens.css  Every design token
```

`contract/` is the seam. Everything downstream is written against the
`Detector` protocol, so a detector can be swapped without touching any of it,
and the whole backend runs against `FakeDetector` with nothing installed.

### Design decisions worth knowing

- **Never a wrong label.** A match needs confidence above a threshold *and* a
  margin over the runner-up. Landing exactly on the margin is refused. When two
  candidates are close, the answer is silence, not a guess.
- **Sticky labels.** A label confirmed in the last two seconds survives
  ambiguous frames, so a tag does not flicker every time the detector hesitates.
  A box that jumps is a different object and does not inherit the label.
- **Re-identification.** A lost object stays reclaimable for about three seconds,
  so one that reappears after an occlusion keeps its identity and its
  reclassification.
- **Degradation ladder.** No pose model, no VLM, no detector: the server still
  starts and still answers every frame.
- **Measured thresholds.** Every threshold carries the reasoning that set it, in
  a comment beside it.

---

## Development

```bash
uv run pytest                    # 91 tests
uv run pytest -m "not slow"      # skip the Florence-2 download
uv run ruff check src tests
cd frontend && npm run typecheck
```

The tests pin behaviour rather than implementation: the margin rule, label
stickiness, re-identification, the interaction vote thresholds, the queue's
one-name-per-sighting rule, and the WebSocket's promise that every frame gets
exactly one answer. The real-model tests skip cleanly when the extras are not
installed, so the suite runs anywhere.

Without a camera, `?demo=1` renders the real components over a fixed scene, and
the fake detector lets the whole stack run with no weights.

---

## Licence

**AGPL-3.0.** IContext depends on [Ultralytics YOLO](https://www.ultralytics.com/license),
which is AGPL-3.0, so the combined work is too. Ultralytics permits academic
research, coursework and personal projects under AGPL. If you need a permissive
licence, the detector sits behind a protocol: swap `YoloDetector` for an
Apache-2.0 alternative such as [RF-DETR](https://github.com/roboflow/rf-detr).

Design tokens, the glass recipe and the HUD tracker are adapted from the Name
Tags project (MIT, © 2026 Edrich Silva). See [NOTICE](NOTICE).

---

## Author

**Rishvanth Amsaraj** — [@RishvanthAmsaraj](https://github.com/RishvanthAmsaraj)
