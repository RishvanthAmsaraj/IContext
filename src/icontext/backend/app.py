"""The FastAPI app.

Serves the API, the /live WebSocket, and (when built) the frontend, from one
origin, so the browser never needs a second host or a CORS grant.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..contract import FrameGeometry
from ..contract.fakes import FakeDetector
from .live import LiveSession
from .perception.pipeline import Pipeline
from .store import Store

log = logging.getLogger(__name__)

FRONTEND_DIST = Path(__file__).resolve().parents[3] / "frontend" / "dist"


def build_pipeline(detector_name: str = "auto") -> Pipeline:
    """Assemble the best pipeline this machine can run.

    `auto` tries the real detector and falls back to the fake one, so the server
    always starts. `fake` forces the fake, which is what tests and the frontend
    build use. Nothing optional is allowed to prevent startup.
    """
    from .perception.interaction import InteractionEngine

    detector = None
    if detector_name in ("auto", "yolo"):
        try:
            from .perception.detectors import YoloDetector

            detector = YoloDetector()
        except Exception as exc:  # noqa: BLE001
            if detector_name == "yolo":
                raise
            log.warning("real detector unavailable (%s); using the fake detector", exc)
    if detector is None:
        detector = FakeDetector()

    pose = None
    try:
        from .perception.pose import MediaPipePose

        pose = MediaPipePose()
    except Exception as exc:  # noqa: BLE001
        log.warning("pose stage unavailable (%s); continuing without it", exc)

    describer = None
    try:
        from .context.describer import FlorenceDescriber

        describer = FlorenceDescriber()
    except Exception as exc:  # noqa: BLE001
        log.warning("scene describer unavailable (%s); continuing without it", exc)

    depth = None
    try:
        from .perception.depth import DepthEstimator

        depth = DepthEstimator()
    except Exception as exc:  # noqa: BLE001
        log.warning("depth stage unavailable (%s); continuing without it", exc)

    # The open-vocabulary tier rides on the describer's model, so it costs
    # nothing extra to load; it only costs time when it runs.
    open_vocab = None
    if describer is not None:
        try:
            from .perception.open_vocab import OpenVocabularyDetector

            open_vocab = OpenVocabularyDetector(describer)
        except Exception as exc:  # noqa: BLE001
            log.warning("open-vocabulary stage unavailable (%s)", exc)

    return Pipeline(
        detector=detector,
        pose=pose,
        describer=describer,
        interaction=InteractionEngine() if pose is not None else None,
        depth=depth,
        open_vocab=open_vocab,
    )


def create_app(
    detector_name: str = "auto",
    pipeline: Pipeline | None = None,
    store: Store | None = None,
) -> FastAPI:
    """Build the app.

    Pass `pipeline` and `store` to control exactly what runs; tests do, and so
    does anyone who wants the server up without writing to disk.
    """
    app = FastAPI(title="IContext", version="0.2.0")
    state = {
        "pipeline": pipeline if pipeline is not None else build_pipeline(detector_name),
        "store": store if store is not None else Store(os.environ.get("ICONTEXT_DB", ":memory:")),
    }

    @app.get("/health")
    def health() -> JSONResponse:
        detail = state["pipeline"].health()
        return JSONResponse(
            {
                "status": "ok",
                "detector": detail["detector"],
                "pose": detail["pose"],
                "describer": detail["describer"],
                "interaction": detail["interaction"],
                "depth": detail["depth"],
                "open_vocab": detail["open_vocab"],
                "frames": int(detail["frames"]),
                "store": state["store"].path,
            }
        )

    @app.websocket("/live")
    async def live(websocket: WebSocket) -> None:
        await LiveSession(websocket, state["pipeline"], state["store"]).run()

    @app.post("/api/analyze")
    async def analyze(payload: dict) -> JSONResponse:
        """Analyse one uploaded frame, for the non-live path."""
        import base64

        try:
            image = base64.b64decode(payload["jpeg"], validate=True)
        except Exception:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": "jpeg is not valid base64"}, status_code=400)
        width = int(payload.get("width", 640))
        height = int(payload.get("height", 480))
        try:
            geometry = FrameGeometry(
                frame_width=width, frame_height=height, video_width=width, video_height=height
            )
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        result = state["pipeline"].process(image, geometry, 0)
        return JSONResponse(
            {
                "ok": True,
                "present": result.present.model_dump(mode="json"),
                "events": [e.model_dump(mode="json") for e in result.events],
                "scene": {
                    "objects": [o.model_dump(mode="json") for o in result.scene_objects],
                    "edges": [e.model_dump(mode="json") for e in result.scene_edges],
                    "people": [p.model_dump(mode="json") for p in result.people],
                },
            }
        )

    # --- the label-later queue ---------------------------------------------

    @app.get("/api/queue")
    def queue(limit: int = 100) -> JSONResponse:
        """Everything the pipeline saw that nobody has named yet."""
        return JSONResponse(
            {
                "sightings": [
                    {
                        "id": s.id,
                        "seen_at": s.seen_at,
                        "label": s.label,
                        "display_name": s.display_name,
                        "confidence": s.confidence,
                        "box": s.box,
                        "reclassified": s.reclassified,
                    }
                    for s in state["store"].unlabelled(limit)
                ]
            }
        )

    @app.post("/api/queue/{sighting_id}/label")
    def label(sighting_id: int, payload: dict) -> JSONResponse:
        """Name a sighting. 409 when it was already named."""
        name = str(payload.get("name", "")).strip()
        if not name:
            return JSONResponse({"ok": False, "error": "a name is required"}, status_code=400)
        if not state["store"].label_sighting(sighting_id, name):
            return JSONResponse(
                {"ok": False, "error": "already labelled, or no such sighting"}, status_code=409
            )
        return JSONResponse({"ok": True})

    @app.delete("/api/queue/{sighting_id}")
    def discard(sighting_id: int) -> JSONResponse:
        state["store"].discard_sighting(sighting_id)
        return JSONResponse({"ok": True})

    @app.get("/api/sessions")
    def sessions(limit: int = 50) -> JSONResponse:
        return JSONResponse({"sessions": state["store"].sessions(limit)})

    @app.get("/api/facts/{subject}")
    def facts(subject: str, limit: int = 50) -> JSONResponse:
        return JSONResponse({"facts": state["store"].facts(subject, limit)})

    if FRONTEND_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            candidate = (FRONTEND_DIST / path).resolve()
            if path and candidate.is_file() and FRONTEND_DIST in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIST / "index.html")

    return app


app = create_app()
