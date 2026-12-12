"""The FastAPI app.

Serves the API, the /live WebSocket, and (when built) the frontend, from one
origin, so the browser never needs a second host or a CORS grant.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..contract import Box, Detection, DetectionState, FrameGeometry
from ..contract.fakes import FakeDetector
from .live import LiveSession
from .perception.pipeline import Pipeline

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

    return Pipeline(
        detector=detector,
        pose=pose,
        describer=describer,
        interaction=InteractionEngine() if pose is not None else None,
    )


def create_app(detector_name: str = "auto", pipeline: Pipeline | None = None) -> FastAPI:
    """Build the app. Pass a `pipeline` to control exactly what runs (tests do)."""
    app = FastAPI(title="IContext", version="0.2.0")
    state = {"pipeline": pipeline if pipeline is not None else build_pipeline(detector_name)}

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
                "frames": int(detail["frames"]),
            }
        )

    @app.websocket("/live")
    async def live(websocket: WebSocket) -> None:
        await LiveSession(websocket, state["pipeline"]).run()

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
            }
        )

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
