"""An in-memory server that speaks the whole contract.

No database, no models, no network. It exists so the frontend can be built and
tested without installing anything heavy, and so the contract can be exercised
in CI in seconds.

    uv run uvicorn icontext.mock.app:app --port 8000
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import struct
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import TypeAdapter, ValidationError

from ..backend.perception.pipeline import Pipeline
from ..contract import (
    CaptionMessage,
    ClientMessage,
    ErrorMessage,
    FrameGeometry,
    HealthMessage,
    ServerMessage,
    SessionSavedMessage,
)
from ..contract.fakes import FakeDetector

app = FastAPI(title="IContext mock", version="0.2.0")

_client: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)
_server: TypeAdapter[ServerMessage] = TypeAdapter(ServerMessage)

# One pipeline for the whole mock: state persists across connections, which is
# what makes the fake tracker behave like the real one.
_pipeline = Pipeline(detector=FakeDetector())

_CAPTIONS = [
    "There is a white desk in a room. There is a black laptop on top of the desk.",
    "A person is sitting at a desk with a laptop and a cup in front of them.",
    "A room with a window, a desk, and several objects on the desk surface.",
]


def _caption_for(image: bytes) -> str:
    """A stable caption for a given frame, so the mock is deterministic."""
    (index,) = struct.unpack(">I", hashlib.sha256(image).digest()[:4])
    return _CAPTIONS[index % len(_CAPTIONS)]


@app.get("/health")
def health() -> dict:
    detail = _pipeline.health()
    return {
        "status": "ok",
        "detector": detail["detector"],
        "pose": "off",
        "describer": "mock",
        "interaction": detail["interaction"],
        "frames": int(detail["frames"]),
    }


@app.websocket("/live")
async def live(websocket: WebSocket) -> None:
    await websocket.accept()
    started = time.monotonic()
    events = 0
    last_image: bytes | None = None

    async def send(message: ServerMessage) -> None:
        await websocket.send_text(_server.dump_json(message).decode())

    await send(
        HealthMessage(detector="fake-1", pose="off", describer="mock", captions="on", detail={})
    )
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                message = _client.validate_json(raw)
            except ValidationError as exc:
                await send(ErrorMessage(message=f"unrecognised message: {exc.errors()[0]['msg']}"))
                continue

            if message.type == "frame":
                try:
                    image = base64.b64decode(message.jpeg, validate=True)
                except Exception:  # noqa: BLE001
                    await send(ErrorMessage(message="frame is not valid base64"))
                    continue
                last_image = image
                geometry = FrameGeometry(
                    frame_width=640, frame_height=480, video_width=640, video_height=480
                )
                result = _pipeline.process(image, geometry, message.ts)
                await send(result.present)
                for event in result.events:
                    events += 1
                    await send(event)

            elif message.type == "describe":
                if last_image is None:
                    await send(ErrorMessage(message="no frame has been sent yet"))
                    continue
                await send(CaptionMessage(text="", final=False))
                caption = _caption_for(last_image)
                from ..backend.context.describer import objects_from_caption

                await send(
                    CaptionMessage(
                        text=caption, final=True, objects=objects_from_caption(caption)
                    )
                )

            elif message.type == "end_session":
                break
    except WebSocketDisconnect:
        pass
    finally:
        # Read the frame count before resetting, or the close message always
        # reports zero.
        frames = _pipeline.frames
        _pipeline.reset()
        # The socket may already be gone; the close message is best-effort.
        with contextlib.suppress(Exception):
            await send(
                SessionSavedMessage(
                    frames=frames,
                    events=events,
                    duration_s=round(time.monotonic() - started, 1),
                )
            )


@app.post("/api/analyze")
async def analyze(payload: dict) -> dict:
    try:
        image = base64.b64decode(payload["jpeg"], validate=True)
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": "jpeg is not valid base64"}
    width = int(payload.get("width", 640))
    height = int(payload.get("height", 480))
    geometry = FrameGeometry(
        frame_width=width, frame_height=height, video_width=width, video_height=height
    )
    result = _pipeline.process(image, geometry, 0)
    return {
        "ok": True,
        "present": result.present.model_dump(mode="json"),
        "events": [e.model_dump(mode="json") for e in result.events],
    }


@app.get("/api/queue")
def queue() -> dict:
    """The label-later queue is empty in the mock."""
    return {"sightings": []}