"""The /live session: one WebSocket, one pipeline, one writer.

Three rules make this survive a slow or broken client:

* Every frame gets exactly one `present` back, even when the detector throws.
  The client counts frames in flight and would stall otherwise.
* All outbound messages drain through a single queue task, so two producers
  (a frame reply and a caption) can never interleave mid-message.
* Heavy work runs off the event loop, so a slow frame does not block the socket.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import time
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import TypeAdapter, ValidationError

from ..contract import (
    CaptionMessage,
    ClientMessage,
    ErrorMessage,
    FrameGeometry,
    FrameMessage,
    HealthMessage,
    PresentMessage,
    ServerMessage,
    SessionSavedMessage,
)
from .perception.pipeline import Pipeline
from .store import Store

log = logging.getLogger(__name__)

_client_adapter: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)
_server_adapter: TypeAdapter[ServerMessage] = TypeAdapter(ServerMessage)

# A frame larger than this is rejected before it reaches the detector. A 640px
# JPEG is ~40 KB; anything past 8 MB is a client bug, not a camera.
MAX_FRAME_BYTES = 8 * 1024 * 1024
# No message for this long ends the session.
IDLE_SECONDS = 120.0


class LiveSession:
    """One connection's worth of state."""

    def __init__(self, websocket: WebSocket, pipeline: Pipeline, store: Store | None = None) -> None:
        self._ws = websocket
        self._pipeline = pipeline
        self._store = store
        self._outbound: asyncio.Queue[ServerMessage] = asyncio.Queue()
        self._writer: asyncio.Task[None] | None = None
        self._started = time.monotonic()
        self._last_message = time.monotonic()
        self._events = 0
        self._last_image: bytes | None = None
        self._geometry: FrameGeometry | None = None
        self._session_id: int | None = None
        # Sightings already written this session, keyed by track ID. Without
        # this a 3 fps stream would write 180 identical rows a minute.
        self._recorded: set[tuple[int | None, str]] = set()

    async def run(self) -> None:
        await self._ws.accept()
        self._writer = asyncio.create_task(self._drain())
        if self._store is not None:
            self._session_id = self._store.start_session(self._pipeline.spec.model)
        try:
            await self._send(_health(self._pipeline))
            while True:
                if time.monotonic() - self._last_message > IDLE_SECONDS:
                    log.info("live session idle for %.0fs, closing", IDLE_SECONDS)
                    break
                try:
                    raw = await asyncio.wait_for(self._ws.receive_text(), timeout=10.0)
                except TimeoutError:
                    continue
                self._last_message = time.monotonic()
                await self._handle(raw)
        except WebSocketDisconnect:
            log.info("live client disconnected")
        except Exception as exc:  # noqa: BLE001 - the session must close cleanly
            log.warning("live session failed: %s", exc)
        finally:
            await self._close()

    async def _handle(self, raw: str) -> None:
        try:
            message = _client_adapter.validate_json(raw)
        except ValidationError as exc:
            await self._send(
                ErrorMessage(message=f"unrecognised message: {exc.errors()[0]['msg']}")
            )
            return

        if isinstance(message, FrameMessage):
            await self._on_frame(message)
        elif message.type == "describe":
            await self._on_describe(message.detailed)
        elif message.type == "end_session":
            raise WebSocketDisconnect(code=1000)

    async def _on_frame(self, message: FrameMessage) -> None:
        try:
            image = base64.b64decode(message.jpeg, validate=True)
        except Exception:  # noqa: BLE001
            await self._send(ErrorMessage(message="frame is not valid base64"))
            return
        if not image:
            await self._send(ErrorMessage(message="frame was empty"))
            return
        if len(image) > MAX_FRAME_BYTES:
            await self._send(
                ErrorMessage(message=f"frame is {len(image)} bytes, over the {MAX_FRAME_BYTES} limit")
            )
            return

        self._last_image = image
        # The client sends its own frame size; without one the boxes cannot be
        # mapped onto the video, so fall back to a square-free default.
        geometry = self._geometry or FrameGeometry(
            frame_width=640, frame_height=480, video_width=640, video_height=480
        )
        result = await asyncio.to_thread(self._pipeline.process, image, geometry, message.ts)
        self._events += len(result.events)
        await self._send(result.present)
        for event in result.events:
            await self._send(event)
        self._record(result.present)

    async def _on_describe(self, detailed: bool) -> None:
        if self._pipeline.describer is None:
            await self._send(
                ErrorMessage(message="no scene describer is installed; install the 'describe' extra")
            )
            return
        if self._last_image is None:
            await self._send(ErrorMessage(message="no frame has been sent yet"))
            return
        image = self._last_image
        await self._send(CaptionMessage(text="", final=False))
        try:
            text, objects = await asyncio.to_thread(self._pipeline.describe, image, detailed)
        except Exception as exc:  # noqa: BLE001
            log.warning("describe failed: %s", exc)
            await self._send(ErrorMessage(message=f"scene description failed: {exc}"))
            return
        await self._send(CaptionMessage(text=text, final=True, objects=objects))

    def _record(self, present: PresentMessage) -> None:
        """Write each newly seen object to the label-later queue.

        Only the first sighting of a given (track, label) is written. A stream
        at three frames a second would otherwise produce 180 identical rows a
        minute and bury the queue.
        """
        if self._store is None or self._session_id is None:
            return
        for detection in present.detections:
            key = (detection.track_id, detection.display_name)
            if key in self._recorded:
                continue
            self._recorded.add(key)
            self._store.add_sighting(
                session_id=self._session_id,
                label=detection.label,
                display_name=detection.display_name,
                confidence=detection.confidence,
                box=detection.box.model_dump(),
                reclassified=detection.reclassified,
            )

    async def _send(self, message: ServerMessage) -> None:
        await self._outbound.put(message)

    async def _drain(self) -> None:
        """The only writer. Serialises every outbound message."""
        while True:
            message = await self._outbound.get()
            try:
                await self._ws.send_text(_server_adapter.dump_json(message).decode())
            except Exception:  # noqa: BLE001 - the socket is gone; the reader will notice
                return

    async def _close(self) -> None:
        if self._writer is not None:
            self._writer.cancel()
        # The socket may already be gone; the close message is best-effort.
        with contextlib.suppress(Exception):
            await self._ws.send_text(
                _server_adapter.dump_json(
                    SessionSavedMessage(
                        frames=self._pipeline.frames,
                        events=self._events,
                        duration_s=round(time.monotonic() - self._started, 1),
                    )
                ).decode()
            )
        if self._store is not None and self._session_id is not None:
            self._store.end_session(self._session_id, self._pipeline.frames)
        self._pipeline.reset()


def _health(pipeline: Pipeline) -> HealthMessage:
    detail = pipeline.health()
    return HealthMessage(
        detector=detail["detector"],
        pose=detail["pose"],
        describer=detail["describer"],
        captions="on" if detail["describer"] != "off" else "off",
        detail=detail,
    )


def client_message_from_dict(payload: dict[str, Any]) -> ClientMessage:
    """Parse a client payload. Used by the session and by tests."""
    return _client_adapter.validate_python(payload)
