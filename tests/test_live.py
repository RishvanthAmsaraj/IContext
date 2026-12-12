"""The /live WebSocket contract: framing, pacing, and the never-silent rule.

These tests run the real session against a real socket, because the properties
that matter (one answer per frame, a slow server not stalling the client) only
exist across the wire.
"""

from __future__ import annotations

import base64
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from icontext.backend.app import create_app
from icontext.backend.perception.pipeline import Pipeline
from icontext.contract.fakes import FakeDetector, NullDetector


def jpeg(width: int = 640, height: int = 480) -> str:
    import cv2

    image = np.zeros((height, width, 3), np.uint8)
    image[:] = (40, 60, 80)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return base64.b64encode(buffer.tobytes()).decode()


@pytest.fixture
def client() -> TestClient:
    app = create_app(pipeline=Pipeline(detector=FakeDetector()))
    return TestClient(app)


def drain(websocket, limit: int = 12) -> list[dict]:
    """Read messages until one of the wanted type arrives or the limit is hit."""
    messages = []
    for _ in range(limit):
        messages.append(json.loads(websocket.receive_text()))
    return messages


def test_health_is_served(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["detector"] == "fake-1"


def test_every_frame_gets_exactly_one_present(client: TestClient):
    """The client counts frames in flight; an unanswered frame stalls it."""
    with client.websocket_connect("/live") as ws:
        ws.receive_text()  # health
        for i in range(5):
            ws.send_text(json.dumps({"type": "frame", "ts": i, "jpeg": jpeg()}))
            message = json.loads(ws.receive_text())
            while message["type"] != "present":
                message = json.loads(ws.receive_text())
            assert message["ts"] == i, "a present must answer the frame just sent"


def test_present_carries_the_geometry_the_boxes_were_measured_in(client: TestClient):
    with client.websocket_connect("/live") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "frame", "ts": 1, "jpeg": jpeg(800, 600)}))
        message = json.loads(ws.receive_text())
        while message["type"] != "present":
            message = json.loads(ws.receive_text())
        geometry = message["geometry"]
        assert geometry["frame_width"] == 640 and geometry["frame_height"] == 480


def test_detections_stay_inside_the_frame(client: TestClient):
    """A box that overhangs the edge cannot be drawn and must not reach the wire."""
    with client.websocket_connect("/live") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "frame", "ts": 1, "jpeg": jpeg()}))
        message = json.loads(ws.receive_text())
        while message["type"] != "present":
            message = json.loads(ws.receive_text())
        for detection in message["detections"]:
            box = detection["box"]
            assert box["x"] >= 0 and box["y"] >= 0
            assert box["width"] > 0 and box["height"] > 0
            assert box["x"] + box["width"] <= 640
            assert box["y"] + box["height"] <= 480


def test_a_bad_frame_gets_an_error_and_the_socket_survives(client: TestClient):
    """One unreadable frame must not end the session."""
    with client.websocket_connect("/live") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "frame", "ts": 1, "jpeg": "not-base64!!"}))
        message = json.loads(ws.receive_text())
        assert message["type"] == "error"
        assert "base64" in message["message"]

        ws.send_text(json.dumps({"type": "frame", "ts": 2, "jpeg": jpeg()}))
        message = json.loads(ws.receive_text())
        while message["type"] != "present":
            message = json.loads(ws.receive_text())
        assert message["ts"] == 2


def test_an_unknown_message_is_an_error_not_a_crash(client: TestClient):
    with client.websocket_connect("/live") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "nonsense"}))
        message = json.loads(ws.receive_text())
        assert message["type"] == "error"


def test_an_empty_frame_is_rejected(client: TestClient):
    with client.websocket_connect("/live") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "frame", "ts": 1, "jpeg": ""}))
        message = json.loads(ws.receive_text())
        assert message["type"] == "error"


def test_describe_without_a_describer_explains_itself(client: TestClient):
    """No VLM installed is a normal state, not a crash."""
    with client.websocket_connect("/live") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "describe", "detailed": True}))
        message = json.loads(ws.receive_text())
        assert message["type"] == "error"
        assert "describe" in message["message"]


def test_a_detector_that_throws_still_answers_the_frame():
    """A broken detector must not silence the socket."""

    class BrokenDetector:
        @property
        def spec(self):
            from icontext.contract.fakes import FAKE_SPEC

            return FAKE_SPEC

        def detect(self, image: bytes):
            raise RuntimeError("the detector is on fire")

    app: FastAPI = create_app(pipeline=Pipeline(detector=BrokenDetector()))
    with TestClient(app).websocket_connect("/live") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "frame", "ts": 1, "jpeg": jpeg()}))
        message = json.loads(ws.receive_text())
        while message["type"] != "present":
            message = json.loads(ws.receive_text())
        assert message["detections"] == []


def test_a_null_detector_produces_an_empty_present():
    app: FastAPI = create_app(pipeline=Pipeline(detector=NullDetector()))
    with TestClient(app).websocket_connect("/live") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "frame", "ts": 1, "jpeg": jpeg()}))
        message = json.loads(ws.receive_text())
        while message["type"] != "present":
            message = json.loads(ws.receive_text())
        assert message["detections"] == []
        assert message["objects"] == []


def test_analyze_endpoint_round_trips(client: TestClient):
    response = client.post(
        "/api/analyze", json={"jpeg": jpeg(), "width": 640, "height": 480}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["present"]["geometry"]["frame_width"] == 640


def test_analyze_rejects_a_bad_frame(client: TestClient):
    response = client.post("/api/analyze", json={"jpeg": "!!!", "width": 640, "height": 480})
    assert response.status_code == 400
    assert response.json()["ok"] is False
