"""IContext web dashboard server.

Serves the vision ops console: live annotated feed, detection telemetry,
rule-based scene context, and on-demand Florence-2 scene descriptions.

Usage:
    .venv/bin/python3 web/server.py              # http://localhost:8503
    .venv/bin/python3 web/server.py --port 8503
"""

from __future__ import annotations

import argparse
import io
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from flask import Flask, jsonify, request, render_template, send_file  # noqa: E402

import i_context as ic  # noqa: E402

app = Flask(__name__, template_folder="templates", static_folder="static")

STREAM_MAX_WIDTH = 1100
JPEG_QUALITY = 82


# ---------------------------------------------------------------------------
# Shared hub: the latest frame + analysis state, guarded by a lock.
# ---------------------------------------------------------------------------
class Hub:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.stop_flag = False
        self.thread = None
        self.mode = None  # 'webcam' | 'video' | 'image'
        self.fps = 0.0
        self.jpeg = None                # latest annotated frame (live)
        self.result_jpeg = None         # annotated result (image mode)
        self.raw_frame = None           # unannotated frame for VLM captioning
        self.context = ""
        self.caption = None
        self.caption_status = "idle"    # idle | working | done
        self.detections = []
        self.objects = []
        self.frame_w = 0
        self.frame_h = 0
        self.error = None

    def set_frame(self, jpeg, frame_w, frame_h):
        with self.lock:
            self.jpeg = jpeg
            self.frame_w = frame_w
            self.frame_h = frame_h

    def snapshot(self):
        with self.lock:
            return {
                "running": self.running,
                "mode": self.mode,
                "fps": self.fps,
                "has_feed": self.jpeg is not None,
                "has_result": self.result_jpeg is not None,
                "context": self.context,
                "caption": self.caption,
                "caption_status": self.caption_status,
                "detections": list(self.detections),
                "objects": list(self.objects),
                "frame_w": self.frame_w,
                "frame_h": self.frame_h,
                "events": list(ic.EVENT_LOG[-40:]),
                "error": self.error,
            }


hub = Hub()


# ---------------------------------------------------------------------------
# Live capture loop (webcam or video file) — runs in a background thread.
# ---------------------------------------------------------------------------
def live_loop(mode: str, path: str | None):
    ic.TELEMETRY_ENABLED = True
    with hub.lock:
        hub.stop_flag = False
        hub.running = True
        hub.mode = mode
        hub.error = None
        hub.caption = None
        hub.caption_status = "idle"

    cap = None
    try:
        if mode == "video":
            cap = cv2.VideoCapture(str(path))
        else:
            cap = cv2.VideoCapture(ic.CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            with hub.lock:
                hub.error = f"Could not open {'video file' if mode == 'video' else 'webcam'}"
            return

        tracked: dict = {}
        votes: dict = {}
        t0 = time.time()
        frames = 0
        while not hub.stop_flag:
            ok, frame = cap.read()
            if not ok:
                break

            # Reconcile tracking (same as CLI live mode)
            current_ids = set(tracked.keys())
            tracked, votes = ic.reconcile_tracking(current_ids, tracked, votes)

            processed, context, _objects, tracked, votes = ic.process_frame(
                frame, tracked, votes
            )

            # Downscale for streaming, keep aspect
            scale = min(1.0, STREAM_MAX_WIDTH / processed.shape[1])
            if scale < 1.0:
                processed = cv2.resize(
                    processed, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_AREA,
                )

            ok, buf = cv2.imencode(
                ".jpg", processed, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )
            if not ok:
                continue

            frames += 1
            if frames % 24 == 0:
                elapsed = time.time() - t0
                if elapsed > 0:
                    with hub.lock:
                        hub.fps = round(frames / elapsed, 1)
                t0 = time.time()
                frames = 0

            with hub.lock:
                hub.jpeg = buf.tobytes()
                hub.frame_w = processed.shape[1]
                hub.frame_h = processed.shape[0]
                hub.context = context
                hub.detections = list(ic.LAST_FRAME_INFO.get("detections", []))
                hub.objects = list(ic.LAST_FRAME_INFO.get("objects", []))
                hub.raw_frame = frame  # unannotated, for VLM on demand
    except Exception as exc:  # noqa: BLE001
        with hub.lock:
            hub.error = str(exc)
    finally:
        if cap is not None:
            cap.release()
        ic.TELEMETRY_ENABLED = False
        with hub.lock:
            hub.running = False
            hub.thread = None


# ---------------------------------------------------------------------------
# Florence-2 captioning (on demand, in a worker thread — it is slow on CPU).
# ---------------------------------------------------------------------------
def caption_worker(frame):
    with hub.lock:
        hub.caption_status = "working"
    try:
        describer = ic.get_scene_describer()
        if not describer:
            raise RuntimeError("Florence-2 unavailable")
        caption = describer.get_caption(frame, detailed=True)
        with hub.lock:
            hub.caption = caption
            hub.caption_status = "done"
    except Exception as exc:  # noqa: BLE001
        with hub.lock:
            hub.caption = None
            hub.caption_status = "idle"
            hub.error = f"Caption failed: {exc}"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    return jsonify(hub.snapshot())


@app.route("/api/frame")
def api_frame():
    with hub.lock:
        jpeg = hub.jpeg
    if jpeg is None:
        return jsonify({"error": "no live frame"}), 404
    return send_file(io.BytesIO(jpeg), mimetype="image/jpeg")


@app.route("/api/result")
def api_result():
    with hub.lock:
        jpeg = hub.result_jpeg
    if jpeg is None:
        return jsonify({"error": "no result image"}), 404
    return send_file(io.BytesIO(jpeg), mimetype="image/jpeg")


@app.route("/api/live", methods=["POST"])
def api_live():
    data = request.get_json(silent=True) or {}
    action = data.get("action", "start")
    mode = data.get("mode", "webcam")
    path = data.get("path")

    if action == "stop":
        with hub.lock:
            hub.stop_flag = True
        return jsonify({"ok": True})

    if hub.running:
        return jsonify({"ok": False, "error": "a live session is already running"}), 409

    if mode not in ("webcam", "video"):
        return jsonify({"ok": False, "error": "mode must be webcam or video"}), 400
    if mode == "video" and not path:
        return jsonify({"ok": False, "error": "path is required for video mode"}), 400

    with hub.lock:
        hub.thread = threading.Thread(
            target=live_loop, args=(mode, path), daemon=True, name="ic-live"
        )
        hub.thread.start()
    return jsonify({"ok": True})


@app.route("/api/image", methods=["POST"])
def api_image():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "no file uploaded"}), 400
    f = request.files["file"]
    raw = f.read()
    if not raw:
        return jsonify({"ok": False, "error": "empty upload"}), 400

    arr = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"ok": False, "error": "unreadable image"}), 400

    ic.TELEMETRY_ENABLED = True
    try:
        processed, context, objects, _state, _votes = ic.process_frame(frame, {}, {})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(exc)}), 500
    finally:
        ic.TELEMETRY_ENABLED = False

    scale = min(1.0, STREAM_MAX_WIDTH / processed.shape[1])
    if scale < 1.0:
        processed = cv2.resize(processed, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", processed,
                           [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

    with hub.lock:
        hub.result_jpeg = buf.tobytes()
        hub.raw_frame = frame
        hub.mode = "image"
        hub.running = False
        hub.jpeg = None
        hub.caption = None
        hub.caption_status = "idle"
        hub.error = None
        info = dict(ic.LAST_FRAME_INFO)
        hub.context = context
        hub.detections = list(info.get("detections", []))
        hub.objects = list(objects)

    return jsonify({
        "ok": True,
        "context": context,
        "objects": objects,
        "detections": info.get("detections", []),
        "person_states": info.get("person_states", []),
    })


@app.route("/api/caption", methods=["POST"])
def api_caption():
    with hub.lock:
        if hub.caption_status == "working":
            return jsonify({"ok": False, "error": "caption already in progress"}), 409
        frame = hub.raw_frame
    if frame is None:
        return jsonify({"ok": False, "error": "no frame available — analyze something first"}), 400
    threading.Thread(target=caption_worker, args=(frame,), daemon=True,
                     name="ic-caption").start()
    return jsonify({"ok": True})


def main():
    parser = argparse.ArgumentParser(description="IContext web dashboard")
    parser.add_argument("--port", type=int, default=8503)
    args = parser.parse_args()
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
