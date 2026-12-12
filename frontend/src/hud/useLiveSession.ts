/**
 * The live view's connection: camera frames out, detections back.
 *
 * Frame pacing is the part that matters. One frame goes out at a time, a
 * bounded number may be awaiting an answer, and a frame that is never answered
 * is dropped after a timeout. Without those three rules a slow server makes the
 * client queue frames forever and fall further behind every second.
 */

import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";

import { liveUrl } from "../api/client";
import type {
  Detection,
  EventMessage,
  FrameGeometry,
  HealthMessage,
  PresentMessage,
  ServerMessage,
} from "../api/contract";
import { frameToStage } from "./geometry";
import { useDetectionTracks, type DetectionSnapshot, type TrackView } from "./tracker";

const VIDEO_CONSTRAINTS: MediaTrackConstraints = { width: { ideal: 1280 }, height: { ideal: 720 } };
const FRAME_WIDTH = 640;
const JPEG_QUALITY = 0.7;
/** About 3 frames a second; the next goes out after the last one's answer. */
const FRAME_INTERVAL_MS = 333;
/** A frame unanswered this long lets another go out. */
const FRAME_TIMEOUT_MS = 2000;
/** Never more than this many frames awaiting a `present`. */
const MAX_FRAMES_IN_FLIGHT = 2;

export interface LiveSession {
  started: boolean;
  /** Must be called from a click: the camera prompt needs a user gesture. */
  start(): void;
  stop(): void;
  connected: boolean;
  camera: boolean;
  detections: DetectionSnapshot | null;
  present: PresentMessage | null;
  events: EventMessage[];
  health: HealthMessage | null;
  error: string | null;
  tracks: TrackView[];
  fps: number;
  describe(): void;
  describing: boolean;
}

async function askCamera(): Promise<MediaStream | null> {
  try {
    return await navigator.mediaDevices.getUserMedia({ video: VIDEO_CONSTRAINTS });
  } catch (error) {
    console.warn("IContext live: no camera", error);
    return null;
  }
}

function stopStream(stream: MediaStream | null) {
  stream?.getTracks().forEach((track) => track.stop());
}

export function useLiveSession(videoRef: RefObject<HTMLVideoElement | null>, mirror: boolean): LiveSession {
  const [started, setStarted] = useState(false);
  const [camera, setCamera] = useState<MediaStream | null>(null);
  const [open, setOpen] = useState(false);
  const [detections, setDetections] = useState<DetectionSnapshot | null>(null);
  const [present, setPresent] = useState<PresentMessage | null>(null);
  const [events, setEvents] = useState<EventMessage[]>([]);
  const [health, setHealth] = useState<HealthMessage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fps, setFps] = useState(0);
  const [describing, setDescribing] = useState(false);

  const socket = useRef<WebSocket | null>(null);
  const alive = useRef(true);
  const startedOnce = useRef(false);
  const mirrorRef = useRef(mirror);
  /** Frames awaiting their `present`, oldest first. The server answers in order,
   *  so each present's boxes are in the pixels of the frame at the queue head. */
  const inFlight = useRef<(FrameGeometry & { sentAt: number })[]>([]);
  const lastGeometry = useRef<FrameGeometry | null>(null);
  const answered = useRef(0);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  useEffect(() => {
    mirrorRef.current = mirror;
  }, [mirror]);

  const onMessage = useCallback((message: ServerMessage) => {
    switch (message.type) {
      case "present": {
        const geometry = inFlight.current.shift() ?? lastGeometry.current;
        lastGeometry.current = geometry;
        answered.current += 1;
        const stage: Detection[] = geometry
          ? message.detections.map((d) => ({
              ...d,
              box: frameToStage(d.box, geometry, mirrorRef.current),
            }))
          : [];
        setDetections({
          detections: stage.map((d) => ({
            box: d.box,
            state: d.state,
            trackId: d.track_id,
            label: d.label,
            displayName: d.display_name,
            confidence: d.confidence,
            reclassified: d.reclassified,
            interaction: d.interaction,
          })),
          at: performance.now(),
        });
        setPresent(message);
        break;
      }
      case "event":
        setEvents((previous) => [...previous.slice(-49), message]);
        break;
      case "caption":
        setDescribing(!message.final);
        setPresent((previous) => (previous ? { ...previous, context: message.text } : previous));
        break;
      case "health":
        setHealth(message);
        break;
      case "error":
        setError(message.message);
        if (message.fatal) setStarted(false);
        break;
      case "session_saved":
        break;
    }
  }, []);

  const url = useMemo(() => (started ? liveUrl() : null), [started]);

  useEffect(() => {
    if (!url) return;
    const ws = new WebSocket(url);
    socket.current = ws;
    ws.onopen = () => setOpen(true);
    ws.onclose = () => setOpen(false);
    ws.onerror = () => setError("the live connection dropped");
    ws.onmessage = (event) => {
      try {
        onMessage(JSON.parse(event.data) as ServerMessage);
      } catch {
        setError("the server sent something unreadable");
      }
    };
    return () => {
      ws.close();
      socket.current = null;
      setOpen(false);
    };
  }, [url, onMessage]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !camera) return;
    video.srcObject = camera;
    video.play().catch(() => {
      /* autoplay of a muted inline video is allowed; a failure means the stream went away */
    });
    return () => {
      video.srcObject = null;
    };
  }, [camera, videoRef]);

  // Frames: one in flight at a time, about 3 a second, 640px wide JPEG.
  useEffect(() => {
    if (!camera || !open) return;
    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d");
    if (!context) return;
    inFlight.current = [];
    let lastSent = 0;
    const timer = window.setInterval(() => {
      const video = videoRef.current;
      const ws = socket.current;
      if (!video || !ws || ws.readyState !== WebSocket.OPEN) return;
      if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth) return;
      const now = performance.now();
      const queue = inFlight.current;
      // A frame the server never answered would otherwise wait here forever.
      while (queue.length > 0 && now - queue[0].sentAt >= FRAME_TIMEOUT_MS) queue.shift();
      if (queue.length >= MAX_FRAMES_IN_FLIGHT) return;
      if (now - lastSent < FRAME_INTERVAL_MS) return;

      const geometry: FrameGeometry = {
        frame_width: FRAME_WIDTH,
        frame_height: Math.round((FRAME_WIDTH * video.videoHeight) / video.videoWidth),
        video_width: video.videoWidth,
        video_height: video.videoHeight,
      };
      canvas.width = geometry.frame_width;
      canvas.height = geometry.frame_height;
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL("image/jpeg", JPEG_QUALITY);
      const jpeg = dataUrl.slice(dataUrl.indexOf(",") + 1);
      ws.send(JSON.stringify({ type: "frame", ts: Date.now(), jpeg }));
      queue.push({ ...geometry, sentAt: now });
      lastSent = now;
    }, 50);
    return () => window.clearInterval(timer);
  }, [camera, open, videoRef]);

  // A rolling frames-per-second read, so the pill shows real throughput.
  useEffect(() => {
    const timer = window.setInterval(() => {
      setFps(answered.current / 3);
      answered.current = 0;
    }, 3000);
    return () => window.clearInterval(timer);
  }, []);

  const start = useCallback(() => {
    if (startedOnce.current) return;
    startedOnce.current = true;
    setError(null);
    setStarted(true);
    void askCamera().then((stream) => {
      if (!alive.current) {
        stopStream(stream);
        return;
      }
      if (stream === null) {
        setError("the camera was refused or is unavailable");
        return;
      }
      setCamera(stream);
    });
  }, []);

  const stop = useCallback(() => {
    setStarted(false);
    setCamera((current) => {
      stopStream(current);
      return null;
    });
    setDetections(null);
    setPresent(null);
    startedOnce.current = false;
  }, []);

  const describe = useCallback(() => {
    const ws = socket.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    setDescribing(true);
    ws.send(JSON.stringify({ type: "describe", detailed: true }));
  }, []);

  const tracks = useDetectionTracks(detections);

  return {
    started,
    start,
    stop,
    connected: open,
    camera: camera !== null,
    detections,
    present,
    events,
    health,
    error,
    tracks,
    fps,
    describe,
    describing,
  };
}
