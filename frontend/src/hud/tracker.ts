/**
 * Smooth tracking for the HUD.
 *
 * Detections arrive a few times a second; the tags follow them every animation
 * frame, easing toward the latest box so they glide instead of jumping. Without
 * this the overlay teleports at the detector's rate and reads as broken even
 * when the detections are right.
 *
 * Adapted from the "Name Tags" HUD tracker (MIT, Copyright (c) 2026 Edrich
 * Silva). See NOTICE.
 */

import { useEffect, useRef, useState } from "react";

import type { Box, DetectionState } from "../api/contract";

/** One detection in stage px. */
export interface StageDetection {
  box: Box;
  state: DetectionState;
  trackId: number | null;
  label: string;
  displayName: string;
  confidence: number;
  reclassified: boolean;
  interaction: string | null;
}

export interface DetectionSnapshot {
  detections: StageDetection[];
  /** performance.now() when the snapshot arrived. */
  at: number;
}

interface Track {
  key: number;
  trackId: number | null;
  target: StageDetection;
  current: Box;
  lastSeen: number;
  /** Snapshots in a row this track was missing from. */
  missed: number;
}

/** What gets drawn: a track's smoothed box and its latest details. */
export interface TrackView {
  key: number;
  trackId: number | null;
  state: DetectionState;
  box: Box;
  /** What the detector called it, which differs from displayName once reclassified. */
  label: string;
  displayName: string;
  confidence: number;
  reclassified: boolean;
  interaction: string | null;
}

/** A track continues if its centre is within this many box widths. */
const MATCH_DISTANCE = 0.6;
/** A track missing from this many snapshots in a row is gone. */
const MAX_MISSED = 4;
/** If snapshots stop arriving, tracks go after this long: a slow or dead server
 *  must not freeze stale tags on the screen. */
const TRACK_TTL_MS = 4000;
const SMOOTHING_MS = 120;
const SIDES = ["x", "y", "width", "height"] as const;

let nextKey = 1;

function center(box: Box): [number, number] {
  return [box.x + box.width / 2, box.y + box.height / 2];
}

/** Match detections to tracks: the same track ID first, then the nearest centre. */
function updateTracks(tracks: Track[], detections: StageDetection[], now: number): Track[] {
  const free = new Set(tracks);
  const pairs: [StageDetection, Track | undefined][] = [];
  const rest: StageDetection[] = [];
  for (const detection of detections) {
    const same =
      detection.trackId === null
        ? undefined
        : [...free].find((t) => t.trackId === detection.trackId);
    if (same) {
      free.delete(same);
      pairs.push([detection, same]);
    } else {
      rest.push(detection);
    }
  }
  for (const detection of rest) {
    const [dx, dy] = center(detection.box);
    let nearest: Track | undefined;
    let nearestDistance = MATCH_DISTANCE * detection.box.width;
    for (const track of free) {
      const [tx, ty] = center(track.target.box);
      const distance = Math.hypot(tx - dx, ty - dy);
      if (distance < nearestDistance) {
        nearest = track;
        nearestDistance = distance;
      }
    }
    if (nearest) free.delete(nearest);
    pairs.push([detection, nearest]);
  }
  const seen = pairs.map(([detection, track]): Track => {
    if (!track) {
      return {
        key: nextKey++,
        trackId: detection.trackId,
        target: detection,
        current: { ...detection.box },
        lastSeen: now,
        missed: 0,
      };
    }
    track.trackId = detection.trackId;
    track.target = detection;
    track.lastSeen = now;
    track.missed = 0;
    return track;
  });
  // Counted per snapshot, not per second: a slow server must not make every
  // tag blink out.
  const kept = [...free].filter((track) => ++track.missed < MAX_MISSED);
  return [...seen, ...kept];
}

/** Ease every track toward its target; true if anything moved. */
function stepTracks(tracks: Track[], dt: number): boolean {
  const k = 1 - Math.exp(-dt / SMOOTHING_MS);
  let moved = false;
  for (const track of tracks) {
    for (const side of SIDES) {
      const gap = track.target.box[side] - track.current[side];
      if (gap === 0) continue;
      moved = true;
      track.current[side] = Math.abs(gap) < 0.05 ? track.target.box[side] : track.current[side] + gap * k;
    }
  }
  return moved;
}

function viewsOf(tracks: Track[]): TrackView[] {
  return tracks.map((t) => ({
    key: t.key,
    trackId: t.trackId,
    state: t.target.state,
    box: { ...t.current },
    label: t.target.label,
    displayName: t.target.displayName,
    confidence: t.target.confidence,
    reclassified: t.target.reclassified,
    interaction: t.target.interaction,
  }));
}

/** The smoothed boxes for the latest snapshot; re-renders only while something moves. */
export function useDetectionTracks(snapshot: DetectionSnapshot | null): TrackView[] {
  // Seeded from the first snapshot so a fixed scene is right on the first paint.
  const [initial] = useState(() => (snapshot ? updateTracks([], snapshot.detections, snapshot.at) : []));
  const tracks = useRef<Track[]>(initial);
  const [views, setViews] = useState<TrackView[]>(() => viewsOf(initial));

  useEffect(() => {
    if (!snapshot) return;
    tracks.current = updateTracks(tracks.current, snapshot.detections, snapshot.at);
    setViews(viewsOf(tracks.current));
  }, [snapshot]);

  useEffect(() => {
    let frame = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const count = tracks.current.length;
      tracks.current = tracks.current.filter((t) => now - t.lastSeen <= TRACK_TTL_MS);
      const moved = stepTracks(tracks.current, Math.max(0, now - last));
      last = now;
      if (moved || tracks.current.length !== count) setViews(viewsOf(tracks.current));
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, []);

  return views;
}
