import { Fragment, useLayoutEffect, useRef, type ReactNode } from "react";

import { STAGE_HEIGHT, STAGE_WIDTH, bracketBox } from "./geometry";
import styles from "./DetectionTags.module.css";
import type { TrackView } from "./tracker";

/** A tag sits this many box heights above the box. */
const LIFT = 0.18;
/** Keep a tag this far inside the frame: an object at the edge must not lose
 *  its label, which is the one thing the HUD exists to show. */
const EDGE = 8;

/**
 * Stage areas the HUD's own chrome occupies, in stage px. A tag that would land
 * inside one is moved below it rather than drawn underneath: the pill and the
 * panel are fixed furniture, and a label hidden behind them is a label lost.
 *
 * These are measured from the rendered pill and panel, not assumed: the pill's
 * width depends on which features are live, so a fixed guess goes stale.
 */
function measureReserved(): { left: number; top: number; right: number; bottom: number }[] {
  if (typeof document === "undefined") return [];
  const stage = document.querySelector("[data-hud-stage]");
  if (!stage) return [];
  const stageRect = stage.getBoundingClientRect();
  const scale = stageRect.width / STAGE_WIDTH;
  if (scale <= 0) return [];
  const areas = [];
  // The pill lives in the unscaled controls layer, so its rect is in screen px
  // while tags are in stage px; convert into stage space to compare.
  for (const selector of ['[data-hud-chrome="pill"]', '[data-hud-chrome="panel"]']) {
    const el = document.querySelector(selector);
    if (!el) continue;
    const r = el.getBoundingClientRect();
    areas.push({
      left: (r.left - stageRect.left) / scale - 8,
      top: (r.top - stageRect.top) / scale - 8,
      right: (r.right - stageRect.left) / scale + 8,
      bottom: (r.bottom - stageRect.top) / scale + 8,
    });
  }
  return areas;
}

interface StageTagProps {
  className: string;
  centerX: number;
  y: number;
  children: ReactNode;
}

/** A tag centred on `centerX` with its bottom edge at `y`, clamped into the frame. */
function StageTag({ className, centerX, y, children }: StageTagProps) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const width = el.offsetWidth;
    const height = el.offsetHeight;
    const left = Math.min(Math.max(centerX - width / 2, EDGE), STAGE_WIDTH - EDGE - width);
    let top = Math.min(Math.max(y - height, EDGE), STAGE_HEIGHT - EDGE - height);
    for (const area of measureReserved()) {
      const overlaps =
        left < area.right && left + width > area.left && top < area.bottom && top + height > area.top;
      if (overlaps) top = Math.min(area.bottom + 4, STAGE_HEIGHT - EDGE - height);
    }
    // Written directly rather than via transform: a transform under the stage's
    // scale would blur the pixel type.
    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
  });
  return (
    <div ref={ref} className={className}>
      {children}
    </div>
  );
}

interface DetectionTagsProps {
  tracks: TrackView[];
  /** Corner brackets on or off. */
  boxes: boolean;
  /** Show confidence and track ID under the label. */
  detail: boolean;
}

/**
 * A bracketed box per detection, with its label above.
 *
 * Only a `confirmed` detection gets its class name. A tentative one shows a
 * dimmed marker with no name: a guess must never look like a fact.
 */
export function DetectionTags({ tracks, boxes, detail }: DetectionTagsProps) {
  return tracks.map((track) => {
    const box = bracketBox(track.box);
    const centerX = box.x + box.width / 2;
    const confirmed = track.state === "confirmed";
    const tentative = track.state === "tentative";
    if (track.state === "unknown") return null;

    const label = confirmed ? track.displayName : "unsure";
    const confidence = Math.round(track.confidence * 100);
    const meta = track.reclassified
      ? `${confidence}% · was ${track.label ?? ""}`.trim()
      : `${confidence}%${track.trackId !== null ? ` · #${track.trackId}` : ""}`;

    return (
      <Fragment key={track.key}>
        {boxes && (
          <div
            className={`${styles.box} ${tentative ? styles.dim : ""}`}
            style={{ left: box.x, top: box.y, width: box.width, height: box.height }}
            aria-hidden="true"
          >
            <span className={`${styles.corner} ${styles.topLeft}`} />
            <span className={`${styles.corner} ${styles.topRight}`} />
            <span className={`${styles.corner} ${styles.bottomLeft}`} />
            <span className={`${styles.corner} ${styles.bottomRight}`} />
          </div>
        )}
        <StageTag
          className={`${styles.tag} ${tentative ? styles.tentative : ""} ${
            track.reclassified ? styles.reclassified : ""
          }`}
          centerX={centerX}
          y={box.y - LIFT * box.height}
        >
          {label}
        </StageTag>
        {detail && confirmed && (
          <StageTag className={`${styles.tag} ${styles.meta}`} centerX={centerX} y={box.y + box.height + 22}>
            {meta}
          </StageTag>
        )}
      </Fragment>
    );
  });
}
