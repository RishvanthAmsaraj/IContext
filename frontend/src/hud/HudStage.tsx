import { useEffect, useRef, useState, type CSSProperties } from "react";

import type { EventMessage } from "../api/contract";
import { DemoScene } from "./DemoScene";
import { DetectionTags } from "./DetectionTags";
import { STAGE_HEIGHT, STAGE_WIDTH, fitStage } from "./geometry";
import styles from "./HudStage.module.css";
import { InfoPanel } from "./InfoPanel";
import { LivePill } from "./LivePill";
import { DEMO_SCENE, useDemoTracks } from "./useDemoTracks";
import { useLiveSession } from "./useLiveSession";

interface HudStageProps {
  boxes: boolean;
  detail: boolean;
  mirror: boolean;
  /** Draw a fixed scene instead of opening the camera. */
  demo: boolean;
  /** Token overrides from the URL, spread onto the stage. */
  style: CSSProperties;
}

function describeEvent(event: EventMessage): string {
  switch (event.kind) {
    case "reclassify":
      return `${event.before} became ${event.after} (${event.reason})`;
    case "reidentify":
      return `picked up #${event.track_id} again`;
    case "unknown_object":
      return `unrecognised object${event.track_id !== null ? ` #${event.track_id}` : ""}`;
    case "arrived":
      return `${event.after ?? "something"} came into view`;
    case "departed":
      return `${event.before ?? "something"} left`;
  }
}

/**
 * The live view: a 1600x900 reference frame scaled to the viewport.
 *
 * Every position inside is in stage px, so the whole HUD scales as one frame
 * and no internal measurement drifts at any display size.
 */
export function HudStage({ boxes, detail, mirror, demo, style }: HudStageProps) {
  const viewportRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [fit, setFit] = useState({ scale: 1, left: 0, top: 0 });

  const session = useLiveSession(videoRef, mirror);
  const demoTracks = useDemoTracks();

  const live = demo ? !session.started : session.started;
  const tracks = demo ? demoTracks : session.tracks;
  const context = demo ? DEMO_SCENE.context : (session.present?.context ?? "");
  const objects = demo ? DEMO_SCENE.objects : (session.present?.objects ?? []);
  const people = demo ? DEMO_SCENE.people : (session.present?.people ?? []);
  const reads = demo ? DEMO_SCENE.reads : (session.present?.reads ?? []);

  // Driven by a ResizeObserver on the element, not window.resize, so a kiosk
  // shell or device emulation is caught too.
  useEffect(() => {
    const element = viewportRef.current;
    if (!element) return;
    const apply = () => {
      const next = fitStage(element.clientWidth, element.clientHeight);
      setFit((previous) =>
        previous.scale === next.scale && previous.left === next.left && previous.top === next.top
          ? previous
          : next,
      );
    };
    apply();
    const observer = new ResizeObserver(apply);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const recent = session.events.slice(-4).reverse();

  return (
    <div className={styles.viewport} ref={viewportRef}>
      <div
        className={styles.stage}
        data-hud-stage=""
        style={{
          ...style,
          transform: `translate(${fit.left}px, ${fit.top}px) scale(${fit.scale})`,
        }}
      >
        <video
          ref={videoRef}
          className={`${styles.video} ${mirror ? styles.mirror : ""}`}
          muted
          playsInline
          aria-label="Camera feed"
          hidden={demo}
        />
        {demo && <DemoScene />}
        {live && <DetectionTags tracks={tracks} boxes={boxes} detail={detail} />}
        {live && (
          <InfoPanel
            context={context}
            objects={objects}
            people={people}
            reads={reads}
            fps={demo ? 3.0 : session.fps}
            latencyMs={demo ? 12 : (session.present?.latency_ms ?? 0)}
            detections={tracks.length}
          />
        )}
        {live && !demo && (
          <div className={styles.log} aria-live="polite">
            {recent.map((event, index) => (
              <div key={`${event.ts}-${index}`} className={styles.logRow}>
                <span className={styles.logKind}>{event.kind}</span>
                <span>{describeEvent(event)}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {live && (
        <div
          className={styles.controls}
          style={{
            left: fit.left,
            top: fit.top,
            width: STAGE_WIDTH * fit.scale,
            height: STAGE_HEIGHT * fit.scale,
            ["--hud-scale" as string]: fit.scale,
          }}
        >
          <LivePill
            connected={demo || session.connected}
            camera={demo || session.camera}
            health={session.health}
          />
          {!demo && (
            <>
              <button
                type="button"
                className={styles.describeButton}
                onClick={session.describe}
                disabled={session.describing || !session.connected}
              >
                {session.describing ? "Describing..." : "Describe scene"}
              </button>
              <button type="button" className={styles.stopButton} onClick={session.stop}>
                Stop
              </button>
            </>
          )}
        </div>
      )}

      {!live && (
        <div className={styles.startWrap}>
          <h1 className={styles.startTitle}>See what the camera sees</h1>
          <p className={styles.startLead}>
            IContext detects and tracks objects, reads hand-object interaction, and explains the
            scene. Nothing leaves this machine.
          </p>
          {session.error && (
            <p className={styles.error} role="alert">
              {session.error}
            </p>
          )}
          <button type="button" className={styles.startButton} onClick={session.start}>
            Start the camera
          </button>
        </div>
      )}
    </div>
  );
}
