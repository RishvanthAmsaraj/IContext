import type { HealthMessage } from "../api/contract";
import styles from "./LivePill.module.css";

interface LivePillProps {
  connected: boolean;
  camera: boolean;
  health: HealthMessage | null;
}

interface Feature {
  label: string;
  on: boolean;
}

function isLive(value: string | undefined): boolean {
  return Boolean(value) && value !== "off";
}

/** The status pill: connected, and which pipeline stages are actually running. */
export function LivePill({ connected, camera, health }: LivePillProps) {
  const features: Feature[] = [
    { label: "Detect", on: Boolean(health?.detector) },
    { label: "Pose", on: isLive(health?.pose) },
    { label: "Describe", on: isLive(health?.describer) },
    { label: "Camera", on: camera },
  ];
  return (
    <div className={styles.pill} data-hud-chrome="pill">
      <span className={`${styles.dot} ${connected ? "" : styles.idle}`} aria-hidden="true" />
      <span role="status">{connected ? "LIVE" : "CONNECTING"}</span>
      <span className={styles.divider} aria-hidden="true" />
      {features.map((feature) => (
        <span key={feature.label} className={`${styles.item} ${feature.on ? "" : styles.off}`}>
          {feature.label}
          {!feature.on && <span className="visually-hidden"> (off)</span>}
        </span>
      ))}
    </div>
  );
}
