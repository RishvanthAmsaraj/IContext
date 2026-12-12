import type { PersonRead, PersonState } from "../api/contract";
import styles from "./InfoPanel.module.css";
import { PersonReads } from "./PersonReads";

interface InfoPanelProps {
  context: string;
  objects: string[];
  people: PersonState[];
  reads: PersonRead[];
  fps: number;
  latencyMs: number;
  detections: number;
}

/** The glass panel: what the scene is, what is in it, and what it costs. */
export function InfoPanel({
  context,
  objects,
  people,
  reads,
  fps,
  latencyMs,
  detections,
}: InfoPanelProps) {
  const hasContent = Boolean(context) || objects.length > 0;
  return (
    <aside className={styles.panel} data-hud-chrome="panel" aria-label="Scene summary">
      <span className={styles.sheen} aria-hidden="true" />
      <h2 className={styles.title}>Scene</h2>
      <p className={hasContent ? styles.context : styles.empty} aria-live="polite">
        {context || "Nothing recognisable in view yet."}
      </p>
      {objects.length > 0 && (
        <>
          <span className={styles.divider} aria-hidden="true" />
          <div className={styles.chips}>
            {objects.map((name) => (
              <span key={name} className={styles.chip}>
                {name}
              </span>
            ))}
          </div>
        </>
      )}
      {reads.length > 0 && (
        <>
          <span className={styles.divider} aria-hidden="true" />
          <h2 className={styles.title}>People</h2>
          <PersonReads reads={reads} />
        </>
      )}
      {reads.length === 0 && people.length > 0 && (
        <>
          <span className={styles.divider} aria-hidden="true" />
          <p className={styles.empty}>{people.map((p) => p.description).join(" · ")}</p>
        </>
      )}
      <span className={styles.divider} aria-hidden="true" />
      <div className={styles.stats}>
        <span>{fps.toFixed(1)} fps</span>
        <span>{latencyMs.toFixed(0)} ms</span>
        <span>{detections} tracked</span>
      </div>
    </aside>
  );
}
