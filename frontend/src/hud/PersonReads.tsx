import type { PersonRead } from "../api/contract";
import styles from "./PersonReads.module.css";

interface PersonReadsProps {
  reads: PersonRead[];
}

/**
 * What each person is doing, as measured.
 *
 * Action and movement are shown as plain words. Facial shapes are labelled as
 * shapes on purpose: the system can see that a mouth curves upward, not what
 * the person feels, and saying otherwise would be a claim the camera cannot
 * support.
 */
export function PersonReads({ reads }: PersonReadsProps) {
  if (reads.length === 0) return null;

  return (
    <section className={styles.list} aria-label="People in view">
      {reads.map((read, index) => (
        <article key={read.track_id ?? index} className={styles.card}>
          <div className={styles.row}>
            <span className={styles.action}>{actionLabel(read.action)}</span>
            <span className={styles.confidence}>
              {Math.round(read.action_confidence * 100)}%
            </span>
          </div>

          <dl className={styles.facts}>
            <div className={styles.fact}>
              <dt>movement</dt>
              <dd>{movementLabel(read.movement)}</dd>
            </div>
            {read.facing && (
              <div className={styles.fact}>
                <dt>facing</dt>
                <dd>{read.facing}</dd>
              </div>
            )}
            <div className={styles.fact}>
              <dt>distance</dt>
              <dd>{depthLabel(read.depth)}</dd>
            </div>
            <div className={styles.fact}>
              <dt>hands</dt>
              <dd>{read.hands}</dd>
            </div>
          </dl>

          {read.expressions.filter((e) => e !== "neutral").length > 0 && (
            <div className={styles.expressions}>
              {read.expressions
                .filter((e) => e !== "neutral")
                .map((expression) => (
                  <span key={expression} className={styles.shape}>
                    {expressionLabel(expression)}
                  </span>
                ))}
            </div>
          )}
        </article>
      ))}
    </section>
  );
}

function actionLabel(action: PersonRead["action"]): string {
  return action === "unknown" ? "unclear" : action.replace(/_/g, " ");
}

function movementLabel(movement: PersonRead["movement"]): string {
  return movement;
}

function depthLabel(depth: PersonRead["depth"]): string {
  return depth.replace(/_/g, " ");
}

function expressionLabel(expression: string): string {
  return expression.replace(/_/g, " ");
}
