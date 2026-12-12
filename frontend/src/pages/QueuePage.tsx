import { useCallback, useEffect, useState } from "react";

import { discardSighting, fetchQueue, labelSighting, type Sighting } from "../api/queue";
import styles from "./pages.module.css";

/**
 * The label-later queue: everything the pipeline saw that nobody has named.
 *
 * Each sighting can be named once, or discarded. Naming it takes it out of the
 * queue for good, which is what stops the same object coming back every time
 * the page is opened.
 */
export function QueuePage() {
  const [sightings, setSightings] = useState<Sighting[]>([]);
  const [names, setNames] = useState<Record<number, string>>({});
  const [busy, setBusy] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setError(null);
    try {
      setSightings(await fetchQueue());
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "could not load the queue");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function name(sighting: Sighting) {
    const value = (names[sighting.id] ?? "").trim();
    if (!value) return;
    setBusy(sighting.id);
    setError(null);
    try {
      await labelSighting(sighting.id, value);
      setSightings((current) => current.filter((s) => s.id !== sighting.id));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "could not save that name");
    } finally {
      setBusy(null);
    }
  }

  async function discard(sighting: Sighting) {
    setBusy(sighting.id);
    setError(null);
    try {
      await discardSighting(sighting.id);
      setSightings((current) => current.filter((s) => s.id !== sighting.id));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "could not discard that");
    } finally {
      setBusy(null);
    }
  }

  return (
    <main className={styles.main}>
      <h1 className={styles.title}>Things to name</h1>
      <p className={styles.lead}>
        Everything the pipeline has seen and nobody has identified. Name one and it leaves this
        queue; discard it if it is not worth keeping.
      </p>
      {error && (
        <p className={styles.error} role="alert">
          {error}
        </p>
      )}
      {loading ? (
        <div className={styles.empty}>
          <p className={styles.emptyBody}>Loading...</p>
        </div>
      ) : sightings.length === 0 ? (
        <div className={styles.empty}>
          <h2 className={styles.emptyTitle}>Nothing to name</h2>
          <p className={styles.emptyBody}>
            Run the live view for a while. Anything the detector sees shows up here, and you can
            name it later.
          </p>
        </div>
      ) : (
        <div className={styles.grid}>
          {sightings.map((sighting) => (
            <article key={sighting.id} className={styles.card}>
              <div className={styles.cardHead}>
                <span className={styles.tag}>{sighting.display_name}</span>
                <span className={styles.confidence}>
                  {Math.round(sighting.confidence * 100)}%
                </span>
              </div>
              {sighting.reclassified ? (
                <p className={styles.meta}>
                  The detector called this <span className={styles.was}>{sighting.label}</span>.
                  It was shown as {sighting.display_name} because of what a hand was doing to it.
                </p>
              ) : (
                <p className={styles.meta}>
                  Seen {new Date(sighting.seen_at * 1000).toLocaleString()}.
                </p>
              )}
              <div className={styles.actions}>
                <input
                  className={styles.input}
                  value={names[sighting.id] ?? ""}
                  onChange={(event) =>
                    setNames((current) => ({ ...current, [sighting.id]: event.target.value }))
                  }
                  onKeyDown={(event) => {
                    if (event.key === "Enter") void name(sighting);
                  }}
                  placeholder="What is it?"
                  aria-label={`Name the ${sighting.display_name}`}
                />
                <button
                  type="button"
                  className={`${styles.button} ${styles.primary}`}
                  onClick={() => void name(sighting)}
                  disabled={busy === sighting.id || !(names[sighting.id] ?? "").trim()}
                >
                  Name
                </button>
                <button
                  type="button"
                  className={`${styles.button} ${styles.ghost}`}
                  onClick={() => void discard(sighting)}
                  disabled={busy === sighting.id}
                >
                  Discard
                </button>
              </div>
            </article>
          ))}
        </div>
      )}
    </main>
  );
}
