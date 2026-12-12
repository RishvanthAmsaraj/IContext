import { useEffect, useState } from "react";

import { fetchSessions, type Session } from "../api/queue";
import styles from "./pages.module.css";

function duration(session: Session): string {
  if (session.ended_at === null) return "still running";
  const seconds = Math.max(0, Math.round(session.ended_at - session.started_at));
  if (seconds < 60) return `${seconds}s`;
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

/** What the pipeline has run, newest first. */
export function SessionsPage() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchSessions()
      .then(setSessions)
      .catch((cause: unknown) =>
        setError(cause instanceof Error ? cause.message : "could not load sessions"),
      )
      .finally(() => setLoading(false));
  }, []);

  return (
    <main className={styles.main}>
      <h1 className={styles.title}>Sessions</h1>
      <p className={styles.lead}>
        Every run of the live view, with how long it ran and how many frames it processed.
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
      ) : sessions.length === 0 ? (
        <div className={styles.empty}>
          <h2 className={styles.emptyTitle}>No sessions yet</h2>
          <p className={styles.emptyBody}>Start the live view and it will show up here.</p>
        </div>
      ) : (
        <table className={styles.table}>
          <thead>
            <tr>
              <th scope="col">Started</th>
              <th scope="col">Detector</th>
              <th scope="col">Frames</th>
              <th scope="col">Ran for</th>
            </tr>
          </thead>
          <tbody>
            {sessions.map((session) => (
              <tr key={session.id}>
                <td className={styles.mono}>
                  {new Date(session.started_at * 1000).toLocaleString()}
                </td>
                <td>{session.detector}</td>
                <td className={styles.mono}>{session.frames}</td>
                <td className={styles.mono}>{duration(session)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </main>
  );
}
