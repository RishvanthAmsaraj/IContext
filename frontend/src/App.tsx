import { useEffect, useState } from "react";

import { HudStage } from "./hud/HudStage";
import { readSettings } from "./hud/settings";
import { QueuePage } from "./pages/QueuePage";
import { SessionsPage } from "./pages/SessionsPage";
import styles from "./pages/pages.module.css";

type Route = "live" | "queue" | "sessions";

const ROUTES: { id: Route; label: string }[] = [
  { id: "live", label: "Live" },
  { id: "queue", label: "To name" },
  { id: "sessions", label: "Sessions" },
];

/** Read the route from the URL hash, so a page can be linked and reloaded. */
function routeFromHash(): Route {
  const hash = window.location.hash.replace("#", "");
  return ROUTES.some((r) => r.id === hash) ? (hash as Route) : "live";
}

export function App() {
  const [route, setRoute] = useState<Route>(routeFromHash);
  const settings = readSettings(window.location.search);

  useEffect(() => {
    const onHash = () => setRoute(routeFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  function go(next: Route) {
    window.location.hash = next;
    setRoute(next);
  }

  // The live view is a full-bleed dark surface, so its navigation floats over
  // it rather than sitting in a header.
  if (route === "live") {
    return (
      <>
        <HudStage
          boxes={settings.boxes}
          detail={settings.detail}
          mirror={settings.mirror}
          demo={settings.demo}
          style={settings.style}
        />
        <nav className={styles.floatingNav} aria-label="Sections">
          {ROUTES.map((item) => (
            <button
              key={item.id}
              type="button"
              className={styles.floatingLink}
              aria-current={route === item.id ? "page" : undefined}
              onClick={() => go(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </>
    );
  }

  return (
    <div className={`${styles.page} dot-grid`}>
      <header className={styles.header}>
        <span className={styles.logo}>IContext</span>
        <nav className={styles.nav} aria-label="Sections">
          {ROUTES.map((item) => (
            <button
              key={item.id}
              type="button"
              className={styles.navLink}
              aria-current={route === item.id ? "page" : undefined}
              onClick={() => go(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>
      {route === "queue" ? <QueuePage /> : <SessionsPage />}
    </div>
  );
}
