"""SQLite storage: sessions, sightings, and the label-later queue.

SQLite rather than Postgres because this runs on a laptop with no server to
manage, and the data is one user's. The schema is small and the queries are
simple; the value is in the *shape* of the data, not the engine.

Two ideas from the Name Tags backend are kept:

* Every sighting is stored with a **nullable** owner, so an unrecognised object
  is a normal row rather than a special case. "Label later" is then a query,
  not a migration.
* Facts are **append-only**. A changed state is a new fact, never an edit, so
  the record of what was seen and when stays intact.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  REAL NOT NULL,
    ended_at    REAL,
    frames      INTEGER NOT NULL DEFAULT 0,
    detector    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sightings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seen_at     REAL NOT NULL,
    label       TEXT NOT NULL,
    display_name TEXT NOT NULL,
    confidence  REAL NOT NULL,
    box         TEXT NOT NULL,
    reclassified INTEGER NOT NULL DEFAULT 0,
    -- NULL means nobody has said what this is. The label-later queue is
    -- simply "WHERE owner IS NULL".
    owner       TEXT
);
CREATE INDEX IF NOT EXISTS sightings_unowned ON sightings(owner) WHERE owner IS NULL;
CREATE INDEX IF NOT EXISTS sightings_session ON sightings(session_id);

CREATE TABLE IF NOT EXISTS labels (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sighting_id INTEGER NOT NULL UNIQUE REFERENCES sightings(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    subject     TEXT NOT NULL,
    text        TEXT NOT NULL,
    source      TEXT NOT NULL CHECK (source IN ('observation', 'note')),
    created_at  REAL NOT NULL,
    UNIQUE (subject, text)
);
CREATE INDEX IF NOT EXISTS facts_subject ON facts(subject);
"""


@dataclass
class Sighting:
    """One object seen in one frame."""

    id: int
    session_id: int
    seen_at: float
    label: str
    display_name: str
    confidence: float
    box: dict
    reclassified: bool
    owner: str | None


class Store:
    """The database. One connection, one file, no server."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        # WAL lets a reader run while a frame is being written.
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(SCHEMA)
        self._db.commit()
        log.info("store ready at %s", self.path)

    # --- sessions ---------------------------------------------------------

    def start_session(self, detector: str) -> int:
        cursor = self._db.execute(
            "INSERT INTO sessions (started_at, detector) VALUES (?, ?)", (time.time(), detector)
        )
        self._db.commit()
        assert cursor.lastrowid is not None
        return int(cursor.lastrowid)

    def end_session(self, session_id: int, frames: int) -> None:
        self._db.execute(
            "UPDATE sessions SET ended_at = ?, frames = ? WHERE id = ?",
            (time.time(), frames, session_id),
        )
        self._db.commit()

    def sessions(self, limit: int = 50) -> list[dict]:
        rows = self._db.execute(
            "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]

    # --- sightings --------------------------------------------------------

    def add_sighting(
        self,
        session_id: int,
        label: str,
        display_name: str,
        confidence: float,
        box: dict,
        reclassified: bool = False,
        owner: str | None = None,
    ) -> int:
        cursor = self._db.execute(
            "INSERT INTO sightings (session_id, seen_at, label, display_name, confidence, box, "
            "reclassified, owner) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                time.time(),
                label,
                display_name,
                confidence,
                json.dumps(box),
                int(reclassified),
                owner,
            ),
        )
        self._db.commit()
        assert cursor.lastrowid is not None
        return int(cursor.lastrowid)

    def unlabelled(self, limit: int = 100) -> list[Sighting]:
        """Everything nobody has named yet, newest first."""
        rows = self._db.execute(
            "SELECT * FROM sightings WHERE owner IS NULL ORDER BY seen_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [_sighting(row) for row in rows]

    def label_sighting(self, sighting_id: int, name: str) -> bool:
        """Name a sighting. False when it was already named.

        One name per sighting is the rule: naming the same thing twice would
        make the label-later queue ambiguous.
        """
        existing = self._db.execute(
            "SELECT owner FROM sightings WHERE id = ?", (sighting_id,)
        ).fetchone()
        if existing is None or existing["owner"] is not None:
            return False
        self._db.execute("UPDATE sightings SET owner = ? WHERE id = ?", (name, sighting_id))
        self._db.execute(
            "INSERT OR IGNORE INTO labels (sighting_id, name, created_at) VALUES (?, ?, ?)",
            (sighting_id, name, time.time()),
        )
        self._db.commit()
        return True

    def discard_sighting(self, sighting_id: int) -> None:
        self._db.execute("DELETE FROM sightings WHERE id = ?", (sighting_id,))
        self._db.commit()

    def labelled(self, name: str, limit: int = 100) -> list[Sighting]:
        rows = self._db.execute(
            "SELECT * FROM sightings WHERE owner = ? ORDER BY seen_at DESC LIMIT ?", (name, limit)
        ).fetchall()
        return [_sighting(row) for row in rows]

    # --- facts ------------------------------------------------------------

    def add_fact(self, subject: str, text: str, source: str = "observation") -> bool:
        """Append a fact. False when the same text already exists for the subject."""
        text = " ".join(text.split())
        if not text:
            return False
        cursor = self._db.execute(
            "INSERT OR IGNORE INTO facts (subject, text, source, created_at) VALUES (?, ?, ?, ?)",
            (subject, text, source, time.time()),
        )
        self._db.commit()
        return cursor.rowcount > 0

    def facts(self, subject: str, limit: int = 50) -> list[dict]:
        rows = self._db.execute(
            "SELECT * FROM facts WHERE subject = ? ORDER BY created_at DESC LIMIT ?",
            (subject, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def subjects(self) -> list[str]:
        rows = self._db.execute("SELECT DISTINCT subject FROM facts ORDER BY subject").fetchall()
        return [row["subject"] for row in rows]

    def close(self) -> None:
        self._db.close()


def _sighting(row: sqlite3.Row) -> Sighting:
    return Sighting(
        id=row["id"],
        session_id=row["session_id"],
        seen_at=row["seen_at"],
        label=row["label"],
        display_name=row["display_name"],
        confidence=row["confidence"],
        box=json.loads(row["box"]),
        reclassified=bool(row["reclassified"]),
        owner=row["owner"],
    )
