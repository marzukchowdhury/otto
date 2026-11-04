"""Long-term memory: small facts Otto keeps across runs, searchable with SQLite FTS5.

Examples: "user's name for outreach sign-off is Marzuk", "acme.example's careers page is
/jobs". Otto saves them with the ``remember`` tool; the most relevant ones are added to
the prompt at the start of the next related run. Memories are scoped (per user or
project) so separate contexts never leak into each other.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    key TEXT NOT NULL,
    content TEXT NOT NULL,
    source_run TEXT,
    created_at REAL NOT NULL,
    UNIQUE (scope, key)
);
"""
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(key, content, content='memories', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, key, content) VALUES (new.id, new.key, new.content);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, key, content) VALUES ('delete', old.id, old.key, old.content);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, key, content) VALUES ('delete', old.id, old.key, old.content);
  INSERT INTO memories_fts(rowid, key, content) VALUES (new.id, new.key, new.content);
END;
"""
_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "from",
    "into",
    "what",
    "find",
    "about",
    "their",
    "then",
}


@dataclass
class Memory:
    id: int
    scope: str
    key: str
    content: str
    created_at: float

    def render(self) -> str:
        return f"- {self.key}: {self.content}"


class MemoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)
            try:
                c.executescript(FTS_SCHEMA)
                self.fts = True
            except sqlite3.OperationalError:  # SQLite built without FTS5
                self.fts = False

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def remember(self, scope: str, key: str, content: str, source_run: str | None = None) -> None:
        """Insert or update the memory ``key`` in ``scope``."""
        with self._conn() as c:
            c.execute(
                """INSERT INTO memories (scope, key, content, source_run, created_at) VALUES (?,?,?,?,?)
                   ON CONFLICT(scope, key) DO UPDATE SET content=excluded.content,
                   source_run=excluded.source_run, created_at=excluded.created_at""",
                (scope, key.strip()[:120], content.strip()[:2000], source_run, time.time()),
            )

    def search(self, scope: str, query: str, k: int = 5) -> list[Memory]:
        terms = [t for t in re.findall(r"[A-Za-z0-9]{3,}", query.lower()) if t not in _STOPWORDS][
            :24
        ]
        if not terms or k <= 0:
            return []
        with self._conn() as c:
            if self.fts:
                match = " OR ".join(f'"{t}"' for t in terms)
                rows = c.execute(
                    """SELECT m.* FROM memories_fts f JOIN memories m ON m.id = f.rowid
                       WHERE memories_fts MATCH ? AND m.scope = ? ORDER BY bm25(memories_fts) LIMIT ?""",
                    (match, scope, k),
                ).fetchall()
            else:
                clause = " OR ".join("(m.content LIKE ? OR m.key LIKE ?)" for _ in terms)
                params = [p for t in terms for p in (f"%{t}%", f"%{t}%")]
                rows = c.execute(
                    f"SELECT m.* FROM memories m WHERE m.scope = ? AND ({clause}) ORDER BY created_at DESC LIMIT ?",
                    (scope, *params, k),
                ).fetchall()
        return [_row(r) for r in rows]

    def all(self, scope: str | None = None, limit: int = 200) -> list[Memory]:
        with self._conn() as c:
            if scope:
                rows = c.execute(
                    "SELECT * FROM memories WHERE scope = ? ORDER BY created_at DESC LIMIT ?",
                    (scope, limit),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM memories ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [_row(r) for r in rows]

    def forget(self, scope: str, key: str | None = None) -> int:
        with self._conn() as c:
            if key is None:
                return c.execute("DELETE FROM memories WHERE scope = ?", (scope,)).rowcount
            return c.execute(
                "DELETE FROM memories WHERE scope = ? AND key = ?", (scope, key)
            ).rowcount


def _row(r: sqlite3.Row) -> Memory:
    return Memory(
        id=r["id"], scope=r["scope"], key=r["key"], content=r["content"], created_at=r["created_at"]
    )
