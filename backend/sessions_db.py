import json
import sqlite3
from datetime import datetime
from pathlib import Path

# 1. Chat session storage — a separate SQLite file from the
# Chroma vector store, since this holds conversation history,
# not document embeddings. SQLite (not Postgres) is enough here:
# this is a single-machine app with no concurrent multi-user
# load, and Chroma itself already stores its data the same way
# (backend/chroma_db/chroma.sqlite3).

DB_PATH = str(Path(__file__).parent / "sessions.db")


def get_connection() -> sqlite3.Connection:

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def init_db():

    connection = get_connection()

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            sources TEXT NOT NULL,
            confidence TEXT,
            scope_document TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions (id)
        )
        """
    )

    # Migration: these two columns were added after the sessions
    # table already existed in the wild, and CREATE TABLE IF NOT
    # EXISTS above will not add columns to an existing table. Guarding
    # on PRAGMA table_info keeps init_db() safe to run on every
    # import, which is how this module initialises itself.
    #
    # history_summary  — the rolling recap of turns that have aged out
    #                    of the verbatim prompt window.
    # summarized_turns — watermark: how many turns from the start of
    #                    the conversation that recap already covers.
    #                    Without it there is no way to tell which
    #                    turns have been folded in already, so turns
    #                    would be either summarized twice or skipped.

    existing_columns = {
        row["name"]
        for row in connection.execute(
            "PRAGMA table_info(sessions)"
        )
    }

    if "history_summary" not in existing_columns:
        connection.execute(
            "ALTER TABLE sessions ADD COLUMN history_summary TEXT"
        )

    if "summarized_turns" not in existing_columns:
        connection.execute(
            "ALTER TABLE sessions ADD COLUMN summarized_turns "
            "INTEGER NOT NULL DEFAULT 0"
        )

    connection.commit()
    connection.close()


init_db()


# Titles are truncated to this length when auto-derived from a
# session's first question, so the sidebar list stays compact.
TITLE_MAX_LENGTH = 50


def create_session() -> dict:

    now = datetime.utcnow().isoformat()

    connection = get_connection()

    cursor = connection.execute(
        "INSERT INTO sessions (title, created_at, updated_at) "
        "VALUES (?, ?, ?)",
        (None, now, now),
    )

    connection.commit()

    session_id = cursor.lastrowid

    connection.close()

    return {
        "id": session_id,
        "title": None,
        "created_at": now,
        "updated_at": now,
    }


def list_sessions() -> list[dict]:

    connection = get_connection()

    rows = connection.execute(
        "SELECT id, title, created_at, updated_at "
        "FROM sessions ORDER BY updated_at DESC"
    ).fetchall()

    connection.close()

    return [dict(row) for row in rows]


def session_exists(session_id: int) -> bool:

    connection = get_connection()

    row = connection.execute(
        "SELECT id FROM sessions WHERE id = ?",
        (session_id,),
    ).fetchone()

    connection.close()

    return row is not None


def get_session_messages(session_id: int) -> list[dict]:

    connection = get_connection()

    rows = connection.execute(
        "SELECT question, answer, sources, confidence, "
        "scope_document, created_at FROM messages "
        "WHERE session_id = ? ORDER BY id ASC",
        (session_id,),
    ).fetchall()

    connection.close()

    return [
        {
            "question": row["question"],
            "answer": row["answer"],
            "sources": json.loads(row["sources"]),
            "confidence": (
                json.loads(row["confidence"])
                if row["confidence"]
                else None
            ),
            "scope_document": row["scope_document"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def get_history_summary(session_id: int) -> tuple[str | None, int]:
    """
    Return (summary_text, turns_covered) for a session.

    turns_covered is the watermark the compaction step in main.py
    reads to work out which turns still need folding in. A missing
    session returns (None, 0), i.e. "nothing summarized yet", which is
    the same state a brand new session is in — so a stale session_id
    degrades to no-summary rather than erroring.
    """

    connection = get_connection()

    row = connection.execute(
        "SELECT history_summary, summarized_turns "
        "FROM sessions WHERE id = ?",
        (session_id,),
    ).fetchone()

    connection.close()

    if row is None:
        return None, 0

    return row["history_summary"], row["summarized_turns"]


def set_history_summary(
    session_id: int,
    summary: str,
    turns_covered: int,
):
    """
    Overwrite a session's rolling summary and watermark. This is an
    UPDATE on the single sessions row, not an append, so the storage
    cost per session stays flat no matter how long the conversation
    runs — unlike the messages table, which keeps every turn verbatim
    so the UI can still replay the whole conversation.
    """

    connection = get_connection()

    connection.execute(
        "UPDATE sessions SET history_summary = ?, "
        "summarized_turns = ? WHERE id = ?",
        (summary, turns_covered, session_id),
    )

    connection.commit()
    connection.close()


def add_message(
    session_id: int,
    question: str,
    answer: str,
    sources: list[dict],
    confidence: dict | None,
    scope_document: str | None = None,
):
    """
    Append one Q&A turn to a session. The session's title is set
    from this question the first time it gets a message (ChatGPT-
    style auto title); later calls just bump updated_at so the
    sidebar list stays sorted by most recently active.
    """

    now = datetime.utcnow().isoformat()

    connection = get_connection()

    connection.execute(
        "INSERT INTO messages "
        "(session_id, question, answer, sources, confidence, "
        "scope_document, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            session_id,
            question,
            answer,
            json.dumps(sources),
            json.dumps(confidence) if confidence else None,
            scope_document,
            now,
        ),
    )

    existing = connection.execute(
        "SELECT title FROM sessions WHERE id = ?",
        (session_id,),
    ).fetchone()

    if existing and not existing["title"]:

        title = question.strip()

        if len(title) > TITLE_MAX_LENGTH:
            title = title[:TITLE_MAX_LENGTH].rstrip() + "…"

        connection.execute(
            "UPDATE sessions SET title = ?, updated_at = ? "
            "WHERE id = ?",
            (title, now, session_id),
        )

    else:

        connection.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (now, session_id),
        )

    connection.commit()
    connection.close()


def rename_session(session_id: int, title: str) -> int:

    now = datetime.utcnow().isoformat()

    connection = get_connection()

    cursor = connection.execute(
        "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
        (title, now, session_id),
    )

    connection.commit()

    updated = cursor.rowcount

    connection.close()

    return updated


def delete_session(session_id: int) -> int:

    connection = get_connection()

    connection.execute(
        "DELETE FROM messages WHERE session_id = ?",
        (session_id,),
    )

    cursor = connection.execute(
        "DELETE FROM sessions WHERE id = ?",
        (session_id,),
    )

    connection.commit()

    deleted = cursor.rowcount

    connection.close()

    return deleted
