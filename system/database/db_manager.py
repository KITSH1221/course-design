"""SQLite database manager for analysis records."""

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Generator

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Custom application-level exception with error code."""

    def __init__(self, message: str, code: str = "APP_ERROR") -> None:
        self.message = message
        self.code = code
        super().__init__(message)


class DatabaseManager:
    """Manages SQLite database for sentiment analysis records.

    Table: analysis_records
    - id: INTEGER PRIMARY KEY AUTOINCREMENT
    - text_content: TEXT
    - sentiment: TEXT (positive/neutral/negative)
    - confidence: REAL
    - created_at: DATETIME DEFAULT CURRENT_TIMESTAMP
    """

    def __init__(self, db_path: str = "database.db") -> None:
        self.db_path = str(db_path)
        self.init_db()

    def init_db(self) -> None:
        """Create tables if they don't exist."""
        try:
            with self.get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS analysis_records (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        text_content TEXT NOT NULL,
                        sentiment TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_sentiment
                    ON analysis_records(sentiment)
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_created_at
                    ON analysis_records(created_at)
                """)
            logger.info("Database initialized at %s", self.db_path)
        except sqlite3.Error as e:
            raise AppError(f"Database initialization failed: {e}", code="DB_INIT_ERR")

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager for DB connections. Commits on success, rolls back on error."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def insert_record(
        self, text_content: str, sentiment: str, confidence: float
    ) -> int:
        """Insert an analysis record. Returns the new row id."""
        try:
            with self.get_connection() as conn:
                cursor = conn.execute(
                    "INSERT INTO analysis_records (text_content, sentiment, confidence) VALUES (?, ?, ?)",
                    (text_content, sentiment, confidence),
                )
                record_id = cursor.lastrowid
                logger.info("Inserted record id=%d, sentiment=%s", record_id, sentiment)
                return record_id or 0
        except sqlite3.Error as e:
            raise AppError(f"Failed to insert record: {e}", code="DB_INSERT_ERR")

    def query_records(
        self,
        sentiment: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query records with optional filters."""
        try:
            with self.get_connection() as conn:
                query = "SELECT * FROM analysis_records WHERE 1=1"
                params: list[Any] = []

                if sentiment:
                    query += " AND sentiment = ?"
                    params.append(sentiment)
                if start_date:
                    query += " AND created_at >= ?"
                    params.append(start_date)
                if end_date:
                    query += " AND created_at <= ?"
                    params.append(end_date)

                query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
                params.extend([limit, offset])

                rows = conn.execute(query, params).fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as e:
            raise AppError(f"Failed to query records: {e}", code="DB_QUERY_ERR")

    def get_record_count(self, sentiment: str | None = None) -> int:
        """Get total count of records, optionally filtered by sentiment."""
        try:
            with self.get_connection() as conn:
                if sentiment:
                    row = conn.execute(
                        "SELECT COUNT(*) FROM analysis_records WHERE sentiment = ?",
                        (sentiment,),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT COUNT(*) FROM analysis_records"
                    ).fetchone()
                return row[0] if row else 0
        except sqlite3.Error as e:
            raise AppError(f"Failed to count records: {e}", code="DB_QUERY_ERR")

    def delete_record(self, record_id: int) -> bool:
        """Delete a single record by id."""
        try:
            with self.get_connection() as conn:
                cursor = conn.execute(
                    "DELETE FROM analysis_records WHERE id = ?", (record_id,)
                )
                deleted = cursor.rowcount > 0
                if deleted:
                    logger.info("Deleted record id=%d", record_id)
                return deleted
        except sqlite3.Error as e:
            raise AppError(f"Failed to delete record: {e}", code="DB_DELETE_ERR")

    def delete_all(self) -> int:
        """Delete all records. Returns count of deleted rows."""
        try:
            with self.get_connection() as conn:
                cursor = conn.execute("DELETE FROM analysis_records")
                count = cursor.rowcount
                logger.info("Deleted %d records", count)
                return count
        except sqlite3.Error as e:
            raise AppError(f"Failed to delete all records: {e}", code="DB_DELETE_ERR")

    def get_statistics(self) -> dict[str, Any]:
        """Return aggregate statistics for the dashboard."""
        try:
            with self.get_connection() as conn:
                total = conn.execute(
                    "SELECT COUNT(*) FROM analysis_records"
                ).fetchone()[0]

                sentiment_counts = conn.execute(
                    "SELECT sentiment, COUNT(*) as cnt FROM analysis_records GROUP BY sentiment"
                ).fetchall()
                sentiment_dist: dict[str, int] = {
                    row["sentiment"]: row["cnt"] for row in sentiment_counts
                }

                avg_conf = conn.execute(
                    "SELECT AVG(confidence) FROM analysis_records"
                ).fetchone()[0]

                recent = conn.execute(
                    "SELECT * FROM analysis_records ORDER BY created_at DESC LIMIT 10"
                ).fetchall()

                return {
                    "total": total,
                    "sentiment_distribution": sentiment_dist,
                    "avg_confidence": avg_conf or 0.0,
                    "recent_records": [dict(r) for r in recent],
                }
        except sqlite3.Error as e:
            raise AppError(f"Failed to get statistics: {e}", code="DB_STATS_ERR")

    def get_all_texts(self, sentiment: str | None = None) -> list[str]:
        """Get all text contents, optionally filtered by sentiment (for wordcloud)."""
        try:
            with self.get_connection() as conn:
                if sentiment:
                    rows = conn.execute(
                        "SELECT text_content FROM analysis_records WHERE sentiment = ?",
                        (sentiment,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT text_content FROM analysis_records"
                    ).fetchall()
                return [row["text_content"] for row in rows]
        except sqlite3.Error as e:
            raise AppError(f"Failed to get texts: {e}", code="DB_QUERY_ERR")
