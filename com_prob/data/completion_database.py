import sqlite3
import os

class CompletionDatabase:
    """
    Lightweight SQLite wrapper for storing and retrieving activity completion probabilities.
    Each record links: activity_id, project_id, version, and completion_probability.
    """

    def __init__(self, db_path="completion_probability.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self.create_table()

    def create_table(self):
        """Create the completion probability table if it does not exist."""
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS completion_probabilities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    activity_id TEXT NOT NULL,
                    project_id TEXT,
                    version INTEGER DEFAULT 1,
                    completion_probability REAL,
                    notes TEXT,
                    UNIQUE(activity_id, project_id, version)
                );
                """
            )

    def insert_or_update(self, activity_id, completion_probability, project_id=None, version=1, notes=None):
        """
        Insert a new completion probability or update the existing one.
        """
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO completion_probabilities (activity_id, project_id, version, completion_probability, notes)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(activity_id, project_id, version) DO UPDATE SET
                    completion_probability=excluded.completion_probability,
                    notes=excluded.notes;
                """,
                (activity_id, project_id, version, completion_probability, notes),
            )

    def get_probability(self, activity_id, project_id=None, version=1):
        """
        Retrieve the completion probability for a given activity (optionally by project and version).
        Returns None if not found.
        """
        cursor = self.conn.execute(
            """
            SELECT completion_probability FROM completion_probabilities
            WHERE activity_id=? AND (project_id=? OR ? IS NULL) AND version=?
            """,
            (activity_id, project_id, project_id, version),
        )
        row = cursor.fetchone()
        return row[0] if row else None

    def get_all_probabilities(self, project_id=None, version=1):
        """
        Retrieve all (activity_id, completion_probability) tuples for a project and version.
        """
        if project_id:
            cursor = self.conn.execute(
                """
                SELECT activity_id, completion_probability
                FROM completion_probabilities
                WHERE project_id=? AND version=?
                """,
                (project_id, version),
            )
        else:
            cursor = self.conn.execute(
                """
                SELECT activity_id, completion_probability
                FROM completion_probabilities
                WHERE version=?
                """,
                (version,),
            )
        return cursor.fetchall()

    def close(self):
        """Close the database connection."""
        self.conn.close()

# Example usage (remove or comment out in production)
if __name__ == "__main__":
    db = CompletionDatabase()
    db.insert_or_update("A1001", 0.93, project_id="P1", version=1, notes="RCF estimate, high confidence")
    prob = db.get_probability("A1001", project_id="P1")
    print(f"Completion probability for A1001 (P1): {prob}")
    db.close()
