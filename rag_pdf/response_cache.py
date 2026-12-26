import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np


class ResponseCache:
    """SQLite response cache scoped to the current evidence, context, and model."""

    def __init__(self, path: str, ttl_seconds: int = 86400, semantic_threshold: float = 0.97):
        self.path = str(path)
        self.ttl_seconds = max(0, int(ttl_seconds))
        self.semantic_threshold = float(semantic_threshold)
        if not 0.0 <= self.semantic_threshold <= 1.0:
            raise ValueError("semantic_threshold must be between 0 and 1")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS responses (
                cache_key TEXT PRIMARY KEY, scope TEXT NOT NULL, question TEXT NOT NULL,
                vector TEXT NOT NULL, response TEXT NOT NULL, created_at REAL NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_responses_scope ON responses(scope)")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    @staticmethod
    def scope_key(evidence_ids: list[str], context: list[dict], model: str, user_id: str = "") -> str:
        data = {"evidence": sorted(evidence_ids),
                "context": [(m.get("role"), m.get("content")) for m in context],
                "model": model, "user_id": user_id}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _key(scope: str, question: str) -> str:
        normalized = " ".join(question.casefold().split())
        return hashlib.sha256(f"{scope}:{normalized}".encode()).hexdigest()

    def get(self, question: str, scope: str, vector: list[float]):
        now = time.time()
        with self._connect() as db:
            db.execute("DELETE FROM responses WHERE created_at < ?", (now - self.ttl_seconds,))
            exact = db.execute("SELECT response FROM responses WHERE cache_key = ?",
                                (self._key(scope, question),)).fetchone()
            if exact:
                return exact[0], "exact"
            rows = db.execute("SELECT vector, response FROM responses WHERE scope = ?",
                              (scope,)).fetchall()
        q = np.asarray(vector, dtype=np.float32)
        qnorm = np.linalg.norm(q)
        if qnorm == 0:
            return None, None
        best_score, best_response = -1.0, None
        for raw, response in rows:
            candidate = np.asarray(json.loads(raw), dtype=np.float32)
            denom = qnorm * np.linalg.norm(candidate)
            if denom:
                score = float(np.dot(q, candidate) / denom)
                if score > best_score:
                    best_score, best_response = score, response
        if best_response is not None and best_score >= self.semantic_threshold:
            return best_response, "semantic"
        return None, None

    def put(self, question: str, scope: str, vector: list[float], response: str):
        if not response.strip():
            return
        with self._connect() as db:
            db.execute("""INSERT OR REPLACE INTO responses
                (cache_key, scope, question, vector, response, created_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (self._key(scope, question), scope, question,
                 json.dumps([float(x) for x in vector]), response, time.time()))
