import hashlib
import hmac
import secrets
import sqlite3
import uuid
from pathlib import Path
import re


class PersistentStore:
    """SQLite identity, conversation, and user-memory store.

    Passwords use salted scrypt hashes. Messages and profile memories are scoped
    to a stable user UUID and conversation ownership is checked on every access.
    """

    def __init__(self, database_path: str):
        self.path = str(database_path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash BLOB NOT NULL, password_salt BLOB NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                title TEXT NOT NULL DEFAULT 'New conversation',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS user_memories (
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                memory_key TEXT NOT NULL, memory_value TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(user_id, memory_key)
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id, updated_at)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at)")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @staticmethod
    def _password_hash(password: str, salt: bytes) -> bytes:
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)

    def register(self, email: str, password: str):
        email = email.strip().lower()
        if not email or "@" not in email or len(email) > 254:
            return None, "Enter a valid email address."
        if len(password) < 10:
            return None, "Use a password with at least 10 characters."
        salt, user_id = secrets.token_bytes(16), str(uuid.uuid4())
        try:
            with self._connect() as db:
                db.execute("INSERT INTO users(user_id,email,password_hash,password_salt) VALUES(?,?,?,?)",
                           (user_id, email, self._password_hash(password, salt), salt))
        except sqlite3.IntegrityError:
            return None, "An account with this email already exists. Sign in instead."
        return user_id, None

    def authenticate(self, email: str, password: str):
        with self._connect() as db:
            row = db.execute("SELECT user_id,password_hash,password_salt FROM users WHERE email=? COLLATE NOCASE",
                             (email.strip(),)).fetchone()
        if not row:
            return None
        candidate = self._password_hash(password, row[2])
        return row[0] if hmac.compare_digest(candidate, row[1]) else None

    def create_conversation(self, user_id: str, title: str = "New conversation") -> str:
        conversation_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute("INSERT INTO conversations(conversation_id,user_id,title) VALUES(?,?,?)",
                       (conversation_id, user_id, title[:120].strip() or "New conversation"))
        return conversation_id

    def list_conversations(self, user_id: str):
        with self._connect() as db:
            return db.execute("SELECT conversation_id,title,updated_at FROM conversations WHERE user_id=? ORDER BY updated_at DESC",
                              (user_id,)).fetchall()

    def latest_or_create_conversation(self, user_id: str) -> str:
        rows = self.list_conversations(user_id)
        return rows[0][0] if rows else self.create_conversation(user_id)

    def load_messages(self, user_id: str, conversation_id: str, limit: int = 500):
        with self._connect() as db:
            owner = db.execute("SELECT 1 FROM conversations WHERE conversation_id=? AND user_id=?",
                               (conversation_id, user_id)).fetchone()
            if not owner:
                raise PermissionError("Conversation does not belong to this account.")
            rows = db.execute("SELECT role,content FROM messages WHERE conversation_id=? ORDER BY rowid DESC LIMIT ?",
                              (conversation_id, limit)).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows)]

    def add_message(self, user_id: str, conversation_id: str, role: str, content: str):
        if role not in {"user", "assistant"}:
            raise ValueError("Invalid message role.")
        with self._connect() as db:
            owner = db.execute("SELECT 1 FROM conversations WHERE conversation_id=? AND user_id=?",
                               (conversation_id, user_id)).fetchone()
            if not owner:
                raise PermissionError("Conversation does not belong to this account.")
            db.execute("INSERT INTO messages(message_id,conversation_id,role,content) VALUES(?,?,?,?)",
                       (str(uuid.uuid4()), conversation_id, role, content))
            if role == "user":
                db.execute("""UPDATE conversations SET title=CASE WHEN title='New conversation' THEN ?
                              ELSE title END, updated_at=CURRENT_TIMESTAMP WHERE conversation_id=? AND user_id=?""",
                           (content[:60].strip() or "New conversation", conversation_id, user_id))
            else:
                db.execute("UPDATE conversations SET updated_at=CURRENT_TIMESTAMP WHERE conversation_id=? AND user_id=?",
                           (conversation_id, user_id))

    def last_user_question(self, user_id: str, conversation_id: str | None = None,
                           exclude_text: str | None = None) -> str | None:
        """Return the latest actual question/request, skipping greetings and introductions."""
        with self._connect() as db:
            params = [user_id]
            sql = """SELECT m.content FROM messages m JOIN conversations c
                     ON c.conversation_id=m.conversation_id
                     WHERE c.user_id=? AND m.role='user'"""
            if conversation_id:
                sql += " AND m.conversation_id=?"
                params.append(conversation_id)
            if exclude_text is not None:
                sql += " AND m.content<>?"
                params.append(exclude_text)
            sql += " ORDER BY m.rowid DESC LIMIT 100"
            rows = db.execute(sql, params).fetchall()

        question_starts = re.compile(
            r"^(what|why|how|when|where|who|which|can|could|would|should|is|are|do|does|did|"
            r"explain|describe|compare|summarize|calculate|solve|tell me|show me|give me|"
            r"write|help me|list|define)\\b", re.I
        )
        for (content,) in rows:
            normalized = content.strip()
            if not normalized:
                continue
            if "?" in normalized or question_starts.search(normalized):
                return normalized
        return None

    def save_memory(self, user_id: str, key: str, value: str):
        if not key.strip() or not value.strip():
            return
        with self._connect() as db:
            db.execute("""INSERT INTO user_memories(user_id,memory_key,memory_value)
                          VALUES(?,?,?) ON CONFLICT(user_id,memory_key) DO UPDATE SET
                          memory_value=excluded.memory_value, updated_at=CURRENT_TIMESTAMP""",
                       (user_id, key.strip().lower(), value.strip()[:500]))

    def get_memories(self, user_id: str) -> dict[str, str]:
        with self._connect() as db:
            rows = db.execute("SELECT memory_key,memory_value FROM user_memories WHERE user_id=? ORDER BY updated_at DESC",
                              (user_id,)).fetchall()
        return {key: value for key, value in rows}

    def search_messages(self, user_id: str, query: str, limit: int = 5) -> list[dict]:
        tokens = [token for token in dict.fromkeys(re.findall(r"[a-zA-Z0-9]{3,}", query.casefold()))
                  if token not in {"what", "when", "where", "which", "have", "your", "you", "are", "the", "and", "for", "from", "about", "with", "that", "this", "tell", "did", "was", "were", "how", "who", "me", "my"}]
        if not tokens:
            return []
        with self._connect() as db:
            rows = db.execute("""SELECT m.role,m.content,m.created_at FROM messages m
                                 JOIN conversations c ON c.conversation_id=m.conversation_id
                                 WHERE c.user_id=? ORDER BY m.rowid DESC LIMIT 1500""",
                              (user_id,)).fetchall()
        ranked = []
        for role, content, created_at in rows:
            lower = content.casefold()
            score = sum(1 for token in tokens if token in lower)
            if score:
                ranked.append((score, created_at, role, content))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        if not ranked:
            ranked = [(0, created_at, role, content)
                      for role, content, created_at in rows if role == "user"][:limit]
        return [{"role": role, "content": content, "created_at": created_at}
                for _, _, role, content in ranked[:limit]]

    def clear_conversation(self, user_id: str, conversation_id: str):
        with self._connect() as db:
            owner = db.execute("SELECT 1 FROM conversations WHERE conversation_id=? AND user_id=?",
                               (conversation_id, user_id)).fetchone()
            if not owner:
                raise PermissionError("Conversation does not belong to this account.")
            db.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
            db.execute("UPDATE conversations SET title='New conversation',updated_at=CURRENT_TIMESTAMP WHERE conversation_id=?",
                       (conversation_id,))
