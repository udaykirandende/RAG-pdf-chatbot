from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    # Groq's currently documented production vision model.
    groq_vision_model: str = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
    groq_transcription_model: str = os.getenv("GROQ_TRANSCRIPTION_MODEL", "whisper-large-v3-turbo")
    groq_transcription_language: str = os.getenv("GROQ_TRANSCRIPTION_LANGUAGE", "en").strip().lower()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "5"))
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))
    chroma_dir: str = os.getenv("CHROMA_DIR", "storage/chroma")
    upload_dir: str = os.getenv("UPLOAD_DIR", "storage/uploads")
    ocr_mode: str = os.getenv("OCR_MODE", "auto").strip().lower()
    ocr_min_chars: int = int(os.getenv("OCR_MIN_CHARS", "40"))
    trocr_model: str = os.getenv("TROCR_MODEL", "microsoft/trocr-base-handwritten")
    visual_max_pages: int = int(os.getenv("VISUAL_MAX_PAGES", "3"))
    user_database: str = os.getenv("USER_DATABASE", "storage/assistant_users.sqlite3")
    response_cache_db: str = os.getenv("RESPONSE_CACHE_DB", "storage/response_cache.sqlite3")
    response_cache_ttl: int = int(os.getenv("RESPONSE_CACHE_TTL_SECONDS", "86400"))
    semantic_cache_threshold: float = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.97"))
    chat_history_turns: int = int(os.getenv("CHAT_HISTORY_TURNS", "8"))

    def __post_init__(self):
        if self.chunk_size < 1 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Require CHUNK_SIZE > CHUNK_OVERLAP >= 0")
        if self.retrieval_k < 1:
            raise ValueError("RETRIEVAL_K must be at least 1")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("SIMILARITY_THRESHOLD must be between 0 and 1")
        if self.ocr_mode not in {"auto", "off", "tesseract", "trocr"}:
            raise ValueError("OCR_MODE must be auto, off, tesseract, or trocr")
        if self.visual_max_pages < 1:
            raise ValueError("VISUAL_MAX_PAGES must be at least 1")


settings = Settings()
