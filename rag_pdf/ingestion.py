from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from pypdf import PdfReader

@dataclass
class TextChunk:
    chunk_id: str
    text: str
    source: str
    page: int

def extract_pdf_pages(path: str | Path) -> list[dict]:
    reader = PdfReader(str(path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": page_number, "text": text})
    return pages

def split_pages(pages: list[dict], source: str, chunk_size: int = 900,
                overlap: int = 150) -> list[TextChunk]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    chunks = []
    step = chunk_size - overlap
    for item in pages:
        content = " ".join(item["text"].split())
        for start in range(0, len(content), step):
            fragment = content[start:start + chunk_size].strip()
            if not fragment:
                continue
            identity = f"{source}:{item['page']}:{start}:{fragment}"
            chunks.append(TextChunk(
                chunk_id=sha1(identity.encode("utf-8")).hexdigest(),
                text=fragment, source=source, page=int(item["page"])
            ))
    return chunks

def ingest_pdf(path: str | Path, chunk_size: int = 900,
               overlap: int = 150) -> list[TextChunk]:
    pdf_path = Path(path)
    return split_pages(extract_pdf_pages(pdf_path), pdf_path.name, chunk_size, overlap)
