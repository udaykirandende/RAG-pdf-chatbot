from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha1
from pathlib import Path
import subprocess
import tempfile

from pypdf import PdfReader


@dataclass
class TextChunk:
    chunk_id: str
    text: str
    source: str
    page: int
    section: str = ""


def _render_page(path: Path, page_index: int, dpi: int = 220):
    try:
        import fitz
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Install PyMuPDF and Pillow to render PDF pages.") from exc
    document = fitz.open(str(path))
    try:
        page = document.load_page(page_index)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
        return Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
    finally:
        document.close()


def _tesseract_text(image) -> str:
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError("Install pytesseract and the Tesseract OCR application.") from exc
    return pytesseract.image_to_string(image).strip()


@lru_cache(maxsize=2)
def _trocr_pipeline(model_name: str):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError("Install optional handwriting dependencies: torch and transformers.") from exc
    return pipeline("image-to-text", model=model_name, device=-1)


def _handwriting_text(image, model_name: str) -> str:
    """Experimental TrOCR path. Uses line crops and caches the model pipeline."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install numpy for handwriting recognition.") from exc

    pixels = np.asarray(image.convert("L"))
    dark = pixels < 175
    active_rows = np.where(dark.sum(axis=1) > max(5, int(pixels.shape[1] * 0.003)))[0]
    if len(active_rows) == 0:
        return ""
    groups = []
    start = previous = int(active_rows[0])
    for row in active_rows[1:]:
        row = int(row)
        if row - previous > 12:
            groups.append((start, previous))
            start = row
        previous = row
    groups.append((start, previous))

    recognizer = _trocr_pipeline(model_name)
    margin = max(8, int(pixels.shape[0] * 0.006))
    lines = []
    for top, bottom in groups:
        top = max(0, top - margin)
        bottom = min(pixels.shape[0], bottom + margin + 1)
        output = recognizer(image.crop((0, top, image.width, bottom)), max_new_tokens=128)
        if output and output[0].get("generated_text", "").strip():
            lines.append(output[0]["generated_text"].strip())
    return "\n".join(lines)


def extract_pdf_pages(path: str | Path, ocr_mode: str = "auto",
                      min_native_chars: int = 40,
                      handwriting_model: str = "microsoft/trocr-base-handwritten") -> list[dict]:
    pdf_path = Path(path)
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        needs_ocr = ocr_mode in {"tesseract", "trocr"} or (
            ocr_mode == "auto" and len(text) < min_native_chars
        )
        if needs_ocr:
            image = _render_page(pdf_path, page_index)
            text = _handwriting_text(image, handwriting_model) if ocr_mode == "trocr" else _tesseract_text(image)
        if text.strip():
            pages.append({"page": page_index + 1, "text": text.strip(), "section": ""})
    return pages


def _extract_docx(path: Path) -> list[dict]:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("Install python-docx to read DOCX files.") from exc
    document = Document(str(path))
    sections = []
    current_heading = "Document"
    body = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        if paragraph.style and paragraph.style.name.lower().startswith("heading"):
            if body:
                sections.append({"page": 1, "text": "\n".join(body), "section": current_heading})
                body = []
            current_heading = text
        else:
            body.append(text)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                body.append(" | ".join(cells))
    if body:
        sections.append({"page": 1, "text": "\n".join(body), "section": current_heading})
    return sections


def _extract_text_file(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    return [{"page": 1, "text": text, "section": "Document"}] if text else []


def _extract_image(path: Path, ocr_mode: str, handwriting_model: str) -> list[dict]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Install Pillow to ingest image files.") from exc
    image = Image.open(path).convert("RGB")
    text = _handwriting_text(image, handwriting_model) if ocr_mode == "trocr" else _tesseract_text(image)
    return [{"page": 1, "text": text, "section": "Image"}] if text else []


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
            identity = f"{source}:{item['page']}:{item.get('section', '')}:{start}:{fragment}"
            chunks.append(TextChunk(
                chunk_id=sha1(identity.encode("utf-8")).hexdigest(),
                text=fragment, source=source, page=int(item["page"]),
                section=item.get("section", "")
            ))
    return chunks


def ingest_pdf(path: str | Path, chunk_size: int = 900, overlap: int = 150,
               ocr_mode: str = "auto", min_native_chars: int = 40,
               handwriting_model: str = "microsoft/trocr-base-handwritten") -> list[TextChunk]:
    pdf_path = Path(path)
    pages = extract_pdf_pages(pdf_path, ocr_mode, min_native_chars, handwriting_model)
    return split_pages(pages, pdf_path.name, chunk_size, overlap)


def ingest_document(path: str | Path, chunk_size: int = 900, overlap: int = 150,
                    ocr_mode: str = "auto", min_native_chars: int = 40,
                    handwriting_model: str = "microsoft/trocr-base-handwritten",
                    source_name: str | None = None) -> list[TextChunk]:
    """Ingest PDF, DOCX, TXT, MD, PNG, JPG, or legacy DOC documents."""
    source_path = Path(path)
    suffix = source_path.suffix.lower()
    if suffix == ".pdf":
        pages = extract_pdf_pages(source_path, ocr_mode, min_native_chars, handwriting_model)
    elif suffix == ".docx":
        pages = _extract_docx(source_path)
    elif suffix in {".txt", ".md"}:
        pages = _extract_text_file(source_path)
    elif suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        pages = _extract_image(source_path, ocr_mode, handwriting_model)
    elif suffix == ".doc":
        executable = "soffice"
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                subprocess.run(
                    [executable, "--headless", "--convert-to", "pdf", "--outdir", temp_dir, str(source_path)],
                    check=True, capture_output=True, text=True
                )
            except FileNotFoundError as exc:
                raise RuntimeError("Legacy .doc conversion requires LibreOffice (soffice) on PATH.") from exc
            converted = Path(temp_dir) / f"{source_path.stem}.pdf"
            if not converted.exists():
                raise RuntimeError("LibreOffice could not convert this DOC file to PDF.")
            pages = extract_pdf_pages(converted, ocr_mode, min_native_chars, handwriting_model)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return split_pages(pages, source_name or source_path.name, chunk_size, overlap)
