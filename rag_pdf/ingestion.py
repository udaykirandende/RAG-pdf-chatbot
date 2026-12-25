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


def _render_page(path: Path, page_index: int, dpi: int = 220):
    try:
        import fitz
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Install PyMuPDF and Pillow to OCR scanned PDFs.") from exc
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


def _handwriting_text(image, model_name: str) -> str:
    """Experimental line-segmented TrOCR path for handwritten page images."""
    try:
        import numpy as np
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError("Install the optional handwriting dependencies: torch, transformers, and numpy.") from exc

    gray = image.convert("L")
    pixels = np.asarray(gray)
    dark = pixels < 175
    active_rows = np.where(dark.sum(axis=1) > max(5, int(pixels.shape[1] * 0.003)))[0]
    if len(active_rows) == 0:
        return ""

    # Group nearby active rows into line crops. This is a lightweight layout
    # heuristic; complex layouts, tables, and overlapping handwriting need review.
    groups = []
    start = previous = int(active_rows[0])
    for row in active_rows[1:]:
        row = int(row)
        if row - previous > 12:
            groups.append((start, previous))
            start = row
        previous = row
    groups.append((start, previous))

    recognizer = pipeline("image-to-text", model=model_name, device=-1)
    margin = max(8, int(pixels.shape[0] * 0.006))
    lines = []
    for top, bottom in groups:
        top = max(0, top - margin)
        bottom = min(pixels.shape[0], bottom + margin + 1)
        crop = image.crop((0, top, image.width, bottom))
        output = recognizer(crop, max_new_tokens=128)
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
        mode = ocr_mode
        needs_ocr = mode in {"tesseract", "trocr"} or (
            mode == "auto" and len(text) < min_native_chars
        )
        if needs_ocr:
            image = _render_page(pdf_path, page_index)
            if mode == "trocr":
                text = _handwriting_text(image, handwriting_model)
            else:
                # Auto mode uses the lightweight printed-text OCR engine.
                text = _tesseract_text(image)
        if text.strip():
            pages.append({"page": page_index + 1, "text": text.strip()})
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
               overlap: int = 150, ocr_mode: str = "auto",
               min_native_chars: int = 40,
               handwriting_model: str = "microsoft/trocr-base-handwritten") -> list[TextChunk]:
    pdf_path = Path(path)
    pages = extract_pdf_pages(pdf_path, ocr_mode, min_native_chars, handwriting_model)
    return split_pages(pages, pdf_path.name, chunk_size, overlap)
