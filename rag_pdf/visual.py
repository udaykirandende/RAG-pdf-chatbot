"""Conditional visual-query routing and PDF/image evidence loading."""
from pathlib import Path
import re

_VISUAL_TERMS = re.compile(
    r"\b(diagram|figure|circuit|schematic|graph|plot|chart|flowchart|waveform|"
    r"bode|root locus|block diagram|drawn|sketch|shown|illustration|image|"
    r"picture|curve|axis|axes|symbol|layout)\b", re.IGNORECASE
)
_VISUAL_REFERENTS = re.compile(
    r"\b(this|these|the)\s+\w+\s+(do|does|show|shows|represent|represents|"
    r"indicate|indicates|output|input|shape|connection|working)\b", re.IGNORECASE
)


def requires_visual_evidence(query: str) -> bool:
    """Route explicit diagram/visual questions without invoking vision for ordinary queries."""
    return bool(_VISUAL_TERMS.search(query) or _VISUAL_REFERENTS.search(query))


def load_visual_evidence(evidence: list[dict], upload_dir: str | Path,
                         max_pages: int = 3, dpi: int = 150) -> list[dict]:
    from .ingestion import _render_page
    root = Path(upload_dir)
    seen, images = set(), []
    for item in evidence:
        meta = item.get("metadata", {})
        source = meta.get("source")
        page_number = int(meta.get("page", 1))
        key = (source, page_number)
        if not source or key in seen or len(images) >= max_pages:
            continue
        seen.add(key)
        path = root / source
        if not path.exists():
            continue
        try:
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                image = _render_page(path, page_number - 1, dpi=dpi)
            elif suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                from PIL import Image
                image = Image.open(path).convert("RGB")
            else:
                continue
            images.append({"source": source, "page": page_number, "image": image})
        except Exception:
            continue
    return images
