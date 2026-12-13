"""Document loaders: PDF, DOCX, TXT, MD -> list of text segments (PDF = one segment per page)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}


@dataclass
class Segment:
    text: str
    page: Optional[int] = None


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line-wrapped words
    return text.strip()


def load_file(path: str | Path) -> list[Segment]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        segments = []
        for i, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text() or "")
            if text:
                segments.append(Segment(text, page=i))
        return segments

    if ext == ".docx":
        from docx import Document

        doc = Document(str(path))
        text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [Segment(_clean(text))] if text.strip() else []

    text = _clean(path.read_text(encoding="utf-8", errors="replace"))
    return [Segment(text)] if text else []
