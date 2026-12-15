"""Document loaders: PDF, DOCX, TXT, MD -> list of text segments (PDF = one segment per page)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}
DEFAULT_MAX_FILE_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 1000
_UNSAFE_FILENAME_CHARS = re.compile(r'[\x00-\x1f<>:"/\\|?*]+')


@dataclass
class Segment:
    text: str
    page: Optional[int] = None


def sanitize_filename(name: str) -> str:
    """Return a safe single-component filename, rejecting path traversal."""
    # Split across both POSIX and Windows separators regardless of host OS.
    base = name.replace("\\", "/").split("/")[-1].strip()
    cleaned = _UNSAFE_FILENAME_CHARS.sub("_", base).strip(". ")
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Invalid filename: {name!r}")
    return cleaned


def safe_resolve_under(base_dir: Path, filename: str) -> Path:
    """Resolve `filename` inside `base_dir`, raising ValueError on traversal."""
    safe_name = sanitize_filename(filename)
    root = Path(base_dir).resolve()
    target = (root / safe_name).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path escapes target directory: {filename!r}")
    return target


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line-wrapped words
    return text.strip()


def load_file(
    path: str | Path,
    *,
    max_file_bytes: Optional[int] = DEFAULT_MAX_FILE_BYTES,
    max_pdf_pages: Optional[int] = DEFAULT_MAX_PDF_PAGES,
) -> list[Segment]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    if max_file_bytes is not None and max_file_bytes > 0:
        size = os.path.getsize(path)
        if size > max_file_bytes:
            raise ValueError(
                f"File '{path.name}' ({size} bytes) exceeds max_file_bytes ({max_file_bytes} bytes)."
            )

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        if max_pdf_pages is not None and max_pdf_pages > 0 and len(reader.pages) > max_pdf_pages:
            raise ValueError(
                f"PDF '{path.name}' has {len(reader.pages)} pages, exceeding max_pdf_pages ({max_pdf_pages})."
            )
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
