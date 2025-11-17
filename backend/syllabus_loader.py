from pathlib import Path
from typing import List, Tuple
import re

from pypdf import PdfReader
from docx import Document

# --- Basic loaders ---

def load_text_from_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def load_text_from_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)

def load_text_from_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def load_syllabus(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_text_from_pdf(path)
    if ext in {".doc", ".docx"}:
        return load_text_from_docx(path)
    if ext in {".txt", ".md"}:
        return load_text_from_txt(path)
    raise ValueError(f"Unsupported file type: {ext}")

# --- Simple academic chunker (unit‑aware if headers exist) ---
def split_into_chunks(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    cur = []
    cur_len = 0
    for p in paragraphs:
        if len(p) > chunk_size:
            for i in range(0, len(p), chunk_size - 50):
                chunks.append(p[i:i + (chunk_size - 50)])
            continue
        if cur_len + len(p) <= chunk_size:
            cur.append(p)
            cur_len += len(p)
        else:
            if cur:
                chunks.append("\n\n".join(cur))
            if overlap and chunks:
                tail = chunks[-1]
                cur = [tail[-overlap:]]
                cur_len = len(cur[0])
            else:
                cur, cur_len = [], 0
            cur.append(p)
            cur_len += len(p)
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks
