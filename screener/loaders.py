"""Load resumes and job descriptions into LangChain Documents."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED = {".txt", ".md", ".pdf"}


def read_text(path: str | Path) -> str:
    """Read a .txt, .md or .pdf file as plain text."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {path.suffix}. Use {sorted(SUPPORTED)}")
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def candidate_id(path: str | Path) -> str:
    """Use the file name (without extension) as the candidate's ID, e.g. 'candidate_a'."""
    return Path(path).stem


def load_resumes(folder: str | Path) -> dict[str, str]:
    """Return {candidate_id: resume_text} for every supported file in a folder."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Resume folder not found: {folder}")
    resumes = {candidate_id(p): read_text(p) for p in sorted(folder.iterdir())
               if p.suffix.lower() in SUPPORTED}
    if not resumes:
        raise ValueError(f"No resumes ({sorted(SUPPORTED)}) found in {folder}")
    return resumes


def chunk_resumes(resumes: dict[str, str], chunk_size: int = 400, overlap: int = 50) -> list[Document]:
    """Split each resume into overlapping chunks, tagging every chunk with its candidate."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    docs = []
    for cid, text in resumes.items():
        for i, chunk in enumerate(splitter.split_text(text)):
            docs.append(Document(page_content=chunk, metadata={"candidate": cid, "chunk": i}))
    return docs


def extract_requirements(job_description: str) -> list[str]:
    """Pull individual requirements out of a JD: bullet points or lines under requirement headings.

    Falls back to sentences if the JD has no bullets.
    """
    lines = [l.strip() for l in job_description.splitlines()]
    bullets = [re.sub(r"^[-*•\d.)\s]+", "", l).strip() for l in lines if re.match(r"^\s*([-*•]|\d+[.)])\s+", l)]
    bullets = [b for b in bullets if len(b) > 3]
    if bullets:
        return bullets
    sentences = re.split(r"(?<=[.!?])\s+", job_description.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 10]
