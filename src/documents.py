"""Load Markdown policies and cut them into paragraph-aware, citable chunks."""

from __future__ import annotations

from pathlib import Path

from .models import Chunk, SourceDocument


def load_documents(source_dir: Path) -> list[SourceDocument]:
    """Stable document ID = file stem; title = the level-one heading."""
    docs: list[SourceDocument] = []
    for path in sorted(source_dir.glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if not lines or not lines[0].startswith("# "):
            raise ValueError(f"{path.name} must start with a level-one Markdown title")
        docs.append(
            SourceDocument(
                document_id=path.stem,
                title=lines[0][2:].strip(),
                text="\n".join(lines[1:]).strip(),
            )
        )
    if not docs:
        raise ValueError(f"no Markdown sources in {source_dir}")
    return docs


def _windows(words: list[str], max_words: int, overlap: int) -> list[str]:
    if len(words) <= max_words:
        return [" ".join(words)]
    step = max_words - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than max_words")
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return out


def chunk_documents(
    documents: list[SourceDocument], max_words: int = 90, overlap_words: int = 15
) -> list[Chunk]:
    """One chunk per paragraph; only paragraphs longer than max_words are windowed."""
    chunks: list[Chunk] = []
    for doc in documents:
        position = 0
        for paragraph in doc.text.split("\n\n"):
            words = paragraph.split()
            if not words:
                continue
            for passage in _windows(words, max_words, overlap_words):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.document_id}-{position}",
                        document_id=doc.document_id,
                        title=doc.title,
                        position=position,
                        text=passage,
                    )
                )
                position += 1
    return chunks
