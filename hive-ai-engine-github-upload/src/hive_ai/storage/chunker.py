"""Document chunking with boundary preservation and guaranteed forward progress."""

from __future__ import annotations

import hashlib

from hive_ai.schemas import ScannedDocument, TextChunk


def _make_chunk_id(url: str, chunk_index: int) -> str:
    url_digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return f"{url_digest}_{chunk_index:04d}"


def chunk_document(
    doc: ScannedDocument,
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[TextChunk]:
    """Split a ScannedDocument into overlapping passages without breaking mid-word."""
    text = doc.content.strip()
    if not text:
        return []

    chunk_size = max(100, chunk_size)
    overlap = max(0, min(overlap, chunk_size // 2))

    chunks: list[TextChunk] = []
    n = len(text)
    start = 0
    idx = 0

    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # Prefer paragraph boundary, then sentence end, then whitespace.
            min_cut = start + int(chunk_size * 0.5)
            cut = text.rfind("\n\n", min_cut, end)
            if cut == -1:
                cut = text.rfind(". ", min_cut, end)
                if cut != -1:
                    cut += 1
            if cut == -1:
                cut = text.rfind(" ", min_cut, end)
            if cut != -1 and cut > start:
                end = cut

        passage = text[start:end].strip()
        if passage:
            chunks.append(
                TextChunk(
                    chunk_id=_make_chunk_id(doc.url, idx),
                    doc_url=doc.url,
                    doc_title=doc.title,
                    source=doc.source,
                    chunk_index=idx,
                    text=passage,
                    metadata=dict(doc.metadata),
                )
            )
            idx += 1

        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks
