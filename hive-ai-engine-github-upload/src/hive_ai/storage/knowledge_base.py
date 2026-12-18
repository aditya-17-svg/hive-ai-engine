"""Hybrid SQLite FTS5 + NumPy vector Knowledge Base."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Sequence

import numpy as np

from hive_ai.schemas import RetrievedChunk, ScannedDocument, TextChunk
from hive_ai.storage.chunker import chunk_document
from hive_ai.storage.embeddings import BaseEmbedder, HashingTfidfEmbedder

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _sanitize_fts_query(query: str) -> str:
    """Build a safe FTS5 OR query from user text without punctuation syntax errors."""
    tokens = _FTS_TOKEN_RE.findall(query.lower())
    if not tokens:
        return ""
    seen: list[str] = []
    for tok in tokens:
        if len(tok) >= 2 and tok not in seen:
            seen.append(tok)
    if not seen:
        seen = tokens[:5]
    return " OR ".join(f'"{t}"' for t in seen[:12])


class KnowledgeBase:
    """Persistent dual-use store for scanned documents, FTS5 keyword index, and vectors."""

    def __init__(
        self,
        db_path: Path | str,
        embedder: BaseEmbedder | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder: BaseEmbedder = embedder or HashingTfidfEmbedder()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def __enter__(self) -> KnowledgeBase:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    url TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    query TEXT NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    fetched_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_url TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    embedder_name TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    FOREIGN KEY (doc_url) REFERENCES documents(url) ON DELETE CASCADE
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_doc_url ON chunks(doc_url)"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)"
            )
            self.conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_title,
                    text,
                    source UNINDEXED
                )
                """
            )

    def upsert_documents(
        self,
        docs: Sequence[ScannedDocument],
        chunk_size: int = 900,
        overlap: int = 150,
    ) -> tuple[int, int, int]:
        """Insert or update documents, deduplicating unchanged content by hash.

        Returns (stored_docs, skipped_unchanged, chunks_created).
        """
        stored = 0
        skipped = 0
        chunks_created = 0

        with self.conn:
            for doc in docs:
                existing = self.conn.execute(
                    "SELECT content_hash FROM documents WHERE url = ?",
                    (doc.url,),
                ).fetchone()
                if existing is not None and existing["content_hash"] == doc.content_hash:
                    skipped += 1
                    continue

                # Remove old chunks & FTS rows if URL content updated.
                old_chunk_ids = [
                    r["chunk_id"]
                    for r in self.conn.execute(
                        "SELECT chunk_id FROM chunks WHERE doc_url = ?", (doc.url,)
                    ).fetchall()
                ]
                if old_chunk_ids:
                    placeholders = ",".join("?" for _ in old_chunk_ids)
                    self.conn.execute(
                        f"DELETE FROM chunks_fts WHERE chunk_id IN ({placeholders})",
                        old_chunk_ids,
                    )
                    self.conn.execute(
                        "DELETE FROM chunks WHERE doc_url = ?", (doc.url,)
                    )

                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO documents
                    (url, title, source, query, content, content_hash, metadata_json, fetched_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.url,
                        doc.title,
                        doc.source,
                        doc.query,
                        doc.content,
                        doc.content_hash,
                        json.dumps(doc.metadata, ensure_ascii=False),
                        doc.fetched_at,
                    ),
                )

                chunks = chunk_document(doc, chunk_size=chunk_size, overlap=overlap)
                if chunks:
                    vectors = self.embedder.embed([c.text for c in chunks])
                    for chunk, vec in zip(chunks, vectors):
                        vec_bytes = np.asarray(vec, dtype=np.float32).tobytes()
                        meta_json = json.dumps(chunk.metadata, ensure_ascii=False)
                        self.conn.execute(
                            """
                            INSERT OR REPLACE INTO chunks
                            (chunk_id, doc_url, doc_title, source, chunk_index, text,
                             embedding, embedder_name, metadata_json)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                chunk.chunk_id,
                                chunk.doc_url,
                                chunk.doc_title,
                                chunk.source,
                                chunk.chunk_index,
                                chunk.text,
                                vec_bytes,
                                self.embedder.name,
                                meta_json,
                            ),
                        )
                        self.conn.execute(
                            """
                            INSERT INTO chunks_fts (chunk_id, doc_title, text, source)
                            VALUES (?, ?, ?, ?)
                            """,
                            (chunk.chunk_id, chunk.doc_title, chunk.text, chunk.source),
                        )
                    chunks_created += len(chunks)

                stored += 1

        return stored, skipped, chunks_created

    def search(
        self,
        query: str,
        top_k: int = 6,
        sources: Sequence[str] | None = None,
        alpha: float = 0.55,
    ) -> list[RetrievedChunk]:
        """Hybrid search combining FTS5 BM25 keyword scores and dense vector cosine similarity."""
        if top_k <= 0:
            return []

        source_filter = list(sources) if sources else None
        where_clause = ""
        params: list[object] = []
        if source_filter:
            placeholders = ",".join("?" for _ in source_filter)
            where_clause = f"WHERE source IN ({placeholders})"
            params.extend(source_filter)

        rows = self.conn.execute(
            f"""
            SELECT chunk_id, doc_url, doc_title, source, chunk_index, text,
                   embedding, embedder_name, metadata_json
            FROM chunks
            {where_clause}
            """,
            params,
        ).fetchall()

        if not rows:
            return []

        # 1. Compute FTS5 BM25 scores (note: SQLite bm25() returns negative values; lower is better).
        bm25_raw: dict[str, float] = {}
        fts_query = _sanitize_fts_query(query)
        if fts_query:
            try:
                fts_sql = (
                    "SELECT chunk_id, -bm25(chunks_fts) AS pos_score "
                    "FROM chunks_fts WHERE chunks_fts MATCH ?"
                )
                fts_params: list[object] = [fts_query]
                if source_filter:
                    placeholders = ",".join("?" for _ in source_filter)
                    fts_sql += f" AND source IN ({placeholders})"
                    fts_params.extend(source_filter)
                fts_sql += " ORDER BY pos_score DESC LIMIT ?"
                fts_params.append(max(50, top_k * 8))
                for fts_row in self.conn.execute(fts_sql, fts_params).fetchall():
                    bm25_raw[fts_row["chunk_id"]] = max(0.0, float(fts_row["pos_score"]))
            except sqlite3.OperationalError:
                bm25_raw = {}

        max_bm25 = max(bm25_raw.values(), default=0.0)

        # 2. Compute dense cosine similarity with query embedding.
        q_vec = self.embedder.embed([query])[0]
        q_dim = q_vec.shape[0]

        scored: list[RetrievedChunk] = []
        for row in rows:
            cid = row["chunk_id"]
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            if vec.shape[0] == q_dim:
                vec_score = float(np.dot(q_vec, vec))
                vec_score = max(0.0, min(1.0, (vec_score + 1.0) / 2.0 if vec_score < 0 else vec_score))
            else:
                vec_score = 0.0

            bm25_norm = (bm25_raw.get(cid, 0.0) / max_bm25) if max_bm25 > 0 else 0.0
            combined = alpha * vec_score + (1.0 - alpha) * bm25_norm

            chunk = TextChunk(
                chunk_id=cid,
                doc_url=row["doc_url"],
                doc_title=row["doc_title"],
                source=row["source"],
                chunk_index=row["chunk_index"],
                text=row["text"],
                metadata=json.loads(row["metadata_json"] or "{}"),
            )
            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(combined, 6),
                    bm25_score=round(bm25_norm, 6),
                    vector_score=round(vec_score, 6),
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def list_documents(
        self, source: str | None = None, limit: int = 50
    ) -> list[dict]:
        """List stored documents ordered by most recently fetched."""
        sql = (
            "SELECT url, title, source, query, length(content) AS chars, fetched_at "
            "FROM documents"
        )
        params: list[object] = []
        if source:
            sql += " WHERE source = ?"
            params.append(source)
        sql += " ORDER BY fetched_at DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def iter_documents(self) -> list[ScannedDocument]:
        """Return all stored documents as ScannedDocument objects."""
        rows = self.conn.execute(
            "SELECT url, title, source, query, content, content_hash, metadata_json, fetched_at "
            "FROM documents ORDER BY fetched_at ASC"
        ).fetchall()
        return [
            ScannedDocument(
                url=r["url"],
                title=r["title"],
                source=r["source"],
                query=r["query"],
                content=r["content"],
                content_hash=r["content_hash"],
                metadata=json.loads(r["metadata_json"] or "{}"),
                fetched_at=r["fetched_at"],
            )
            for r in rows
        ]

    def iter_chunks(self) -> list[TextChunk]:
        """Return all stored chunks ordered by document and chunk index."""
        rows = self.conn.execute(
            "SELECT chunk_id, doc_url, doc_title, source, chunk_index, text, metadata_json "
            "FROM chunks ORDER BY doc_url ASC, chunk_index ASC"
        ).fetchall()
        return [
            TextChunk(
                chunk_id=r["chunk_id"],
                doc_url=r["doc_url"],
                doc_title=r["doc_title"],
                source=r["source"],
                chunk_index=r["chunk_index"],
                text=r["text"],
                metadata=json.loads(r["metadata_json"] or "{}"),
            )
            for r in rows
        ]

    def get_stats(self) -> dict:
        """Return summary statistics about the Knowledge Base."""
        total_docs = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        total_chunks = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        by_source_rows = self.conn.execute(
            "SELECT source, COUNT(*) AS cnt FROM documents GROUP BY source"
        ).fetchall()
        by_source = {r["source"]: r["cnt"] for r in by_source_rows}
        db_size_kb = (
            round(self.db_path.stat().st_size / 1024.0, 1)
            if self.db_path.exists()
            else 0.0
        )
        recent = self.list_documents(limit=10)
        return {
            "db_path": str(self.db_path),
            "db_size_kb": db_size_kb,
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "by_source": by_source,
            "recent_documents": recent,
        }
