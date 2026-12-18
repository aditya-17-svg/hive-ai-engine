"""Tests for chunking, embeddings, SQLite FTS5+vector KnowledgeBase, and JSONL export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hive_ai.schemas import ScannedDocument
from hive_ai.storage.chunker import chunk_document
from hive_ai.storage.dataset_builder import export_finetune_dataset
from hive_ai.storage.embeddings import HashingTfidfEmbedder
from hive_ai.storage.knowledge_base import KnowledgeBase


class TestKnowledgeBaseAndDataset(unittest.TestCase):
    def test_chunk_document_preserves_overlap_and_finishes(self) -> None:
        long_text = " ".join(f"Sentence {i} discusses transformers and retrieval." for i in range(60))
        doc = ScannedDocument(
            url="https://en.wikipedia.org/wiki/Test",
            title="Test",
            source="wikipedia",
            content=long_text,
        )
        chunks = chunk_document(doc, chunk_size=300, overlap=60)
        self.assertGreater(len(chunks), 3)
        self.assertEqual(chunks[0].chunk_index, 0)
        self.assertEqual(chunks[-1].chunk_index, len(chunks) - 1)

    def test_hashing_embedder_unit_norm_and_similarity(self) -> None:
        embedder = HashingTfidfEmbedder(dim=384)
        vecs = embedder.embed(
            [
                "Quantum computing uses qubits and superposition.",
                "Chocolate cake recipes require flour and sugar.",
                "Qubits and quantum gates power quantum computers.",
            ]
        )
        self.assertEqual(vecs.shape, (3, 384))
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, np.ones(3), atol=1e-5)
        sim_related = float(np.dot(vecs[0], vecs[2]))
        sim_unrelated = float(np.dot(vecs[0], vecs[1]))
        self.assertGreater(sim_related, sim_unrelated)

    def test_knowledge_base_dedup_hybrid_search_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "kb.db"
            docs = [
                ScannedDocument(
                    url="https://en.wikipedia.org/wiki/QLoRA",
                    title="QLoRA Fine-Tuning",
                    source="wikipedia",
                    content=(
                        "QLoRA quantizes a pretrained language model to 4-bit NormalFloat "
                        "and trains low-rank adapter weights (LoRA) to cut GPU memory usage dramatically."
                    )
                    * 2,
                ),
                ScannedDocument(
                    url="https://www.youtube.com/watch?v=yt1",
                    title="Cooking Pasta Fast",
                    source="youtube",
                    content=(
                        "Boil salted water, cook spaghetti al dente for eight minutes, "
                        "and toss with garlic olive oil and parmesan."
                    )
                    * 2,
                ),
            ]

            with KnowledgeBase(db_path) as kb:
                stored, skipped, chunks_created = kb.upsert_documents(docs)
                self.assertEqual(stored, 2)
                self.assertEqual(skipped, 0)
                self.assertGreaterEqual(chunks_created, 2)

                # Re-upserting identical docs should skip them cleanly.
                stored2, skipped2, chunks2 = kb.upsert_documents(docs)
                self.assertEqual(stored2, 0)
                self.assertEqual(skipped2, 2)
                self.assertEqual(chunks2, 0)

                # Punctuation-heavy query should not break FTS5 and must rank QLoRA first.
                hits = kb.search("How does 4-bit QLoRA reduce GPU memory?! (LoRA)", top_k=2)
                self.assertEqual(len(hits), 2)
                self.assertEqual(hits[0].chunk.doc_title, "QLoRA Fine-Tuning")

                # Source filtering works.
                yt_hits = kb.search("QLoRA", top_k=5, sources=["youtube"])
                self.assertTrue(all(h.chunk.source == "youtube" for h in yt_hits))

                # Export all 3 dataset formats.
                for fmt in ("messages", "alpaca", "pretrain"):
                    out_dir = Path(tmp) / f"ds_{fmt}"
                    res = export_finetune_dataset(kb, out_dir, fmt=fmt, val_ratio=0.5)
                    self.assertEqual(res["total_examples"], 2)
                    train_lines = Path(res["train_file"]).read_text(encoding="utf-8").strip().splitlines()
                    val_lines = Path(res["val_file"]).read_text(encoding="utf-8").strip().splitlines()
                    self.assertEqual(len(train_lines) + len(val_lines), 2)
                    sample = json.loads(train_lines[0])
                    if fmt == "messages":
                        self.assertIn("messages", sample)
                    elif fmt == "alpaca":
                        self.assertIn("instruction", sample)
                    else:
                        self.assertIn("text", sample)


if __name__ == "__main__":
    unittest.main()
