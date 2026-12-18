"""Export scanned knowledge into clean JSONL datasets for LoRA/QLoRA fine-tuning."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Literal

from hive_ai.storage.knowledge_base import KnowledgeBase

DatasetFormat = Literal["messages", "alpaca", "pretrain"]

_SYSTEM_PROMPT = (
    "You are Hive AI, a research assistant trained on verified web, Wikipedia, "
    "and YouTube sources. Answer clearly, stay grounded in the evidence, and cite sources."
)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def export_finetune_dataset(
    kb: KnowledgeBase,
    output_dir: Path | str,
    fmt: DatasetFormat = "messages",
    val_ratio: float = 0.1,
    min_chars: int = 120,
    seed: int = 42,
) -> dict:
    """Convert stored KnowledgeBase chunks/documents into train.jsonl and val.jsonl."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    seen_texts: set[str] = set()

    if fmt == "pretrain":
        for doc in kb.iter_documents():
            body = doc.content.strip()
            if len(body) < min_chars or body in seen_texts:
                continue
            seen_texts.add(body)
            records.append(
                {
                    "text": f"# {doc.title}\nSource ({doc.source}): {doc.url}\n\n{body}",
                    "source": doc.source,
                    "url": doc.url,
                }
            )
    else:
        for chunk in kb.iter_chunks():
            passage = chunk.text.strip()
            if len(passage) < min_chars or passage in seen_texts:
                continue
            seen_texts.add(passage)

            prompt_q = (
                f"Summarize the key facts from '{chunk.doc_title}' ({chunk.source}) "
                f"and cite the source."
            )
            grounded_answer = (
                f"Based on {chunk.doc_title} [1]:\n\n{passage}\n\n"
                f"Source [1]: {chunk.doc_url}"
            )

            if fmt == "messages":
                records.append(
                    {
                        "messages": [
                            {"role": "system", "content": _SYSTEM_PROMPT},
                            {"role": "user", "content": prompt_q},
                            {"role": "assistant", "content": grounded_answer},
                        ]
                    }
                )
            elif fmt == "alpaca":
                records.append(
                    {
                        "instruction": prompt_q,
                        "input": f"Source type: {chunk.source} | Title: {chunk.doc_title}",
                        "output": grounded_answer,
                    }
                )
            else:
                raise ValueError(f"Unsupported dataset format: {fmt}")

    rng = random.Random(seed)
    rng.shuffle(records)

    if len(records) <= 1 or val_ratio <= 0:
        train_records = records
        val_records: list[dict] = []
    else:
        val_count = max(1, int(round(len(records) * val_ratio)))
        val_count = min(val_count, len(records) - 1)
        val_records = records[:val_count]
        train_records = records[val_count:]

    train_file = out_path / "train.jsonl"
    val_file = out_path / "val.jsonl"
    manifest_file = out_path / "dataset_manifest.json"

    _write_jsonl(train_file, train_records)
    _write_jsonl(val_file, val_records)

    summary = {
        "format": fmt,
        "total_examples": len(records),
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "train_file": str(train_file),
        "val_file": str(val_file),
    }
    with open(manifest_file, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary
