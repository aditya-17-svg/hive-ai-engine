"""Sync user interactions and learned knowledge from Supabase into SFT/DPO training datasets."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx

from hive_ai.schemas import ScannedDocument
from hive_ai.storage.knowledge_base import KnowledgeBase

_SFT_SYSTEM_PROMPT = (
    "You are Hive AI, a grounded research assistant trained on verified web sources "
    "and human feedback. Answer clearly, accurately, and cite evidence."
)


def normalize_supabase_url(raw_url: str) -> str:
    """Strip trailing slashes and accidental `/rest/v1` suffix from a Supabase URL."""
    cleaned = raw_url.strip().rstrip("/")
    cleaned = re.sub(r"/rest/v1$", "", cleaned, flags=re.IGNORECASE)
    if not cleaned.startswith(("http://", "https://")):
        raise ValueError(f"Invalid Supabase URL: {raw_url}")
    return cleaned


def _build_supabase_headers(supabase_key: str) -> dict[str, str]:
    key = supabase_key.strip()
    if not key:
        raise ValueError("Supabase API key cannot be empty.")
    headers = {
        "apikey": key,
        "Accept": "application/json",
    }
    if not (key.startswith("sb_publishable_") or key.startswith("sb_secret_")):
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def sync_supabase_interactions(
    supabase_url: str,
    supabase_key: str,
    output_dir: Path | str,
    kb: KnowledgeBase | None = None,
    ingest_kb: bool = True,
    limit: int = 1000,
    client: httpx.Client | None = None,
) -> dict:
    """Fetch `hive_interactions` and `hive_learned_knowledge` from Supabase and build SFT + DPO JSONL."""
    base_url = normalize_supabase_url(supabase_url)
    headers = _build_supabase_headers(supabase_key)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    owns_client = client is None
    http = client or httpx.Client(timeout=20.0)
    try:
        inter_resp = http.get(
            f"{base_url}/rest/v1/hive_interactions",
            params={"select": "*", "order": "created_at.desc", "limit": str(limit)},
            headers=headers,
        )
        inter_resp.raise_for_status()
        interactions = inter_resp.json()
        if not isinstance(interactions, list):
            interactions = []

        learned_resp = http.get(
            f"{base_url}/rest/v1/hive_learned_knowledge",
            params={"select": "*", "order": "created_at.desc", "limit": str(limit)},
            headers=headers,
        )
        learned_resp.raise_for_status()
        learned_rows = learned_resp.json()
        if not isinstance(learned_rows, list):
            learned_rows = []
    finally:
        if owns_client:
            http.close()

    sft_records: list[dict] = []
    dpo_records: list[dict] = []
    seen_sft: set[tuple[str, str]] = set()
    seen_dpo: set[tuple[str, str, str]] = set()

    for row in interactions:
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        corrected = str(row.get("corrected_answer") or "").strip()
        rating = row.get("rating")

        if not question:
            continue

        if corrected:
            chosen = corrected
            key_sft = (question, chosen)
            if key_sft not in seen_sft:
                seen_sft.add(key_sft)
                sft_records.append(
                    {
                        "messages": [
                            {"role": "system", "content": _SFT_SYSTEM_PROMPT},
                            {"role": "user", "content": question},
                            {"role": "assistant", "content": chosen},
                        ]
                    }
                )
            if answer and chosen != answer:
                key_dpo = (question, chosen, answer)
                if key_dpo not in seen_dpo:
                    seen_dpo.add(key_dpo)
                    dpo_records.append(
                        {
                            "prompt": question,
                            "chosen": chosen,
                            "rejected": answer,
                        }
                    )
        elif rating == 1 and answer:
            key_sft = (question, answer)
            if key_sft not in seen_sft:
                seen_sft.add(key_sft)
                sft_records.append(
                    {
                        "messages": [
                            {"role": "system", "content": _SFT_SYSTEM_PROMPT},
                            {"role": "user", "content": question},
                            {"role": "assistant", "content": answer},
                        ]
                    }
                )

    kb_docs: list[ScannedDocument] = []
    for row in learned_rows:
        row_id = str(row.get("id") or "")
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not question or not answer:
            continue

        key_sft = (question, answer)
        if key_sft not in seen_sft:
            seen_sft.add(key_sft)
            sft_records.append(
                {
                    "messages": [
                        {"role": "system", "content": _SFT_SYSTEM_PROMPT},
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ]
                }
            )

        if ingest_kb and kb is not None:
            doc_id = row_id or str(abs(hash((question, answer))))
            kb_docs.append(
                ScannedDocument(
                    url=f"supabase://learned/{doc_id}",
                    title=question[:120],
                    source="web",
                    query=question,
                    content=f"Question: {question}\n\nVerified Answer:\n{answer}",
                    metadata={"origin": "supabase_learned", "learned_id": doc_id},
                )
            )

    kb_stored = 0
    if ingest_kb and kb is not None and kb_docs:
        kb_stored, _, _ = kb.upsert_documents(kb_docs)

    sft_file = out_path / "train_sft.jsonl"
    dpo_file = out_path / "train_dpo.jsonl"
    manifest_file = out_path / "sync_manifest.json"

    _write_jsonl(sft_file, sft_records)
    _write_jsonl(dpo_file, dpo_records)

    summary = {
        "supabase_url": base_url,
        "interactions_fetched": len(interactions),
        "learned_fetched": len(learned_rows),
        "sft_examples": len(sft_records),
        "dpo_pairs": len(dpo_records),
        "kb_stored": kb_stored,
        "sft_file": str(sft_file),
        "dpo_file": str(dpo_file),
        "manifest_file": str(manifest_file),
    }
    with open(manifest_file, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary
