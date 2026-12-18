"""ResearchAgent: scans Wikipedia/YouTube/Web, searches KnowledgeBase, and answers with citations."""

from __future__ import annotations

from typing import Sequence

from hive_ai.models.inference import create_llm_backend
from hive_ai.models.registry import ModelRegistry, load_registry
from hive_ai.scanners.coordinator import InternetScanner
from hive_ai.schemas import AnswerResult, RetrievedChunk, ScanSummary, SourceType
from hive_ai.storage.knowledge_base import KnowledgeBase

_GROUNDED_SYSTEM_PROMPT = (
    "You are Hive AI, a factual research assistant. Answer the user's question "
    "using ONLY the provided scanned sources from Wikipedia, YouTube, and public websites. "
    "Cite supporting evidence inline with [1], [2], etc. matching the numbered context blocks. "
    "If the provided sources do not contain enough evidence, say clearly what is missing."
)


def _pack_context(
    chunks: Sequence[RetrievedChunk],
    max_chars: int,
    learned_context: Sequence[str] | None = None,
) -> tuple[str, list[dict]]:
    """Format learned memory + retrieved chunks within budget and build citation metadata."""
    blocks: list[str] = []
    citations: list[dict] = []
    used_chars = 0
    idx = 1

    for raw in learned_context or ():
        clean = raw.strip()
        if not clean:
            continue
        header = f"[{idx}] Learned Memory (learned) — #learned-memory"
        block = f"{header}\n{clean}"
        if blocks and used_chars + len(block) > max_chars:
            break
        blocks.append(block)
        used_chars += len(block)
        citations.append(
            {
                "index": idx,
                "title": "Learned Memory",
                "source": "learned",
                "url": "#learned-memory",
                "score": 1.0,
                "snippet": clean[:450],
            }
        )
        idx += 1

    for item in chunks:
        c = item.chunk
        header = f"[{idx}] {c.doc_title} ({c.source}) — {c.doc_url}"
        block = f"{header}\n{c.text}"
        if blocks and used_chars + len(block) > max_chars:
            break
        blocks.append(block)
        used_chars += len(block)
        citations.append(
            {
                "index": idx,
                "title": c.doc_title,
                "source": c.source,
                "url": c.doc_url,
                "score": item.score,
                "snippet": c.text[:450],
            }
        )
        idx += 1

    return "\n\n".join(blocks), citations


class ResearchAgent:
    """High-level coordinator uniting InternetScanner, KnowledgeBase, and 3-tier models."""

    def __init__(
        self,
        kb: KnowledgeBase,
        scanner: InternetScanner | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        self.kb = kb
        self.scanner = scanner or InternetScanner()
        self.registry = registry or load_registry()

    def ingest_topic(
        self,
        query: str,
        sources: Sequence[SourceType] = ("wikipedia", "youtube", "web"),
        max_per_source: int = 3,
        extra_urls: Sequence[str] | None = None,
    ) -> ScanSummary:
        """Scan selected internet sources for `query` and store results in KnowledgeBase."""
        docs, errors = self.scanner.scan(
            query=query,
            sources=sources,
            max_per_source=max_per_source,
            extra_urls=extra_urls,
        )
        stored, skipped, chunks_created = self.kb.upsert_documents(docs)
        return ScanSummary(
            query=query,
            scanned_count=len(docs),
            stored_count=stored,
            skipped_count=skipped,
            chunks_created=chunks_created,
            documents=docs,
            errors=errors,
        )

    def ask(
        self,
        question: str,
        tier: str = "auto",
        model_id: str | None = None,
        backend: str = "auto",
        live_scan: bool = False,
        sources: Sequence[SourceType] = ("wikipedia", "youtube", "web"),
        max_per_source: int = 2,
        adapter_path: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        learned_context: Sequence[str] | None = None,
    ) -> AnswerResult:
        """Answer `question` using KnowledgeBase retrieval and the selected tier/model."""
        tier_spec, model_spec = self.registry.resolve(tier=tier, model_id=model_id)

        if live_scan:
            self.ingest_topic(
                query=question,
                sources=sources,
                max_per_source=max_per_source,
            )

        retrieved = self.kb.search(
            query=question,
            top_k=tier_spec.retrieval.top_k,
            sources=list(sources) if sources else None,
        )
        context_text, citations = _pack_context(
            retrieved,
            max_chars=tier_spec.retrieval.max_context_chars,
            learned_context=learned_context,
        )

        llm, resolved_backend = create_llm_backend(
            backend=backend,
            model=model_spec,
            tier=tier_spec,
            adapter_path=adapter_path,
            base_url=base_url,
            api_key=api_key,
        )

        if not context_text.strip():
            answer = (
                "Your Knowledge Base does not have matching sources for this question yet. "
                "Run `hive-ai scan \"<topic>\"` or pass `--live` to scan Wikipedia, YouTube, and the web."
            )
        else:
            user_prompt = (
                f"Context Sources:\n{context_text}\n\n"
                f"Question: {question}\n\n"
                "Provide a clear, accurate answer with inline citations like [1]."
            )
            answer = llm.generate(_GROUNDED_SYSTEM_PROMPT, user_prompt)

        return AnswerResult(
            question=question,
            answer=answer,
            citations=citations,
            model_used=model_spec.id,
            tier_used=tier_spec.id,
            backend_used=resolved_backend,
            retrieved_chunks=retrieved,
        )
