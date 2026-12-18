"""Streamlit Web Dashboard for Hive AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hive_ai.agent.research_agent import ResearchAgent
from hive_ai.config import AppConfig
from hive_ai.models.hardware import detect_hardware
from hive_ai.models.registry import load_registry
from hive_ai.models.trainer import build_training_plan, run_finetuning
from hive_ai.storage.dataset_builder import export_finetune_dataset
from hive_ai.storage.knowledge_base import KnowledgeBase

st.set_page_config(page_title="Hive AI", layout="wide")


@st.cache_resource
def _get_registry():
    return load_registry()


@st.cache_resource
def _get_hardware():
    return detect_hardware()


def main() -> None:
    cfg = AppConfig()
    registry = _get_registry()
    hw = _get_hardware()

    st.title("Hive AI — Internet Scanner & 3-Tier Open-Weight Assistant")
    st.caption(
        "Scan Wikipedia, YouTube transcripts, and public websites into a local Knowledge Base, "
        "query with hardware-adaptive open-weight models, and export datasets for LoRA/QLoRA fine-tuning."
    )

    with st.sidebar:
        st.header("Model Tier & Hardware")
        gpu_label = f"{hw.gpu_name} ({hw.gpu_vram_gb} GB)" if hw.gpu_name else "CPU Only"
        st.info(
            f"Detected: **{gpu_label}** | Cores: {hw.cpu_cores}\n\n"
            f"Recommended Tier: **{hw.recommended_tier}**"
        )

        tier_options = ["auto"] + [t.id for t in registry.list_tiers()]
        selected_tier_opt = st.selectbox("Hardware Tier", tier_options, index=0)
        resolved_tier_id = (
            hw.recommended_tier if selected_tier_opt == "auto" else selected_tier_opt
        )
        tier_spec = registry.get_tier(resolved_tier_id)

        model_ids = [m.id for m in tier_spec.models]
        default_idx = model_ids.index(tier_spec.default_model)
        selected_model_id = st.selectbox("Model", model_ids, index=default_idx)
        model_spec = tier_spec.get_model(selected_model_id)

        st.markdown(
            f"**{model_spec.display_name}**\n"
            f"- Params: `{model_spec.params_b}B` | Est VRAM: `{model_spec.est_vram_gb} GB`\n"
            f"- Quality: `{'★' * model_spec.quality_rating}{'☆' * (5 - model_spec.quality_rating)}`\n"
            f"- Speed: `{'★' * model_spec.speed_rating}{'☆' * (5 - model_spec.speed_rating)}`\n"
            f"- Ollama tag: `{model_spec.ollama_tag}`"
        )

        backend = st.selectbox(
            "Inference Backend",
            ["auto", "ollama", "openai", "hf", "extractive"],
            index=0,
        )
        adapter_path = st.text_input("Optional LoRA Adapter Path", value="").strip() or None
        db_path = st.text_input("Knowledge Base DB", value=str(cfg.db_path))

    with KnowledgeBase(db_path) as kb:
        stats = kb.get_stats()
        st.sidebar.divider()
        st.sidebar.metric("Stored Documents", stats["total_documents"])
        st.sidebar.metric("Indexed Chunks", stats["total_chunks"])

        tab_scan, tab_ask, tab_kb, tab_train = st.tabs(
            ["Scan Internet", "Ask AI", "Knowledge Base", "Fine-Tune Studio"]
        )

        with tab_scan:
            st.subheader("Scan Wikipedia, YouTube & Public Websites")
            query = st.text_input("Topic or Search Query", placeholder="e.g., Retrieval Augmented Generation")
            c1, c2, c3 = st.columns(3)
            use_wiki = c1.checkbox("Wikipedia", value=True)
            use_yt = c2.checkbox("YouTube Transcripts", value=True)
            use_web = c3.checkbox("Public Websites", value=True)
            max_per = st.slider("Max results per source", 1, 10, 3)
            extra_urls_raw = st.text_area(
                "Optional Direct URLs (one per line — webpages or YouTube links)",
                height=80,
            )

            if st.button("Start Internet Scan", type="primary"):
                chosen_sources = []
                if use_wiki:
                    chosen_sources.append("wikipedia")
                if use_yt:
                    chosen_sources.append("youtube")
                if use_web:
                    chosen_sources.append("web")

                if not query.strip() and not extra_urls_raw.strip():
                    st.warning("Enter a search query or at least one direct URL.")
                else:
                    extra_urls = [u.strip() for u in extra_urls_raw.splitlines() if u.strip()]
                    agent = ResearchAgent(kb=kb, registry=registry)
                    with st.spinner("Scanning sources..."):
                        summary = agent.ingest_topic(
                            query=query.strip() or "custom-urls",
                            sources=chosen_sources or ["web"],  # type: ignore[arg-type]
                            max_per_source=max_per,
                            extra_urls=extra_urls or None,
                        )
                    st.success(
                        f"Scanned {summary.scanned_count} documents | "
                        f"Stored: {summary.stored_count} | "
                        f"Skipped unchanged: {summary.skipped_count} | "
                        f"Chunks: {summary.chunks_created}"
                    )
                    if summary.documents:
                        st.dataframe(
                            [
                                {
                                    "source": d.source,
                                    "title": d.title,
                                    "chars": len(d.content),
                                    "url": d.url,
                                }
                                for d in summary.documents
                            ],
                            use_container_width=True,
                        )
                    if summary.errors:
                        with st.expander(f"Warnings ({len(summary.errors)})"):
                            for err in summary.errors:
                                st.write(f"- **{err.source}** `{err.target}`: {err.reason}")

        with tab_ask:
            st.subheader("Ask Your Scanned AI")
            question = st.text_input("Question", placeholder="What are the main ideas and tradeoffs?")
            live_scan = st.checkbox("Live-scan Wikipedia/YouTube/Web before answering", value=False)
            if st.button("Generate Answer", type="primary"):
                if not question.strip():
                    st.warning("Please enter a question.")
                else:
                    agent = ResearchAgent(kb=kb, registry=registry)
                    with st.spinner("Retrieving & synthesizing..."):
                        res = agent.ask(
                            question=question.strip(),
                            tier=resolved_tier_id,
                            model_id=selected_model_id,
                            backend=backend,
                            live_scan=live_scan,
                            adapter_path=adapter_path,
                        )
                    st.caption(
                        f"Tier: `{res.tier_used}` | Model: `{res.model_used}` | Backend: `{res.backend_used}`"
                    )
                    st.markdown(res.answer)
                    if res.citations:
                        st.subheader("Sources Cited")
                        for c in res.citations:
                            st.markdown(
                                f"**[{c['index']}]** [{c['title']}]({c['url']}) "
                                f"— `{c['source']}` (score `{c['score']:.3f}`)"
                            )

        with tab_kb:
            st.subheader("Stored Knowledge Base")
            search_q = st.text_input("Search Indexed Chunks", placeholder="Filter passages...")
            if search_q.strip():
                hits = kb.search(search_q.strip(), top_k=8)
                for h in hits:
                    with st.expander(f"[{h.chunk.source}] {h.chunk.doc_title} (score {h.score:.3f})"):
                        st.write(h.chunk.text)
                        st.caption(h.chunk.doc_url)
            else:
                docs = kb.list_documents(limit=50)
                if docs:
                    st.dataframe(docs, use_container_width=True)
                else:
                    st.info("Knowledge Base is empty. Use the Scan Internet tab to populate it.")

        with tab_train:
            st.subheader("Export Training Corpus & Configure LoRA / QLoRA")
            fmt = st.selectbox("Dataset Format", ["messages", "alpaca", "pretrain"], index=0)
            out_dir = st.text_input("Export Directory", value=str(cfg.datasets_dir / fmt))
            if st.button("Export JSONL Dataset"):
                exp = export_finetune_dataset(kb=kb, output_dir=out_dir, fmt=fmt)  # type: ignore[arg-type]
                st.success(
                    f"Exported {exp['total_examples']} examples "
                    f"(train={exp['train_examples']}, val={exp['val_examples']})"
                )
                st.json(exp)

            st.divider()
            st.markdown(
                f"### Training Plan Preview (`{tier_spec.id}` / `{model_spec.id}`)\n"
                f"- Method: `{tier_spec.training.method}` | 4-bit: `{tier_spec.training.load_in_4bit}`\n"
                f"- LoRA r/alpha: `{tier_spec.training.lora_r}/{tier_spec.training.lora_alpha}` | "
                f"Max seq len: `{tier_spec.training.max_seq_length}`"
            )
            train_file = st.text_input("train.jsonl path", value=str(Path(out_dir) / "train.jsonl"))
            val_file = st.text_input("val.jsonl path", value=str(Path(out_dir) / "val.jsonl"))
            run_out = st.text_input(
                "Adapter Output Directory",
                value=str(cfg.runs_dir / f"{tier_spec.id}-{model_spec.id}"),
            )
            dry_run = st.checkbox("Dry run only (validate & save training_plan.json)", value=True)
            if st.button("Build / Run Fine-Tuning"):
                try:
                    plan = build_training_plan(
                        tier=tier_spec,
                        model=model_spec,
                        train_file=train_file,
                        val_file=val_file,
                        output_dir=run_out,
                    )
                    res = run_finetuning(plan=plan, dry_run=dry_run)
                    st.success(f"Fine-tuning status: {res['status']}")
                    st.code(json.dumps(res, indent=2), language="json")
                except Exception as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    main()
