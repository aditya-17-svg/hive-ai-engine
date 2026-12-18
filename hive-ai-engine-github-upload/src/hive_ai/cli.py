"""Rich + Click CLI for Hive AI."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import click
import httpx
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from hive_ai.agent.research_agent import ResearchAgent
from hive_ai.config import AppConfig
from hive_ai.models.hardware import detect_hardware
from hive_ai.models.registry import load_registry
from hive_ai.models.trainer import (
    build_dpo_training_plan,
    build_training_plan,
    run_dpo_training,
    run_finetuning,
)
from hive_ai.schemas import SourceType
from hive_ai.server import run_server
from hive_ai.storage.dataset_builder import export_finetune_dataset
from hive_ai.storage.knowledge_base import KnowledgeBase
from hive_ai.storage.supabase_sync import sync_supabase_interactions

console = Console()


def _parse_sources(raw: str) -> list[SourceType]:
    valid = {"wikipedia", "youtube", "web"}
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    invalid = [item for item in items if item not in valid]
    if invalid:
        raise click.BadParameter(
            f"Unsupported source(s): {', '.join(invalid)}. Choose from wikipedia, youtube, web."
        )
    if not items:
        return ["wikipedia", "youtube", "web"]
    return items  # type: ignore[return-value]


def _check_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _check_ollama(base_url: str) -> tuple[bool, list[str]]:
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.0)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return True, models
    except Exception:
        pass
    return False, []


@click.group()
def cli() -> None:
    """Hive AI: Scan Wikipedia, YouTube, and the Web into a 3-tier AI model."""


@cli.command()
def doctor() -> None:
    """Inspect local hardware, recommended model tier, and optional dependencies."""
    cfg = AppConfig()
    hw = detect_hardware()
    registry = load_registry()
    rec_tier = registry.get_tier(hw.recommended_tier)

    table = Table(title="Hive AI System Doctor", show_header=True)
    table.add_column("Check", style="bold cyan")
    table.add_column("Value")

    table.add_row("OS", hw.os_name)
    table.add_row("CPU Cores", str(hw.cpu_cores))
    table.add_row("System RAM", f"{hw.ram_gb} GB" if hw.ram_gb else "Unknown")
    table.add_row(
        "GPU / VRAM",
        f"{hw.gpu_name} ({hw.gpu_vram_gb} GB)" if hw.gpu_name else "None detected (CPU mode)",
    )
    table.add_row("Recommended Tier", f"{rec_tier.id} -> {rec_tier.name}")
    table.add_row("Default Model", rec_tier.default_model)

    ollama_ok, ollama_models = _check_ollama(cfg.ollama_base_url)
    table.add_row(
        "Ollama Server",
        f"Running ({len(ollama_models)} model(s))" if ollama_ok else "Not running (extractive fallback active)",
    )
    table.add_row("yt-dlp", "Installed" if _check_module("yt_dlp") else "Missing")
    table.add_row("PyTorch (torch)", "Installed" if _check_module("torch") else "Optional (not installed)")
    table.add_row("PEFT / TRL", "Installed" if (_check_module("peft") and _check_module("trl")) else "Optional (use Colab or pip install -r requirements-train.txt)")
    table.add_row("Knowledge Base DB", str(cfg.db_path))

    console.print(table)
    if hw.detection_notes:
        console.print("[dim]Notes: " + " | ".join(hw.detection_notes) + "[/dim]")


@cli.command()
def tiers() -> None:
    """List all 3 hardware tiers and every selectable open-weight model."""
    registry = load_registry()
    for tier in registry.list_tiers():
        table = Table(
            title=f"{tier.name}  [id={tier.id}]",
            caption=f"{tier.hardware_requirement} | Retrieval top_k={tier.retrieval.top_k}, Training={tier.training.method}",
            show_header=True,
        )
        table.add_column("Model ID", style="bold green")
        table.add_column("Display Name")
        table.add_column("Params")
        table.add_column("Est VRAM")
        table.add_column("Quality")
        table.add_column("Speed")
        table.add_column("Ollama Tag")
        table.add_column("Notes")

        for m in tier.models:
            default_badge = " (default)" if m.id == tier.default_model else ""
            table.add_row(
                f"{m.id}{default_badge}",
                m.display_name,
                f"{m.params_b}B",
                f"{m.est_vram_gb} GB",
                "*" * m.quality_rating,
                "*" * m.speed_rating,
                m.ollama_tag,
                m.notes,
            )
        console.print(table)


@cli.command()
@click.argument("query")
@click.option(
    "--sources",
    default="wikipedia,youtube,web",
    show_default=True,
    help="Comma-separated sources: wikipedia,youtube,web",
)
@click.option(
    "--urls",
    default="",
    help="Optional comma-separated direct URLs (web pages or YouTube videos).",
)
@click.option("--max-per-source", default=3, show_default=True, type=int)
@click.option("--db", "db_path", default=None, help="Path to SQLite Knowledge Base.")
def scan(
    query: str,
    sources: str,
    urls: str,
    max_per_source: int,
    db_path: str | None,
) -> None:
    """Scan Wikipedia, YouTube, and public websites for QUERY and store in Knowledge Base."""
    cfg = AppConfig()
    resolved_db = Path(db_path) if db_path else cfg.db_path
    src_list = _parse_sources(sources)
    extra_urls = [u.strip() for u in urls.split(",") if u.strip()] if urls else None

    with KnowledgeBase(resolved_db) as kb:
        agent = ResearchAgent(kb=kb)
        summary = agent.ingest_topic(
            query=query,
            sources=src_list,
            max_per_source=max_per_source,
            extra_urls=extra_urls,
        )

    console.print(
        Panel(
            f"Query: [bold]{summary.query}[/bold]\n"
            f"Scanned: {summary.scanned_count} | Stored new/updated: {summary.stored_count} "
            f"| Skipped unchanged: {summary.skipped_count} | Chunks created: {summary.chunks_created}",
            title="Scan Complete",
        )
    )

    if summary.documents:
        doc_table = Table(title="Scanned Sources")
        doc_table.add_column("Source", style="cyan")
        doc_table.add_column("Title")
        doc_table.add_column("Chars", justify="right")
        doc_table.add_column("URL")
        for doc in summary.documents:
            doc_table.add_row(doc.source, doc.title[:60], str(len(doc.content)), doc.url)
        console.print(doc_table)

    if summary.errors:
        err_table = Table(title="Warnings / Skipped Targets", style="yellow")
        err_table.add_column("Source")
        err_table.add_column("Target")
        err_table.add_column("Reason")
        for err in summary.errors:
            err_table.add_row(err.source, err.target[:50], err.reason)
        console.print(err_table)


@cli.command()
@click.argument("question")
@click.option("--tier", default="auto", show_default=True, help="auto, cpu, gpu-mid, or gpu-high")
@click.option("--model", "model_id", default=None, help="Specific model ID (see `hive-ai tiers`).")
@click.option(
    "--backend",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "ollama", "openai", "hf", "extractive"]),
)
@click.option("--adapter", "adapter_path", default=None, help="Path to fine-tuned LoRA adapter directory.")
@click.option("--live/--no-live", default=False, show_default=True, help="Scan the internet before answering.")
@click.option("--sources", default="wikipedia,youtube,web", show_default=True)
@click.option("--db", "db_path", default=None, help="Path to SQLite Knowledge Base.")
def ask(
    question: str,
    tier: str,
    model_id: str | None,
    backend: str,
    adapter_path: str | None,
    live: bool,
    sources: str,
    db_path: str | None,
) -> None:
    """Ask a question grounded in your scanned Knowledge Base using the selected model tier."""
    cfg = AppConfig()
    resolved_db = Path(db_path) if db_path else cfg.db_path
    src_list = _parse_sources(sources)

    with KnowledgeBase(resolved_db) as kb:
        agent = ResearchAgent(kb=kb)
        result = agent.ask(
            question=question,
            tier=tier,
            model_id=model_id,
            backend=backend,
            live_scan=live,
            sources=src_list,
            adapter_path=adapter_path,
        )

    console.print(
        Panel(
            result.answer,
            title=f"Hive AI Answer | tier={result.tier_used} | model={result.model_used} | backend={result.backend_used}",
        )
    )

    if result.citations:
        cite_table = Table(title="Citations")
        cite_table.add_column("#", style="bold")
        cite_table.add_column("Source", style="cyan")
        cite_table.add_column("Title")
        cite_table.add_column("Score", justify="right")
        cite_table.add_column("URL")
        for c in result.citations:
            cite_table.add_row(
                f"[{c['index']}]",
                c["source"],
                c["title"][:55],
                f"{c['score']:.3f}",
                c["url"],
            )
        console.print(cite_table)


@cli.command("kb-stats")
@click.option("--db", "db_path", default=None, help="Path to SQLite Knowledge Base.")
def kb_stats(db_path: str | None) -> None:
    """Show statistics and recent sources in the Knowledge Base."""
    cfg = AppConfig()
    resolved_db = Path(db_path) if db_path else cfg.db_path
    with KnowledgeBase(resolved_db) as kb:
        stats = kb.get_stats()

    table = Table(title="Knowledge Base Statistics")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value")
    table.add_row("Database Path", stats["db_path"])
    table.add_row("Database Size", f"{stats['db_size_kb']} KB")
    table.add_row("Total Documents", str(stats["total_documents"]))
    table.add_row("Total Chunks", str(stats["total_chunks"]))
    for src, cnt in stats["by_source"].items():
        table.add_row(f"  {src} docs", str(cnt))
    console.print(table)

    if stats["recent_documents"]:
        rec_table = Table(title="Recent Documents")
        rec_table.add_column("Source", style="cyan")
        rec_table.add_column("Title")
        rec_table.add_column("Chars", justify="right")
        rec_table.add_column("URL")
        for doc in stats["recent_documents"]:
            rec_table.add_row(doc["source"], doc["title"][:50], str(doc["chars"]), doc["url"])
        console.print(rec_table)


@cli.command("export-dataset")
@click.option(
    "--format",
    "fmt",
    default="messages",
    show_default=True,
    type=click.Choice(["messages", "alpaca", "pretrain"]),
)
@click.option("--out", "out_dir", default=None, help="Output directory for train.jsonl and val.jsonl.")
@click.option("--val-ratio", default=0.1, show_default=True, type=float)
@click.option("--min-chars", default=120, show_default=True, type=int)
@click.option("--db", "db_path", default=None, help="Path to SQLite Knowledge Base.")
def export_dataset(
    fmt: str,
    out_dir: str | None,
    val_ratio: float,
    min_chars: int,
    db_path: str | None,
) -> None:
    """Export scanned documents into train.jsonl / val.jsonl for fine-tuning."""
    cfg = AppConfig()
    resolved_db = Path(db_path) if db_path else cfg.db_path
    resolved_out = Path(out_dir) if out_dir else (cfg.datasets_dir / fmt)

    with KnowledgeBase(resolved_db) as kb:
        summary = export_finetune_dataset(
            kb=kb,
            output_dir=resolved_out,
            fmt=fmt,  # type: ignore[arg-type]
            val_ratio=val_ratio,
            min_chars=min_chars,
        )

    console.print(
        Panel(
            f"Format: {summary['format']}\n"
            f"Total examples: {summary['total_examples']} "
            f"(train={summary['train_examples']}, val={summary['val_examples']})\n"
            f"Train file: {summary['train_file']}\n"
            f"Val file: {summary['val_file']}",
            title="Dataset Exported",
        )
    )


@cli.command()
@click.option("--tier", default="auto", show_default=True, help="auto, cpu, gpu-mid, or gpu-high")
@click.option("--model", "model_id", default=None, help="Model ID from `hive-ai tiers`.")
@click.option("--train-file", required=True, help="Path to train.jsonl.")
@click.option("--val-file", default=None, help="Optional path to val.jsonl.")
@click.option("--output-dir", default=None, help="Directory to save LoRA adapter and plan.")
@click.option("--epochs", default=None, type=int, help="Override epoch count.")
@click.option("--max-steps", default=None, type=int, help="Optional max training steps.")
@click.option("--dry-run", is_flag=True, help="Validate dataset and write training_plan.json without running PyTorch.")
def train(
    tier: str,
    model_id: str | None,
    train_file: str,
    val_file: str | None,
    output_dir: str | None,
    epochs: int | None,
    max_steps: int | None,
    dry_run: bool,
) -> None:
    """Fine-tune your chosen model tier on exported web/Wikipedia/YouTube JSONL data."""
    cfg = AppConfig()
    registry = load_registry()
    tier_spec, model_spec = registry.resolve(tier=tier, model_id=model_id)
    out = Path(output_dir) if output_dir else (cfg.runs_dir / f"{tier_spec.id}-{model_spec.id}")

    plan = build_training_plan(
        tier=tier_spec,
        model=model_spec,
        train_file=train_file,
        val_file=val_file,
        output_dir=out,
        epochs=epochs,
        max_steps=max_steps,
    )
    result = run_finetuning(plan=plan, dry_run=dry_run)

    console.print(
        Panel(
            f"Status: [bold]{result['status']}[/bold]\n"
            f"Tier: {plan.tier_id} ({plan.method})\n"
            f"Model: {plan.model_id} -> {plan.hf_repo}\n"
            f"4-bit QLoRA: {plan.load_in_4bit} | LoRA r={plan.lora_r}, alpha={plan.lora_alpha}\n"
            f"Seq len: {plan.max_seq_length} | Train examples: {plan.train_examples}\n"
            f"Plan file: {result['plan_file']}",
            title="Fine-Tuning Pipeline",
        )
    )


@cli.command()
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host address.")
@click.option("--port", default=8000, show_default=True, type=int, help="Listen port.")
@click.option("--tier", default="auto", show_default=True, help="auto, cpu, gpu-mid, or gpu-high")
@click.option("--model", "model_id", default=None, help="Default model ID from `hive-ai tiers`.")
@click.option(
    "--backend",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "ollama", "openai", "hf", "extractive"]),
)
@click.option("--adapter", "adapter_path", default=None, help="Path to fine-tuned LoRA adapter directory.")
@click.option("--db", "db_path", default=None, help="Path to SQLite Knowledge Base.")
def serve(
    host: str,
    port: int,
    tier: str,
    model_id: str | None,
    backend: str,
    adapter_path: str | None,
    db_path: str | None,
) -> None:
    """Start the local HTTP API server so the web /chat UI connects to your Python model."""
    cfg = AppConfig()
    resolved_db = Path(db_path) if db_path else cfg.db_path
    console.print(
        Panel(
            f"URL: [bold]http://{host}:{port}[/bold]\n"
            f"Tier: {tier} | Model: {model_id or 'tier-default'} | Backend: {backend}\n"
            f"Adapter: {adapter_path or 'none'} | DB: {resolved_db}\n"
            "Paste this URL into /admin/training -> Local Python Hive AI Server.",
            title="Hive AI Server Starting",
        )
    )
    run_server(
        host=host,
        port=port,
        db_path=resolved_db,
        tier=tier,
        model_id=model_id,
        backend=backend,
        adapter_path=adapter_path,
    )


@cli.command("sync-supabase")
@click.option(
    "--url",
    "supabase_url",
    default=None,
    help="Supabase Project URL (or set SUPABASE_URL / VITE_SUPABASE_URL).",
)
@click.option(
    "--key",
    "supabase_key",
    default=None,
    help="Supabase API key (service role or publishable; or set SUPABASE_SERVICE_ROLE_KEY).",
)
@click.option("--out", "out_dir", default=None, help="Output directory for train_sft.jsonl and train_dpo.jsonl.")
@click.option("--db", "db_path", default=None, help="Path to SQLite Knowledge Base.")
@click.option(
    "--ingest-kb/--no-ingest-kb",
    default=True,
    show_default=True,
    help="Also store learned answers in the local SQLite Knowledge Base.",
)
@click.option("--limit", default=1000, show_default=True, type=int)
def sync_supabase(
    supabase_url: str | None,
    supabase_key: str | None,
    out_dir: str | None,
    db_path: str | None,
    ingest_kb: bool,
    limit: int,
) -> None:
    """Pull real user feedback & corrections from Supabase into SFT + DPO datasets."""
    cfg = AppConfig()
    url = supabase_url or os.environ.get("SUPABASE_URL") or os.environ.get("VITE_SUPABASE_URL")
    key = (
        supabase_key
        or os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        or os.environ.get("SUPABASE_KEY")
        or os.environ.get("VITE_SUPABASE_PUBLISHABLE_KEY")
    )
    if not url or not key:
        raise click.UsageError(
            "Provide --url and --key (or set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY)."
        )

    resolved_db = Path(db_path) if db_path else cfg.db_path
    resolved_out = Path(out_dir) if out_dir else (cfg.datasets_dir / "supabase")

    with KnowledgeBase(resolved_db) as kb:
        summary = sync_supabase_interactions(
            supabase_url=url,
            supabase_key=key,
            output_dir=resolved_out,
            kb=kb,
            ingest_kb=ingest_kb,
            limit=limit,
        )

    console.print(
        Panel(
            f"Interactions fetched: {summary['interactions_fetched']} | Learned facts: {summary['learned_fetched']}\n"
            f"SFT examples: {summary['sft_examples']} -> {summary['sft_file']}\n"
            f"DPO preference pairs: {summary['dpo_pairs']} -> {summary['dpo_file']}\n"
            f"Ingested into local KB: {summary['kb_stored']}",
            title="Supabase Sync Complete",
        )
    )


@cli.command("train-dpo")
@click.option("--tier", default="auto", show_default=True, help="auto, cpu, gpu-mid, or gpu-high")
@click.option("--model", "model_id", default=None, help="Model ID from `hive-ai tiers`.")
@click.option("--dpo-file", required=True, help="Path to train_dpo.jsonl (prompt/chosen/rejected).")
@click.option("--sft-adapter", default=None, help="Optional SFT LoRA adapter path to continue aligning.")
@click.option("--output-dir", default=None, help="Directory to save the DPO-aligned adapter.")
@click.option("--beta", default=0.1, show_default=True, type=float, help="DPO KL penalty beta.")
@click.option("--epochs", default=None, type=int, help="Override epoch count.")
@click.option("--max-steps", default=None, type=int, help="Optional max training steps.")
@click.option("--dry-run", is_flag=True, help="Validate DPO JSONL and write dpo_training_plan.json without running PyTorch.")
def train_dpo(
    tier: str,
    model_id: str | None,
    dpo_file: str,
    sft_adapter: str | None,
    output_dir: str | None,
    beta: float,
    epochs: int | None,
    max_steps: int | None,
    dry_run: bool,
) -> None:
    """Align your model with DPO preference pairs from user corrections."""
    cfg = AppConfig()
    registry = load_registry()
    tier_spec, model_spec = registry.resolve(tier=tier, model_id=model_id)
    out = (
        Path(output_dir)
        if output_dir
        else (cfg.runs_dir / f"{tier_spec.id}-{model_spec.id}-dpo")
    )

    plan = build_dpo_training_plan(
        tier=tier_spec,
        model=model_spec,
        dpo_file=dpo_file,
        output_dir=out,
        sft_adapter=sft_adapter,
        beta=beta,
        epochs=epochs,
        max_steps=max_steps,
    )
    result = run_dpo_training(plan=plan, dry_run=dry_run)

    console.print(
        Panel(
            f"Status: [bold]{result['status']}[/bold]\n"
            f"Tier: {plan.tier_id} ({plan.method})\n"
            f"Model: {plan.model_id} -> {plan.hf_repo}\n"
            f"DPO pairs: {plan.dpo_examples} | beta={plan.beta} | lr={plan.learning_rate}\n"
            f"SFT base adapter: {plan.sft_adapter or 'fresh LoRA'}\n"
            f"Plan file: {result['plan_file']}",
            title="DPO Alignment Pipeline",
        )
    )
