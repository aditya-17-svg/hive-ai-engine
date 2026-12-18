"""Local Starlette HTTP API server connecting Hive AI web UI to Python models & scanners."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from hive_ai.agent.research_agent import ResearchAgent
from hive_ai.models.registry import load_registry
from hive_ai.scanners.coordinator import InternetScanner
from hive_ai.schemas import SourceType
from hive_ai.storage.knowledge_base import KnowledgeBase

_VALID_SOURCES = {"wikipedia", "youtube", "web"}


def _normalize_sources(raw: Any) -> list[SourceType]:
    if not raw or not isinstance(raw, (list, tuple)):
        return ["wikipedia", "youtube", "web"]
    cleaned = [str(s).strip().lower() for s in raw if str(s).strip().lower() in _VALID_SOURCES]
    return cleaned or ["wikipedia", "youtube", "web"]  # type: ignore[return-value]


def create_app(
    db_path: Path | str,
    default_tier: str = "auto",
    default_model: str | None = None,
    default_backend: str = "auto",
    adapter_path: str | None = None,
    scanner: InternetScanner | None = None,
) -> Starlette:
    """Create the ASGI Starlette app exposing /health, /api/stats, /api/scan, and /api/chat."""
    kb = KnowledgeBase(db_path)
    registry = load_registry()
    agent = ResearchAgent(kb=kb, scanner=scanner, registry=registry)
    resolved_tier, resolved_model = registry.resolve(
        tier=default_tier, model_id=default_model
    )

    async def health(request: Request) -> JSONResponse:
        del request
        stats = kb.get_stats()
        return JSONResponse(
            {
                "status": "ok",
                "tier": resolved_tier.id,
                "model": resolved_model.id,
                "backend": default_backend,
                "adapter": adapter_path,
                "kb_documents": stats["total_documents"],
            }
        )

    async def api_stats(request: Request) -> JSONResponse:
        del request
        return JSONResponse(kb.get_stats())

    async def api_scan(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError):
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

        if not isinstance(payload, dict):
            return JSONResponse({"error": "JSON object expected."}, status_code=400)

        query = str(payload.get("query") or "").strip()
        if not query:
            return JSONResponse({"error": "Field 'query' is required."}, status_code=400)

        sources = _normalize_sources(payload.get("sources"))
        max_per_source = int(payload.get("max_per_source") or 3)
        raw_urls = payload.get("extra_urls")
        extra_urls: Sequence[str] | None = (
            [str(u).strip() for u in raw_urls if str(u).strip()]
            if isinstance(raw_urls, list)
            else None
        )

        summary = agent.ingest_topic(
            query=query,
            sources=sources,
            max_per_source=max_per_source,
            extra_urls=extra_urls,
        )
        return JSONResponse(summary.model_dump())

    async def api_chat(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError):
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

        if not isinstance(payload, dict):
            return JSONResponse({"error": "JSON object expected."}, status_code=400)

        question = str(payload.get("question") or "").strip()
        if not question:
            return JSONResponse({"error": "Field 'question' is required."}, status_code=400)

        tier = str(payload.get("tier") or default_tier)
        model_id = payload.get("model") or default_model
        backend = str(payload.get("backend") or default_backend)
        live_scan = bool(payload.get("live_scan", False))
        sources = _normalize_sources(payload.get("sources"))

        raw_learned = payload.get("learned_context")
        learned_context = (
            [str(item) for item in raw_learned if str(item).strip()]
            if isinstance(raw_learned, list)
            else None
        )

        try:
            result = agent.ask(
                question=question,
                tier=tier,
                model_id=model_id,
                backend=backend,
                live_scan=live_scan,
                sources=sources,
                adapter_path=adapter_path,
                learned_context=learned_context,
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        return JSONResponse(
            {
                "answer": result.answer,
                "citations": result.citations,
                "model_used": result.model_used,
                "tier_used": result.tier_used,
                "backend_used": result.backend_used,
            }
        )

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        del app
        try:
            yield
        finally:
            kb.close()

    routes = [
        Route("/health", endpoint=health, methods=["GET"]),
        Route("/api/stats", endpoint=api_stats, methods=["GET"]),
        Route("/api/scan", endpoint=api_scan, methods=["POST"]),
        Route("/api/chat", endpoint=api_chat, methods=["POST"]),
    ]
    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ]
    return Starlette(
        routes=routes,
        middleware=middleware,
        lifespan=lifespan,
    )


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: Path | str | None = None,
    tier: str = "auto",
    model_id: str | None = None,
    backend: str = "auto",
    adapter_path: str | None = None,
) -> None:
    """Launch uvicorn serving the Hive AI Starlette application."""
    import uvicorn  # type: ignore

    from hive_ai.config import AppConfig

    resolved_db = Path(db_path) if db_path else AppConfig().db_path
    app = create_app(
        db_path=resolved_db,
        default_tier=tier,
        default_model=model_id,
        default_backend=backend,
        adapter_path=adapter_path,
    )
    uvicorn.run(app, host=host, port=port)
