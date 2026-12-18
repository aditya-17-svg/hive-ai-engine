"""Coordinator combining Wikipedia, YouTube, and public Web scanners."""

from __future__ import annotations

from typing import Sequence

from hive_ai.schemas import ScanError, ScannedDocument, SourceType
from hive_ai.scanners.web import WebScanner
from hive_ai.scanners.wikipedia import WikipediaScanner
from hive_ai.scanners.youtube import YouTubeScanner


class InternetScanner:
    """Orchestrates multi-source internet scanning with isolation and deduplication."""

    def __init__(
        self,
        wikipedia: WikipediaScanner | None = None,
        youtube: YouTubeScanner | None = None,
        web: WebScanner | None = None,
    ) -> None:
        self.wikipedia = wikipedia or WikipediaScanner()
        self.youtube = youtube or YouTubeScanner()
        self.web = web or WebScanner()

    def close(self) -> None:
        self.wikipedia.close()
        self.youtube.close()
        self.web.close()

    def scan(
        self,
        query: str,
        sources: Sequence[SourceType] = ("wikipedia", "youtube", "web"),
        max_per_source: int = 3,
        extra_urls: Sequence[str] | None = None,
    ) -> tuple[list[ScannedDocument], list[ScanError]]:
        """Scan selected sources for `query` and optional direct URLs."""
        all_docs: list[ScannedDocument] = []
        all_errors: list[ScanError] = []

        for source in sources:
            try:
                if source == "wikipedia":
                    docs, errs = self.wikipedia.search_and_fetch(
                        query, max_results=max_per_source
                    )
                elif source == "youtube":
                    docs, errs = self.youtube.search_and_fetch(
                        query, max_results=max_per_source
                    )
                elif source == "web":
                    docs, errs = self.web.search_and_fetch(
                        query, max_results=max_per_source
                    )
                else:
                    continue
                all_docs.extend(docs)
                all_errors.extend(errs)
            except Exception as exc:
                all_errors.append(
                    ScanError(source=source, target=query, reason=str(exc))
                )

        if extra_urls:
            for url in extra_urls:
                clean_url = url.strip()
                if not clean_url:
                    continue
                if "youtube.com/" in clean_url or "youtu.be/" in clean_url:
                    doc, err = self.youtube.fetch_url(clean_url, query=query)
                else:
                    doc, err = self.web.fetch_url(clean_url, query=query)
                if doc is not None:
                    all_docs.append(doc)
                if err is not None:
                    all_errors.append(err)

        deduped: list[ScannedDocument] = []
        seen_urls: set[str] = set()
        for doc in all_docs:
            key = doc.url.rstrip("/")
            if key in seen_urls:
                continue
            seen_urls.add(key)
            deduped.append(doc)

        return deduped, all_errors
