"""Wikipedia scanner using the MediaWiki Action API."""

from __future__ import annotations

import re

import httpx

from hive_ai.config import AppConfig
from hive_ai.schemas import ScanError, ScannedDocument


def _clean_wikipedia_text(text: str) -> str:
    """Normalize blank lines and section spacing in MediaWiki plain-text extracts."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class WikipediaScanner:
    """Search and extract full plain-text articles from Wikipedia."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        user_agent: str | None = None,
        lang: str = "en",
        timeout: float = 15.0,
    ) -> None:
        self.user_agent = user_agent or AppConfig().user_agent
        self.lang = lang
        self.api_url = f"https://{lang}.wikipedia.org/w/api.php"
        self._owns_client = client is None
        self.client = client or httpx.Client(
            timeout=timeout,
            headers={"User-Agent": self.user_agent},
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _get_json(self, params: dict[str, object]) -> dict:
        resp = self.client.get(
            self.api_url,
            params=params,
            headers={"User-Agent": self.user_agent},
        )
        resp.raise_for_status()
        return resp.json()

    def search_and_fetch(
        self, query: str, max_results: int = 3
    ) -> tuple[list[ScannedDocument], list[ScanError]]:
        """Search Wikipedia for `query` and fetch full article extracts."""
        docs: list[ScannedDocument] = []
        errors: list[ScanError] = []

        try:
            search_data = self._get_json(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": max_results,
                    "format": "json",
                }
            )
        except Exception as exc:
            errors.append(ScanError(source="wikipedia", target=query, reason=str(exc)))
            return docs, errors

        hits = search_data.get("query", {}).get("search", [])
        if not hits:
            return docs, errors

        page_ids = [str(hit["pageid"]) for hit in hits if "pageid" in hit]
        if not page_ids:
            return docs, errors

        try:
            pages_data = self._get_json(
                {
                    "action": "query",
                    "prop": "extracts|info",
                    "explaintext": 1,
                    "inprop": "url",
                    "pageids": "|".join(page_ids),
                    "format": "json",
                }
            )
        except Exception as exc:
            errors.append(
                ScanError(
                    source="wikipedia",
                    target="|".join(page_ids),
                    reason=f"Failed to fetch Wikipedia extracts: {exc}",
                )
            )
            return docs, errors

        pages_map = pages_data.get("query", {}).get("pages", {})
        for pid in page_ids:
            page = pages_map.get(pid)
            if not page or "missing" in page:
                continue
            extract = _clean_wikipedia_text(page.get("extract", ""))
            if not extract:
                continue
            title = page.get("title", f"Wikipedia Page {pid}")
            url = page.get("fullurl") or f"https://{self.lang}.wikipedia.org/?curid={pid}"
            docs.append(
                ScannedDocument(
                    url=url,
                    title=title,
                    source="wikipedia",
                    content=extract,
                    query=query,
                    metadata={"pageid": pid, "lang": self.lang},
                )
            )

        return docs, errors

    def fetch_page(self, title: str) -> ScannedDocument | None:
        """Fetch a single Wikipedia article by exact title."""
        data = self._get_json(
            {
                "action": "query",
                "prop": "extracts|info",
                "explaintext": 1,
                "inprop": "url",
                "titles": title,
                "redirects": 1,
                "format": "json",
            }
        )
        pages = data.get("query", {}).get("pages", {})
        for pid, page in pages.items():
            if pid == "-1" or "missing" in page:
                return None
            extract = _clean_wikipedia_text(page.get("extract", ""))
            if not extract:
                return None
            resolved_title = page.get("title", title)
            url = page.get("fullurl") or (
                f"https://{self.lang}.wikipedia.org/wiki/{resolved_title.replace(' ', '_')}"
            )
            return ScannedDocument(
                url=url,
                title=resolved_title,
                source="wikipedia",
                content=extract,
                query=title,
                metadata={"pageid": pid, "lang": self.lang},
            )
        return None
