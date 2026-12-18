"""Public web search & respectful HTML content extraction."""

from __future__ import annotations

import re
import time
from urllib.parse import parse_qs, unquote, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from hive_ai.config import AppConfig
from hive_ai.schemas import ScanError, ScannedDocument

_BOT_WALL_MARKERS = (
    "attention required! | cloudflare",
    "just a moment...",
    "verify you are human",
    "enable javascript and cookies to continue",
    "access denied",
)


def extract_clean_text(html: str, url: str = "") -> tuple[str, str]:
    """Extract (title, cleaned_body_text) from HTML, stripping chrome and scripts."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    # Try optional trafilatura if installed for article-grade extraction.
    try:
        import trafilatura  # type: ignore

        extracted = trafilatura.extract(html, url=url or None, include_comments=False)
        if extracted and len(extracted.strip()) >= 120:
            return title or url, re.sub(r"\n{3,}", "\n\n", extracted).strip()
    except ImportError:
        pass
    except Exception:
        pass

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    container = soup.find("article") or soup.find("main")
    if container is not None:
        candidate = re.sub(r"\s+", " ", container.get_text(" ", strip=True)).strip()
        if len(candidate) >= 120:
            return title or url, candidate

    body = soup.body or soup
    paragraphs = [
        re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
        for p in body.find_all(["p", "h1", "h2", "h3", "li"])
    ]
    paragraphs = [p for p in paragraphs if len(p) >= 20]
    if paragraphs:
        text = "\n\n".join(paragraphs)
    else:
        text = re.sub(r"\s+", " ", body.get_text(" ", strip=True)).strip()

    return title or url, text


def parse_duckduckgo_results(html: str, max_results: int = 5) -> list[str]:
    """Extract clean target HTTP(S) URLs from DuckDuckGo HTML search page."""
    soup = BeautifulSoup(html, "html.parser")
    urls: list[str] = []
    seen: set[str] = set()

    for anchor in soup.select("a.result__a"):
        href = (anchor.get("href") or "").strip()
        if not href:
            continue
        if href.startswith("//"):
            href = "https:" + href

        parsed = urlparse(href)
        if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
            qs = parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                href = unquote(qs["uddg"][0])

        final_parsed = urlparse(href)
        if final_parsed.scheme not in ("http", "https"):
            continue
        if "duckduckgo.com/y.js" in href:
            continue
        if href in seen:
            continue
        seen.add(href)
        urls.append(href)
        if len(urls) >= max_results:
            break

    return urls


class WebScanner:
    """Respectful public web crawler with robots.txt checks and per-host throttling."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        user_agent: str | None = None,
        delay_seconds: float = 0.5,
        respect_robots: bool = True,
        timeout: float = 15.0,
    ) -> None:
        self.user_agent = user_agent or AppConfig().user_agent
        self.delay_seconds = delay_seconds
        self.respect_robots = respect_robots
        self._owns_client = client is None
        self.client = client or httpx.Client(
            timeout=timeout,
            headers={"User-Agent": self.user_agent},
            follow_redirects=True,
        )
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self._last_host_hit: dict[str, float] = {}

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _throttle(self, host: str) -> None:
        if self.delay_seconds <= 0:
            return
        last = self._last_host_hit.get(host)
        if last is not None:
            elapsed = time.monotonic() - last
            if elapsed < self.delay_seconds:
                time.sleep(self.delay_seconds - elapsed)
        self._last_host_hit[host] = time.monotonic()

    def _is_allowed_by_robots(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots_cache:
            robots_url = f"{origin}/robots.txt"
            parser: RobotFileParser | None = None
            try:
                resp = self.client.get(
                    robots_url, headers={"User-Agent": self.user_agent}
                )
                if resp.status_code == 200 and resp.text:
                    rp = RobotFileParser()
                    rp.set_url(robots_url)
                    rp.parse(resp.text.splitlines())
                    parser = rp
            except Exception:
                parser = None
            self._robots_cache[origin] = parser

        cached = self._robots_cache[origin]
        if cached is None:
            return True
        return cached.can_fetch(self.user_agent, url)

    def fetch_url(
        self, url: str, query: str = ""
    ) -> tuple[ScannedDocument | None, ScanError | None]:
        """Fetch a single public webpage if allowed by robots.txt and readable."""
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return None, ScanError(
                source="web", target=url, reason="Unsupported URL scheme."
            )

        if not self._is_allowed_by_robots(url):
            return None, ScanError(
                source="web", target=url, reason="Blocked by robots.txt"
            )

        self._throttle(parsed.netloc)
        try:
            resp = self.client.get(url, headers={"User-Agent": self.user_agent})
        except Exception as exc:
            return None, ScanError(source="web", target=url, reason=str(exc))

        if resp.status_code in (401, 403, 429):
            return None, ScanError(
                source="web",
                target=url,
                reason=f"Access restricted (HTTP {resp.status_code})",
            )
        if resp.status_code >= 400:
            return None, ScanError(
                source="web",
                target=url,
                reason=f"HTTP error {resp.status_code}",
            )

        content_type = resp.headers.get("content-type", "").lower()
        if "text/html" not in content_type and "text/plain" not in content_type:
            return None, ScanError(
                source="web",
                target=url,
                reason=f"Unsupported content-type: {content_type or 'unknown'}",
            )

        if "text/plain" in content_type:
            title = parsed.path.rsplit("/", 1)[-1] or parsed.netloc
            text = resp.text.strip()
        else:
            title, text = extract_clean_text(resp.text, url=url)

        lower_title = title.lower()
        if any(marker in lower_title for marker in _BOT_WALL_MARKERS):
            return None, ScanError(
                source="web",
                target=url,
                reason="Skipped anti-bot / verification page.",
            )

        if len(text) < 120:
            return None, ScanError(
                source="web",
                target=url,
                reason="Extracted content too short (<120 chars).",
            )

        return (
            ScannedDocument(
                url=str(resp.url) if getattr(resp, "url", None) else url,
                title=title,
                source="web",
                content=text,
                query=query,
                metadata={"domain": parsed.netloc},
            ),
            None,
        )

    def crawl_urls(
        self, urls: list[str], query: str = ""
    ) -> tuple[list[ScannedDocument], list[ScanError]]:
        """Fetch an explicit list of public URLs."""
        docs: list[ScannedDocument] = []
        errors: list[ScanError] = []
        for url in urls:
            doc, err = self.fetch_url(url, query=query)
            if doc is not None:
                docs.append(doc)
            if err is not None:
                errors.append(err)
        return docs, errors

    def search_and_fetch(
        self, query: str, max_results: int = 3
    ) -> tuple[list[ScannedDocument], list[ScanError]]:
        """Search the public web via DuckDuckGo HTML and extract clean pages."""
        errors: list[ScanError] = []
        try:
            resp = self.client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": self.user_agent},
            )
            resp.raise_for_status()
            urls = parse_duckduckgo_results(resp.text, max_results=max_results * 2)
        except Exception as exc:
            errors.append(ScanError(source="web", target=query, reason=str(exc)))
            return [], errors

        docs: list[ScannedDocument] = []
        for url in urls:
            if len(docs) >= max_results:
                break
            doc, err = self.fetch_url(url, query=query)
            if doc is not None:
                docs.append(doc)
            elif err is not None:
                errors.append(err)

        return docs, errors
