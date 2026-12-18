"""Offline mocked tests for Wikipedia, YouTube, Web, and InternetScanner."""

from __future__ import annotations

import json
import unittest

import httpx

from hive_ai.scanners.coordinator import InternetScanner
from hive_ai.scanners.web import WebScanner, extract_clean_text, parse_duckduckgo_results
from hive_ai.scanners.wikipedia import WikipediaScanner
from hive_ai.scanners.youtube import (
    YouTubeScanner,
    parse_json3_transcript,
    parse_vtt_or_srt,
)


class _FakeYDL:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def extract_info(self, target: str, download: bool = False) -> dict:
        del target, download
        return self._payload


class TestScanners(unittest.TestCase):
    def test_wikipedia_scanner_mocked(self) -> None:
        seen_headers: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_headers.append(request.headers.get("user-agent", ""))
            action_list = request.url.params.get("list")
            if action_list == "search":
                return httpx.Response(
                    200,
                    json={
                        "query": {
                            "search": [{"pageid": 101, "title": "Retrieval-augmented generation"}]
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "101": {
                                "pageid": 101,
                                "title": "Retrieval-augmented generation",
                                "fullurl": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
                                "extract": "Retrieval-augmented generation combines neural retrieval with language models.\n\n\n\nIt grounds outputs in external facts.",
                            }
                        }
                    }
                },
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        scanner = WikipediaScanner(client=client)
        docs, errors = scanner.search_and_fetch("retrieval augmented generation", max_results=2)

        self.assertEqual(errors, [])
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].source, "wikipedia")
        self.assertIn("neural retrieval", docs[0].content)
        self.assertNotIn("\n\n\n", docs[0].content)
        self.assertTrue(all("HiveAI" in ua for ua in seen_headers))

    def test_youtube_transcript_parsers_and_scanner(self) -> None:
        vtt = (
            "WEBVTT\nKind: captions\nLanguage: en\n\n"
            "00:00:00.000 --> 00:00:02.000\n"
            "<c>Hello world</c>\n\n"
            "00:00:02.000 --> 00:00:04.000\n"
            "Hello world\n"
            "Transformers use self-attention.\n"
        )
        self.assertEqual(parse_vtt_or_srt(vtt), "Hello world Transformers use self-attention.")

        json3 = json.dumps(
            {
                "events": [
                    {"segs": [{"utf8": "Neural networks "}, {"utf8": "learn patterns."}]},
                    {"segs": [{"utf8": "\nAttention scales well."}]},
                ]
            }
        )
        self.assertEqual(
            parse_json3_transcript(json3),
            "Neural networks learn patterns. Attention scales well.",
        )

        def sub_handler(request: httpx.Request) -> httpx.Response:
            if "subs.vtt" in str(request.url):
                return httpx.Response(200, text=vtt)
            return httpx.Response(404)

        ydl_payload = {
            "entries": [
                {
                    "title": "Attention Explained",
                    "webpage_url": "https://www.youtube.com/watch?v=abc123",
                    "uploader": "ML Channel",
                    "duration": 300,
                    "upload_date": "20250101",
                    "description": "Deep dive into attention.",
                    "subtitles": {
                        "en": [{"ext": "vtt", "url": "https://captions.local/subs.vtt"}]
                    },
                },
                {
                    "title": "No Captions Video",
                    "webpage_url": "https://www.youtube.com/watch?v=def456",
                    "uploader": "ML Channel",
                    "description": "Fallback video description explaining QLoRA memory savings in detail.",
                    "subtitles": {},
                    "automatic_captions": {},
                },
            ]
        }

        client = httpx.Client(transport=httpx.MockTransport(sub_handler))
        yt = YouTubeScanner(client=client, ydl_factory=lambda: _FakeYDL(ydl_payload))
        docs, errors = yt.search_and_fetch("attention", max_results=2)

        self.assertEqual(errors, [])
        self.assertEqual(len(docs), 2)
        self.assertTrue(docs[0].metadata["has_transcript"])
        self.assertIn("Transformers use self-attention", docs[0].content)
        self.assertFalse(docs[1].metadata["has_transcript"])
        self.assertIn("QLoRA memory savings", docs[1].content)

    def test_web_scanner_robots_ddg_and_cleaning(self) -> None:
        ddg_html = """
        <html><body>
          <a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fallowed.example.org%2Farticle">Allowed</a>
          <a class="result__a" href="https://blocked.example.org/private">Blocked</a>
          <a class="result__a" href="https://forbidden.example.org/paywall">Forbidden</a>
        </body></html>
        """
        urls = parse_duckduckgo_results(ddg_html, max_results=5)
        self.assertEqual(
            urls,
            [
                "https://allowed.example.org/article",
                "https://blocked.example.org/private",
                "https://forbidden.example.org/paywall",
            ],
        )

        article_html = """
        <html>
          <head><title>Open Models Guide</title><script>var x=1;</script></head>
          <body>
            <nav>Home | About | Login</nav>
            <article>
              <h1>Open Weight Models</h1>
              <p>Open-weight language models allow developers to inspect, quantize, and fine-tune models locally on consumer GPUs or CPUs without external lock-in.</p>
            </article>
            <footer>Copyright 2026</footer>
          </body>
        </html>
        """
        title, text = extract_clean_text(article_html)
        self.assertEqual(title, "Open Models Guide")
        self.assertIn("quantize, and fine-tune", text)
        self.assertNotIn("Login", text)
        self.assertNotIn("var x=1", text)

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "duckduckgo.com/html/" in url:
                return httpx.Response(200, text=ddg_html, headers={"content-type": "text/html"})
            if url == "https://allowed.example.org/robots.txt":
                return httpx.Response(200, text="User-agent: *\nAllow: /\n")
            if url == "https://allowed.example.org/article":
                return httpx.Response(200, text=article_html, headers={"content-type": "text/html"})
            if url == "https://blocked.example.org/robots.txt":
                return httpx.Response(200, text="User-agent: *\nDisallow: /private\n")
            if url == "https://forbidden.example.org/robots.txt":
                return httpx.Response(404)
            if url == "https://forbidden.example.org/paywall":
                return httpx.Response(403, text="Forbidden")
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        web = WebScanner(client=client, delay_seconds=0.0, respect_robots=True)
        docs, errors = web.search_and_fetch("open models", max_results=3)

        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].url, "https://allowed.example.org/article")
        reasons = [e.reason for e in errors]
        self.assertTrue(any("robots.txt" in r for r in reasons))
        self.assertTrue(any("403" in r for r in reasons))

    def test_coordinator_dedupes_and_isolates_failures(self) -> None:
        def wiki_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=request)

        def web_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/robots.txt"):
                return httpx.Response(404)
            return httpx.Response(
                200,
                text="<html><head><title>Doc</title></head><body><article>"
                + "Grounded retrieval and local inference work reliably together. " * 4
                + "</article></body></html>",
                headers={"content-type": "text/html"},
            )

        wiki = WikipediaScanner(client=httpx.Client(transport=httpx.MockTransport(wiki_handler)))
        yt = YouTubeScanner(
            client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404))),
            ydl_factory=lambda: _FakeYDL({"entries": []}),
        )
        web = WebScanner(client=httpx.Client(transport=httpx.MockTransport(web_handler)), delay_seconds=0.0)
        coord = InternetScanner(wikipedia=wiki, youtube=yt, web=web)

        docs, errs = coord.scan(
            query="grounded ai",
            sources=("wikipedia", "youtube"),
            extra_urls=["https://example.org/page", "https://example.org/page/"],
        )
        self.assertEqual(len(docs), 1)
        self.assertEqual(len(errs), 1)
        self.assertEqual(errs[0].source, "wikipedia")


if __name__ == "__main__":
    unittest.main()
