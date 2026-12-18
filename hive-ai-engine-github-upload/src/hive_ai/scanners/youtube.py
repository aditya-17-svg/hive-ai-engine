"""YouTube scanner that searches videos and extracts clean transcripts via yt-dlp."""

from __future__ import annotations

import html
import json
import re
from typing import Any, Callable

import httpx

from hive_ai.config import AppConfig
from hive_ai.schemas import ScanError, ScannedDocument

_TIMESTAMP_RE = re.compile(
    r"^\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}.*$"
)
_TAG_RE = re.compile(r"<[^>]+>")


def parse_vtt_or_srt(raw: str) -> str:
    """Convert WEBVTT or SRT caption text into clean deduplicated prose."""
    lines: list[str] = []
    prev_line = ""
    skip_header_blocks = False

    for raw_line in raw.splitlines():
        line = html.unescape(_TAG_RE.sub("", raw_line)).strip()
        if not line:
            skip_header_blocks = False
            continue
        upper = line.upper()
        if upper.startswith("WEBVTT") or upper.startswith("KIND:") or upper.startswith("LANGUAGE:"):
            continue
        if upper.startswith("STYLE") or upper.startswith("NOTE"):
            skip_header_blocks = True
            continue
        if skip_header_blocks:
            continue
        if line.isdigit():
            continue
        if _TIMESTAMP_RE.match(line):
            continue
        if line == prev_line:
            continue
        lines.append(line)
        prev_line = line

    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def parse_json3_transcript(raw: str) -> str:
    """Parse YouTube json3 subtitle payload into clean plain text."""
    data = json.loads(raw)
    segments: list[str] = []
    for event in data.get("events", []):
        segs = event.get("segs") or []
        chunk = "".join(seg.get("utf8", "") for seg in segs)
        chunk = html.unescape(chunk).replace("\n", " ").strip()
        if chunk:
            segments.append(chunk)
    return re.sub(r"\s+", " ", " ".join(segments)).strip()


def _default_ydl_factory() -> Any:
    import yt_dlp  # type: ignore

    return yt_dlp.YoutubeDL(
        {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": False,
            "ignoreerrors": True,
        }
    )


def _select_caption_track(
    info: dict[str, Any], languages: tuple[str, ...]
) -> tuple[str, str, bool] | None:
    """Choose the best subtitle URL, preferring manual captions over auto captions."""
    preferred_exts = ("json3", "vtt", "srv1", "srt")
    for is_auto, field in ((False, "subtitles"), (True, "automatic_captions")):
        tracks_by_lang = info.get(field) or {}
        candidate_langs = list(languages) + [
            k for k in tracks_by_lang.keys() if k.startswith("en") and k not in languages
        ]
        if not candidate_langs and tracks_by_lang:
            candidate_langs = list(tracks_by_lang.keys())[:1]

        for lang in candidate_langs:
            formats = tracks_by_lang.get(lang) or []
            for ext in preferred_exts:
                for fmt in formats:
                    if fmt.get("ext") == ext and fmt.get("url"):
                        return fmt["url"], ext, is_auto
            for fmt in formats:
                if fmt.get("url"):
                    return fmt["url"], fmt.get("ext", "vtt"), is_auto
    return None


class YouTubeScanner:
    """Search YouTube and download transcripts (with description fallback)."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        ydl_factory: Callable[[], Any] | None = None,
        user_agent: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.user_agent = user_agent or AppConfig().user_agent
        self.ydl_factory = ydl_factory or _default_ydl_factory
        self._owns_client = client is None
        self.client = client or httpx.Client(
            timeout=timeout,
            headers={"User-Agent": self.user_agent},
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _entry_to_document(
        self,
        info: dict[str, Any],
        query: str,
        languages: tuple[str, ...],
    ) -> tuple[ScannedDocument | None, ScanError | None]:
        video_url = info.get("webpage_url") or info.get("url") or ""
        title = info.get("title") or "Untitled YouTube Video"
        uploader = info.get("uploader") or info.get("channel") or ""
        description = (info.get("description") or "").strip()
        duration = info.get("duration")
        upload_date = str(info.get("upload_date") or "")

        transcript_text = ""
        has_transcript = False
        is_auto_caption = False

        track = _select_caption_track(info, languages)
        if track is not None:
            sub_url, ext, is_auto_caption = track
            try:
                resp = self.client.get(
                    sub_url, headers={"User-Agent": self.user_agent}
                )
                resp.raise_for_status()
                if ext == "json3":
                    transcript_text = parse_json3_transcript(resp.text)
                else:
                    transcript_text = parse_vtt_or_srt(resp.text)
                has_transcript = bool(transcript_text)
            except Exception:
                has_transcript = False

        parts: list[str] = [f"Video Title: {title}"]
        if uploader:
            parts.append(f"Channel: {uploader}")
        if transcript_text:
            parts.append(f"Transcript:\n{transcript_text}")
        elif description:
            parts.append(f"Video Description:\n{description}")
        else:
            return None, ScanError(
                source="youtube",
                target=video_url or title,
                reason="No transcript or description available.",
            )

        content = "\n\n".join(parts)
        return (
            ScannedDocument(
                url=video_url,
                title=title,
                source="youtube",
                content=content,
                query=query,
                published_at=upload_date,
                metadata={
                    "uploader": uploader,
                    "duration": duration,
                    "has_transcript": has_transcript,
                    "auto_caption": is_auto_caption,
                },
            ),
            None,
        )

    def search_and_fetch(
        self,
        query: str,
        max_results: int = 3,
        languages: tuple[str, ...] = ("en", "en-US"),
    ) -> tuple[list[ScannedDocument], list[ScanError]]:
        """Search YouTube for `query` and extract transcripts/descriptions."""
        docs: list[ScannedDocument] = []
        errors: list[ScanError] = []

        try:
            ydl = self.ydl_factory()
            result = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)
        except Exception as exc:
            errors.append(ScanError(source="youtube", target=query, reason=str(exc)))
            return docs, errors

        entries = (result or {}).get("entries") or []
        for entry in entries:
            if not entry:
                continue
            doc, err = self._entry_to_document(entry, query=query, languages=languages)
            if doc is not None:
                docs.append(doc)
            if err is not None:
                errors.append(err)

        return docs, errors

    def fetch_url(
        self,
        url: str,
        query: str = "",
        languages: tuple[str, ...] = ("en", "en-US"),
    ) -> tuple[ScannedDocument | None, ScanError | None]:
        """Extract transcript or description from a direct YouTube video URL."""
        try:
            ydl = self.ydl_factory()
            info = ydl.extract_info(url, download=False)
        except Exception as exc:
            return None, ScanError(source="youtube", target=url, reason=str(exc))

        if not info:
            return None, ScanError(
                source="youtube", target=url, reason="yt-dlp returned empty metadata."
            )
        return self._entry_to_document(info, query=query or url, languages=languages)
