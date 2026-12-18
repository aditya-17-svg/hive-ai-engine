"""Local and zero-dependency embedding backends."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import httpx
import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]{2,}")


class BaseEmbedder(ABC):
    """Abstract dense embedder returning L2-normalized float32 embeddings."""

    name: str
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into shape (len(texts), dim) float32 array."""


class HashingTfidfEmbedder(BaseEmbedder):
    """Zero-dependency pure-NumPy feature-hashing embedder (words + bigrams + char n-grams)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little", signed=False)
        idx = val % self.dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        return idx, sign

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        lowered = text.lower()
        words = _WORD_RE.findall(lowered)
        if not words:
            return vec

        counts: dict[str, float] = {}
        for w in words:
            counts[f"w:{w}"] = counts.get(f"w:{w}", 0.0) + 1.5
            if len(w) >= 4:
                for i in range(len(w) - 2):
                    tri = w[i : i + 3]
                    counts[f"c:{tri}"] = counts.get(f"c:{tri}", 0.0) + 0.35

        for a, b in zip(words, words[1:]):
            bg = f"b:{a}_{b}"
            counts[bg] = counts.get(bg, 0.0) + 1.0

        for feat, raw_weight in counts.items():
            idx, sign = self._hash_feature(feat)
            vec[idx] += sign * (1.0 + math.log1p(raw_weight))

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)


class OllamaEmbedder(BaseEmbedder):
    """Embedder using a local Ollama server's /api/embed endpoint."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model}"
        self.dim = 768

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        resp = httpx.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        embeddings = resp.json()["embeddings"]
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] > 0:
            self.dim = int(arr.shape[1])
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
        return arr


class SentenceTransformerEmbedder(BaseEmbedder):
    """Optional HuggingFace SentenceTransformer embedder (lazy-loaded)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run `pip install sentence-transformers` "
                "or use the default `hashing` embedder."
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.name = f"st:{model_name}"
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        arr = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(arr, dtype=np.float32)


def create_embedder(
    kind: str = "auto", model_name: str | None = None
) -> BaseEmbedder:
    """Create the requested embedder with safe offline fallback to HashingTfidfEmbedder."""
    if kind == "hashing":
        return HashingTfidfEmbedder()
    if kind == "ollama":
        return OllamaEmbedder(model=model_name or "nomic-embed-text")
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name or "all-MiniLM-L6-v2")
    if kind == "auto":
        try:
            return SentenceTransformerEmbedder(model_name or "all-MiniLM-L6-v2")
        except Exception:
            return HashingTfidfEmbedder()
    raise ValueError(f"Unknown embedder kind: {kind}")
