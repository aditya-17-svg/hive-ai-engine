"""LLM inference backends across Ollama, OpenAI-compatible servers, HuggingFace, and offline fallback."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

import httpx

from hive_ai.config import AppConfig
from hive_ai.models.registry import ModelSpec, TierSpec

_WORD_RE = re.compile(r"[a-zA-Z0-9]{2,}")


class BaseLLMBackend(ABC):
    """Abstract text-generation backend for grounded answering."""

    name: str

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 700,
        temperature: float = 0.2,
    ) -> str:
        """Generate a response given system and user prompts."""


class OllamaBackend(BaseLLMBackend):
    """Calls a local Ollama server via /api/chat."""

    def __init__(
        self,
        model_tag: str,
        base_url: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model_tag = model_tag
        self.base_url = (base_url or AppConfig().ollama_base_url).rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model_tag}"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 700,
        temperature: float = 0.2,
    ) -> str:
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model_tag,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"].strip()


class OpenAICompatibleBackend(BaseLLMBackend):
    """Calls any OpenAI-compatible /v1/chat/completions endpoint (LM Studio, vLLM, etc.)."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str = "local",
        timeout: float = 120.0,
    ) -> None:
        self.model_name = model_name
        self.base_url = (base_url or AppConfig().openai_base_url).rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.name = f"openai:{model_name}"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 700,
        temperature: float = 0.2,
    ) -> str:
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model_name,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


class HuggingFaceLocalBackend(BaseLLMBackend):
    """Runs HuggingFace Transformers models locally, with optional fine-tuned LoRA adapter."""

    def __init__(
        self,
        hf_repo: str,
        tier: TierSpec,
        adapter_path: str | None = None,
    ) -> None:
        self.hf_repo = hf_repo
        self.tier = tier
        self.adapter_path = adapter_path
        self.name = f"hf:{hf_repo}" + (f"+lora" if adapter_path else "")
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFace local inference requires `torch` and `transformers`. "
                "Install them with `pip install -r requirements-train.txt` or use `--backend ollama`."
            ) from exc

        kwargs: dict = {"device_map": "auto" if torch.cuda.is_available() else None}
        if self.tier.training.load_in_4bit and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig  # type: ignore

                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            except Exception:
                pass
        elif torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16 if self.tier.training.bf16 else torch.float16

        self._tokenizer = AutoTokenizer.from_pretrained(self.hf_repo)
        base_model = AutoModelForCausalLM.from_pretrained(self.hf_repo, **kwargs)

        if self.adapter_path:
            try:
                from peft import PeftModel  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "Loading a LoRA adapter requires `peft`. Run `pip install peft`."
                ) from exc
            base_model = PeftModel.from_pretrained(base_model, self.adapter_path)

        self._model = base_model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 700,
        temperature: float = 0.2,
    ) -> str:
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt_text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"

        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        outputs = self._model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
        )
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = outputs[0][prompt_len:]
        return self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


class ExtractiveFallbackBackend(BaseLLMBackend):
    """Zero-dependency extractive synthesizer used when no local LLM server is running."""

    def __init__(self, target_model_tag: str = "") -> None:
        self.target_model_tag = target_model_tag
        self.name = "extractive-fallback"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 700,
        temperature: float = 0.2,
    ) -> str:
        del system_prompt, max_tokens, temperature
        q_match = re.search(r"Question:\s*(.+)", user_prompt)
        question = q_match.group(1).strip() if q_match else user_prompt
        q_terms = set(_WORD_RE.findall(question.lower()))

        # Parse context blocks formatted as `[1] Title (source) — url\n<text>`
        block_pattern = re.compile(
            r"\[(\d+)\]\s+([^\n]+)\n(.*?)(?=\n\[\d+\]\s+|\nQuestion:|\Z)",
            re.DOTALL,
        )
        ranked_points: list[tuple[int, str, str]] = []
        for match in block_pattern.finditer(user_prompt):
            idx = match.group(1)
            body = match.group(3).strip()
            sentences = re.split(r"(?<=[.!?])\s+|\n+", body)
            for sent in sentences:
                clean = sent.strip()
                if len(clean) < 30:
                    continue
                s_terms = set(_WORD_RE.findall(clean.lower()))
                overlap = len(q_terms & s_terms)
                ranked_points.append((overlap, idx, clean))

        if not ranked_points:
            return (
                "No relevant passages were found in the Knowledge Base yet. "
                "Run `hive-ai scan \"<topic>\"` first to gather Wikipedia, YouTube, and web sources."
            )

        ranked_points.sort(key=lambda item: item[0], reverse=True)
        chosen: list[str] = []
        seen: set[str] = set()
        for _, idx, sent in ranked_points:
            if sent in seen:
                continue
            seen.add(sent)
            chosen.append(f"- {sent} [{idx}]")
            if len(chosen) >= 5:
                break

        note = (
            f"\n\n_(Extractive synthesis mode — start Ollama and run "
            f"`ollama pull {self.target_model_tag}` for full generative answers.)_"
            if self.target_model_tag
            else ""
        )
        return "Key findings from scanned sources:\n\n" + "\n".join(chosen) + note


def _ollama_has_model(base_url: str, ollama_tag: str) -> bool:
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=0.8)
        if resp.status_code != 200:
            return False
        models = resp.json().get("models", [])
        names = {m.get("name", "") for m in models}
        base_tag = ollama_tag.split(":")[0]
        return ollama_tag in names or any(n.startswith(base_tag) for n in names)
    except Exception:
        return False


def create_llm_backend(
    backend: str,
    model: ModelSpec,
    tier: TierSpec,
    adapter_path: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[BaseLLMBackend, str]:
    """Instantiate the requested LLM backend or auto-select the best available option."""
    if backend == "extractive":
        return ExtractiveFallbackBackend(target_model_tag=model.ollama_tag), "extractive"

    if backend == "ollama":
        return (
            OllamaBackend(model_tag=model.ollama_tag, base_url=base_url),
            "ollama",
        )

    if backend == "openai":
        return (
            OpenAICompatibleBackend(
                model_name=model.ollama_tag,
                base_url=base_url,
                api_key=api_key or "local",
            ),
            "openai",
        )

    if backend == "hf":
        return (
            HuggingFaceLocalBackend(
                hf_repo=model.hf_repo,
                tier=tier,
                adapter_path=adapter_path,
            ),
            "hf",
        )

    if backend == "auto":
        if adapter_path:
            return (
                HuggingFaceLocalBackend(
                    hf_repo=model.hf_repo,
                    tier=tier,
                    adapter_path=adapter_path,
                ),
                "hf",
            )
        ollama_url = base_url or AppConfig().ollama_base_url
        if _ollama_has_model(ollama_url, model.ollama_tag):
            return OllamaBackend(model_tag=model.ollama_tag, base_url=ollama_url), "ollama"
        return ExtractiveFallbackBackend(target_model_tag=model.ollama_tag), "extractive"

    raise ValueError(
        f"Unknown backend '{backend}'. Choose from: auto, ollama, openai, hf, extractive."
    )
