from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from anthropic import Anthropic

DEFAULT_HAIKU_MODEL = "claude-haiku-4-5"
DEFAULT_OPUS_MODEL = "claude-opus-4-8"


class LLMError(RuntimeError):
    pass


def _omit_sampling_params_for_model(model: str) -> bool:
    """
    Omit temperature/top_p/top_k for Opus models.
    """
    normalized = model.lower()
    return (
        "claude-opus-4-8" in normalized
        or "claude-opus-4-7" in normalized
    )


@dataclass
class ClaudeLLM:
    """
    Minimal Anthropic Messages API client.

    Required environment variable:
      - ANTHROPIC_API_KEY

    Optional model environment variables:
      - CLAUDE_MODEL: generic fallback model
      - CLAUDE_HAIKU_MODEL: writer/optimizer model, default claude-haiku-4-5
      - CLAUDE_OPUS_MODEL: evaluator model, default claude-opus-4-8

    This wrapper accepts OpenAI-style chat messages so the rest of the agent loop
    can stay mostly provider-agnostic. Anthropic uses a top-level `system`
    parameter, so system messages are extracted and concatenated before the API call.

    It also supports Anthropic server tools via `tools=` and low-level request
    overrides via `extra_create_kwargs=`.
    """

    model: str | None = None
    api_key: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3

    def __post_init__(self) -> None:
        self.model = self.model or os.environ.get("CLAUDE_MODEL") or DEFAULT_HAIKU_MODEL
        self.api_key = self.api_key or os.environ.get("ANTHROPIC_API_KEY")

        if not self.api_key:
            raise ValueError("Missing API key. Set ANTHROPIC_API_KEY or pass api_key=...")

        self.client = Anthropic(
            api_key=self.api_key,
            timeout=self.timeout_seconds,
            max_retries=self.max_retries,
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = 0.0,
        max_tokens: int = 512,
        tools: list[dict[str, Any]] | None = None,
        extra_create_kwargs: dict[str, Any] | None = None,
    ) -> str:
        system_parts: list[str] = []
        anthropic_messages: list[dict[str, str]] = []

        for message in messages:
            role = message.get("role")
            content = message.get("content", "")

            if role == "system":
                system_parts.append(content)
            elif role in {"user", "assistant"}:
                anthropic_messages.append({"role": role, "content": content})
            else:
                raise ValueError(f"Unsupported message role for Claude Messages API: {role!r}")

        if not anthropic_messages:
            raise ValueError("At least one user or assistant message is required.")

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
        }

        # Important: Claude Opus 4.7+ / 4.8 can reject temperature even when callers
        # pass 0.0. Omit it entirely for those models.
        if temperature is not None and not _omit_sampling_params_for_model(self.model):
            kwargs["temperature"] = temperature

        if tools:
            kwargs["tools"] = tools

        if extra_create_kwargs:
            kwargs.update(extra_create_kwargs)

        system_prompt = "\n\n".join(part for part in system_parts if part.strip())
        if system_prompt:
            kwargs["system"] = system_prompt

        try:
            response = self.client.messages.create(**kwargs)
        except Exception as exc:
            raise LLMError(f"Claude request failed for model {self.model!r}: {exc}") from exc

        text_parts: list[str] = []
        for block in response.content:
            if getattr(block, "type", None) == "text":
                text_parts.append(block.text)

        if not text_parts:
            raise LLMError(f"Claude response contained no text blocks. stop_reason={response.stop_reason!r}")

        return "".join(text_parts)


class ClaudeHaikuLLM(ClaudeLLM):
    """Backward-compatible default writer/optimizer client used by run_trec.py."""

    def __post_init__(self) -> None:
        self.model = self.model or os.environ.get("CLAUDE_HAIKU_MODEL") or os.environ.get("CLAUDE_MODEL") or DEFAULT_HAIKU_MODEL
        super().__post_init__()


class ClaudeOpusLLM(ClaudeLLM):
    """Default evaluator/client for judge-style and research tasks."""

    def __post_init__(self) -> None:
        self.model = self.model or os.environ.get("CLAUDE_OPUS_MODEL") or DEFAULT_OPUS_MODEL
        super().__post_init__()
