from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, AsyncIterator, Sequence

import litellm

from .config import ModelEntry, ModelTarget, get_active_targets

litellm.drop_params = True


class ProviderDispatchError(RuntimeError):
    """Raised when every configured candidate target fails during dispatch."""

    def __init__(self, attempts: list[dict[str, str]]) -> None:
        self.attempts = attempts
        summary = "; ".join(
            f"{a['model']} ({a['litellm_model']}): {a['error']}" for a in attempts
        )
        super().__init__(f"All candidate LLM calls failed: {summary}")


@dataclass(frozen=True)
class CompletionOutcome:
    """Result of a non-streaming LLM completion with fallback metadata."""

    selected_model: str
    provider: str
    provider_model: str
    fallback_used: bool
    attempts: list[dict[str, str]]
    content: str
    finish_reason: str
    usage: dict[str, int]
    response_cost_usd: float | None


@dataclass
class StreamSession:
    """Opened upstream stream with its first chunk pre-validated before HTTP commit."""

    selected_model: str
    provider: str
    provider_model: str
    fallback_used: bool
    attempts: list[dict[str, str]]
    first_chunk: Any
    stream_iter: AsyncIterator[Any]


def _collect_dispatch_plan(
    candidate_models: Sequence[str],
    registry: dict[str, ModelEntry],
    max_fallbacks: int,
) -> list[tuple[str, ModelTarget]]:
    plan: list[tuple[str, ModelTarget]] = []
    tried_models = 0
    for model_name in candidate_models:
        entry = registry.get(model_name)
        if entry is None:
            continue
        targets = get_active_targets(entry)
        if not targets:
            continue
        for target in targets:
            plan.append((model_name, target))
        tried_models += 1
        if tried_models >= max_fallbacks:
            break
    return plan


def _build_kwargs(
    target: ModelTarget,
    messages: list[dict[str, Any]],
    temperature: float | None,
    max_tokens: int | None,
    timeout_s: float,
    stream: bool,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": target.litellm_model,
        "messages": messages,
        "api_key": os.getenv(target.env_key),
        "timeout": timeout_s,
        "stream": stream,
    }
    if target.api_base:
        kwargs["api_base"] = target.api_base
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if stream:
        kwargs["stream_options"] = {"include_usage": True}
    return kwargs


async def probe_model_target(target: ModelTarget, timeout_s: float = 15.0) -> bool:
    """Makes a minimal non-streaming inference request against one provider target."""
    kwargs = _build_kwargs(
        target,
        messages=[{"role": "user", "content": "."}],
        temperature=None,
        max_tokens=1,
        timeout_s=timeout_s,
        stream=False,
    )
    response = await litellm.acompletion(**kwargs)
    choices = getattr(response, "choices", None)
    if not choices or getattr(choices[0], "message", None) is None:
        raise RuntimeError("Provider returned no completion choice")
    return True


def _extract_usage(response: Any) -> dict[str, int]:
    usage_obj = getattr(response, "usage", None)
    if usage_obj is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt_t = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    comp_t = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    total_t = int(getattr(usage_obj, "total_tokens", prompt_t + comp_t) or (prompt_t + comp_t))
    return {"prompt_tokens": prompt_t, "completion_tokens": comp_t, "total_tokens": total_t}


def _extract_response_cost(response: Any) -> float | None:
    hidden = getattr(response, "_hidden_params", None)
    if isinstance(hidden, dict) and hidden.get("response_cost") is not None:
        try:
            return float(hidden["response_cost"])
        except (TypeError, ValueError):
            return None
    return None


async def complete_with_fallback(
    candidate_models: Sequence[str],
    registry: dict[str, ModelEntry],
    messages: list[dict[str, Any]],
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_fallbacks: int = 3,
    timeout_s: float = 120.0,
) -> CompletionOutcome:
    """Executes a non-streaming completion across ranked candidates with failover."""
    plan = _collect_dispatch_plan(candidate_models, registry, max_fallbacks=max_fallbacks)
    if not plan:
        raise ProviderDispatchError(
            [{"model": m, "litellm_model": "none", "error": "No configured API key"} for m in candidate_models]
        )

    attempts: list[dict[str, str]] = []
    primary_model = plan[0][0]
    for model_name, target in plan:
        try:
            kwargs = _build_kwargs(
                target, messages, temperature=temperature, max_tokens=max_tokens, timeout_s=timeout_s, stream=False
            )
            resp = await litellm.acompletion(**kwargs)
            choice = resp.choices[0]
            content = getattr(choice.message, "content", None) or ""
            finish_reason = getattr(choice, "finish_reason", None) or "stop"
            attempts.append(
                {
                    "model": model_name,
                    "provider": target.provider,
                    "litellm_model": target.litellm_model,
                    "status": "ok",
                }
            )
            return CompletionOutcome(
                selected_model=model_name,
                provider=target.provider,
                provider_model=target.litellm_model,
                fallback_used=(model_name != primary_model or len(attempts) > 1),
                attempts=attempts,
                content=content,
                finish_reason=finish_reason,
                usage=_extract_usage(resp),
                response_cost_usd=_extract_response_cost(resp),
            )
        except Exception as exc:
            attempts.append(
                {
                    "model": model_name,
                    "provider": target.provider,
                    "litellm_model": target.litellm_model,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    raise ProviderDispatchError(attempts)


async def open_stream_with_fallback(
    candidate_models: Sequence[str],
    registry: dict[str, ModelEntry],
    messages: list[dict[str, Any]],
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_fallbacks: int = 3,
    timeout_s: float = 120.0,
) -> StreamSession:
    """Opens a streaming completion and reads the first chunk before returning HTTP 200."""
    plan = _collect_dispatch_plan(candidate_models, registry, max_fallbacks=max_fallbacks)
    if not plan:
        raise ProviderDispatchError(
            [{"model": m, "litellm_model": "none", "error": "No configured API key"} for m in candidate_models]
        )

    attempts: list[dict[str, str]] = []
    primary_model = plan[0][0]
    for model_name, target in plan:
        try:
            kwargs = _build_kwargs(
                target, messages, temperature=temperature, max_tokens=max_tokens, timeout_s=timeout_s, stream=True
            )
            stream_resp = await litellm.acompletion(**kwargs)
            stream_iter = stream_resp.__aiter__()
            first_chunk = await stream_iter.__anext__()
            attempts.append(
                {
                    "model": model_name,
                    "provider": target.provider,
                    "litellm_model": target.litellm_model,
                    "status": "ok",
                }
            )
            return StreamSession(
                selected_model=model_name,
                provider=target.provider,
                provider_model=target.litellm_model,
                fallback_used=(model_name != primary_model or len(attempts) > 1),
                attempts=attempts,
                first_chunk=first_chunk,
                stream_iter=stream_iter,
            )
        except Exception as exc:
            attempts.append(
                {
                    "model": model_name,
                    "provider": target.provider,
                    "litellm_model": target.litellm_model,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    raise ProviderDispatchError(attempts)
