from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .config import (
    ROUTING_PRESETS,
    Settings,
    get_active_targets,
    get_available_models,
    load_settings,
    resolve_routing_mode,
)
from .embedder import load_embedder
from .inference import CentroidInferenceRouter, CostNormMode, RouteDecision
from .llm_client import (
    ProviderDispatchError,
    complete_with_fallback,
    open_stream_with_fallback,
)
from .model_health_store import PostgresModelHealthStore

logger = logging.getLogger("centroid_router.api")
DEFAULT_FRONTEND_DIST_DIR = Path(__file__).resolve().parent / "frontend" / "dist"


def _mount_frontend_ui(app: FastAPI, dist_dir: Path | None = None) -> None:
    """Serves the compiled frontend SPA from frontend/dist when present."""
    target_dir = (dist_dir or DEFAULT_FRONTEND_DIST_DIR).resolve()
    index_file = target_dir / "index.html"
    if not index_file.is_file():
        return

    assets_dir = target_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    api_paths = {getattr(route, "path", "").lstrip("/") for route in app.routes}
    api_paths.discard("")

    @app.get("/", include_in_schema=False)
    async def serve_frontend_root() -> FileResponse:
        return FileResponse(index_file)

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_frontend_spa(full_path: str) -> FileResponse:
        if full_path in api_paths:
            raise HTTPException(status_code=405, detail="Method Not Allowed")
        if (
            full_path == "v1"
            or full_path.startswith("v1/")
            or full_path == "api"
            or full_path.startswith("api/")
        ):
            raise HTTPException(status_code=404, detail="Not Found")

        candidate = (target_dir / full_path).resolve()
        if full_path and candidate.is_relative_to(target_dir) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(index_file)


@dataclass
class RuntimeState:
    settings: Settings
    router: CentroidInferenceRouter
    embedder: Any
    active_models: list[str]
    inactive_models: list[str]
    model_health_store: PostgresModelHealthStore


class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    lam: float | None = Field(default=None, ge=0.0)
    cost_norm: CostNormMode | None = None
    only_available: bool = False


class ChatMessageInput(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: str | list[dict[str, Any]]


class ChatCompletionsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "auto"
    messages: list[ChatMessageInput] = Field(..., min_length=1)
    lam: float | None = Field(default=None, ge=0.0)
    cost_norm: CostNormMode | None = None
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = Field(default=None, gt=0)


def extract_routing_prompt(messages: list[ChatMessageInput]) -> str:
    """Extracts text from the latest user message (single-turn query for CentroidRouter)."""
    for msg in reversed(messages):
        if msg.role != "user":
            continue
        if isinstance(msg.content, str):
            text = msg.content.strip()
        else:
            parts = [
                str(part.get("text", "")).strip()
                for part in msg.content
                if isinstance(part, dict) and part.get("type") in (None, "text", "input_text")
            ]
            text = " ".join(p for p in parts if p).strip()
        if text:
            return text
    raise HTTPException(status_code=400, detail="Request must contain a non-empty user message.")


def _serialize_decision(
    decision: RouteDecision,
    state: RuntimeState,
    health_statuses: dict[str, str],
) -> dict[str, Any]:
    active_set = set(state.active_models)
    ranked_payload = []
    available_winner: str | None = None
    for cand in decision.ranked_candidates:
        entry = state.settings.registry.get(cand.model)
        providers = [t.provider for t in get_active_targets(entry)] if entry else []
        is_avail = cand.model in active_set
        if is_avail and available_winner is None:
            available_winner = cand.model
        ranked_payload.append(
            {
                "model": cand.model,
                "net_score": round(cand.net_score, 6),
                "avg_acc": round(cand.avg_acc, 6),
                "avg_cost_usd": round(cand.avg_cost, 6),
                "available": is_avail,
                "health_status": health_statuses.get(cand.model, "unavailable"),
                "providers": providers,
            }
        )
    return {
        "selected_model": decision.selected_model,
        "selected_available_model": available_winner,
        "cluster_id": decision.cluster_id,
        "cluster_similarity": round(decision.cluster_similarity, 6),
        "lam": decision.lam,
        "cost_norm": decision.cost_norm,
        "embed_ms": round(decision.embed_ms, 3),
        "route_ms": round(decision.route_ms, 3),
        "ranked_candidates": ranked_payload,
    }


def _build_gateway_meta(
    mode_label: str,
    requested_model: str,
    selected_model: str,
    provider: str,
    provider_model: str,
    fallback_used: bool,
    attempts: list[dict[str, str]],
    total_ms: float,
    decision: RouteDecision | None,
    response_cost_usd: float | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "decision": "PINNED_MODEL" if mode_label == "pinned" else "ROUTED_CENTROID",
        "mode": mode_label,
        "requested_model": requested_model,
        "selected_model": selected_model,
        "provider": provider,
        "provider_model": provider_model,
        "fallback_used": fallback_used,
        "attempts": attempts,
        "total_latency_ms": round(total_ms, 2),
    }
    if decision is not None:
        matched = next(
            (c for c in decision.ranked_candidates if c.model == selected_model),
            None,
        )
        meta.update(
            {
                "router_type": "centroid",
                "cluster_id": decision.cluster_id,
                "cluster_similarity": round(decision.cluster_similarity, 6),
                "lam": decision.lam,
                "cost_norm": decision.cost_norm,
                "embed_ms": round(decision.embed_ms, 3),
                "route_ms": round(decision.route_ms, 3),
                "expected_cluster_acc": round(matched.avg_acc, 4) if matched else None,
                "expected_cluster_cost_usd": round(matched.avg_cost, 6) if matched else None,
            }
        )
    if response_cost_usd is not None:
        meta["actual_cost_usd"] = round(response_cost_usd, 6)
    return meta


def _build_response_headers(
    selected_model: str,
    provider_model: str,
    lam: float,
    fallback_used: bool,
    decision: RouteDecision | None,
) -> dict[str, str]:
    headers = {
        "X-Centroid-Model": selected_model,
        "X-Centroid-Provider-Model": provider_model,
        "X-Centroid-Lambda": str(lam),
        "X-Centroid-Fallback": str(fallback_used).lower(),
    }
    if decision is not None:
        headers.update(
            {
                "X-Centroid-Cluster": str(decision.cluster_id),
                "X-Centroid-Similarity": f"{decision.cluster_similarity:.4f}",
                "X-Centroid-Route-Ms": f"{decision.embed_ms + decision.route_ms:.2f}",
            }
        )
    return headers


def _extract_chunk_fields(chunk: Any) -> tuple[str | None, str | None, dict[str, int] | None]:
    choices = getattr(chunk, "choices", None)
    if choices is None and isinstance(chunk, dict):
        choices = chunk.get("choices")

    delta_text: str | None = None
    finish_reason: str | None = None
    if choices:
        c0 = choices[0]
        delta = getattr(c0, "delta", None) if not isinstance(c0, dict) else c0.get("delta")
        if delta is not None:
            delta_text = (
                getattr(delta, "content", None)
                if not isinstance(delta, dict)
                else delta.get("content")
            )
        finish_reason = (
            getattr(c0, "finish_reason", None)
            if not isinstance(c0, dict)
            else c0.get("finish_reason")
        )

    usage_obj = getattr(chunk, "usage", None) if not isinstance(chunk, dict) else chunk.get("usage")
    usage_dict: dict[str, int] | None = None
    if usage_obj is not None:
        p = int(
            (getattr(usage_obj, "prompt_tokens", 0) if not isinstance(usage_obj, dict) else usage_obj.get("prompt_tokens", 0))
            or 0
        )
        c = int(
            (getattr(usage_obj, "completion_tokens", 0) if not isinstance(usage_obj, dict) else usage_obj.get("completion_tokens", 0))
            or 0
        )
        t = int(
            (getattr(usage_obj, "total_tokens", p + c) if not isinstance(usage_obj, dict) else usage_obj.get("total_tokens", p + c))
            or (p + c)
        )
        usage_dict = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}

    return delta_text, finish_reason, usage_dict


def _make_sse_chunk(
    completion_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
    gateway_meta: dict[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = usage
    if gateway_meta is not None:
        payload["gateway_meta"] = gateway_meta
    return f"data: {json.dumps(payload)}\n\n"


def create_app(
    settings: Settings | None = None,
    router: CentroidInferenceRouter | None = None,
    embedder: Any = None,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    """Builds the FastAPI application (supports injected components for testing)."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        cfg = settings or load_settings()
        loaded_router = router or CentroidInferenceRouter.load(cfg.artifact_path)
        embed_name = cfg.embed_model or loaded_router.embed_model
        loaded_embedder = embedder or await run_in_threadpool(load_embedder, embed_name)
        if embedder is None:
            await run_in_threadpool(
                loaded_embedder.encode,
                "warmup",
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        active, inactive = get_available_models(loaded_router.models, cfg.registry)
        application.state.runtime = RuntimeState(
            settings=cfg,
            router=loaded_router,
            embedder=loaded_embedder,
            active_models=active,
            inactive_models=inactive,
            model_health_store=PostgresModelHealthStore(),
        )
        logger.info(
            "Loaded artifact %s (%d centroids, %d active / %d inactive models)",
            cfg.artifact_path,
            loaded_router.num_centroids,
            len(active),
            len(inactive),
        )
        if not active:
            logger.warning(
                "No LLM provider API keys found in environment. /route works in dry-run mode; "
                "/v1/chat/completions requires at least one key in .env."
            )
        yield

    app = FastAPI(
        title="Centroid Router Gateway",
        version="0.0.2",
        description="Lightweight K-Means LLM routing gateway backed by Centroid Router.",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    cors_origins = list((settings or load_settings()).cors_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Centroid-Model",
            "X-Centroid-Provider-Model",
            "X-Centroid-Cluster",
            "X-Centroid-Similarity",
            "X-Centroid-Lambda",
            "X-Centroid-Route-Ms",
            "X-Centroid-Fallback",
        ],
    )

    def _state(req: Request) -> RuntimeState:
        return req.app.state.runtime

    @app.get("/health")
    @app.get("/api/health")
    async def health(req: Request) -> dict[str, Any]:
        st = _state(req)
        return {
            "status": "ok",
            "version": "0.0.2",
            "embed_model": st.settings.embed_model or st.router.embed_model,
            "num_centroids": st.router.num_centroids,
            "cost_norm": st.router.cost_norm,
            "default_lam": st.settings.default_lam,
            "pool": st.router.extra.get("pool", "unknown"),
            "active_models": st.active_models,
            "inactive_models": st.inactive_models,
        }

    @app.get("/models")
    @app.get("/v1/models")
    async def list_models(req: Request) -> dict[str, Any]:
        st = _state(req)
        health_statuses, health_updated_at = await run_in_threadpool(
            st.model_health_store.read_snapshot, st.router.models
        )
        preset_ids = ["auto", *ROUTING_PRESETS.keys()]
        data = [
            {
                "id": pid,
                "object": "model",
                "type": "router-preset",
                "lam": ROUTING_PRESETS.get(pid, st.settings.default_lam),
            }
            for pid in preset_ids
        ]
        for m in st.router.models:
            entry = st.settings.registry.get(m)
            providers = [t.provider for t in get_active_targets(entry)] if entry else []
            data.append(
                {
                    "id": m,
                    "object": "model",
                    "type": "candidate",
                    "available": m in st.active_models,
                    "health_status": health_statuses.get(m, "unavailable"),
                    "providers": providers,
                }
            )
        return {
            "object": "list",
            "data": data,
            "health_status_updated_at": health_updated_at,
        }

    @app.post("/route")
    async def route_only(body: RouteRequest, req: Request) -> dict[str, Any]:
        st = _state(req)
        lam = st.settings.default_lam if body.lam is None else body.lam
        cost_norm = st.settings.default_cost_norm if body.cost_norm is None else body.cost_norm

        allowed: list[str] | None = None
        if body.only_available:
            if not st.active_models:
                raise HTTPException(
                    status_code=503,
                    detail="No candidate models have active API keys configured in environment.",
                )
            allowed = st.active_models

        decision = await run_in_threadpool(
            st.router.encode_and_route,
            body.prompt,
            st.embedder,
            lam,
            cost_norm,
            allowed,
        )
        health_statuses = await run_in_threadpool(
            st.model_health_store.read_statuses, st.router.models
        )
        return _serialize_decision(decision, st, health_statuses)

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionsRequest, req: Request) -> Any:
        st = _state(req)
        t_start = time.perf_counter()
        prompt_text = extract_routing_prompt(body.messages)
        lam, pinned_model, mode_label = resolve_routing_mode(
            body.model, body.lam, st.settings.default_lam
        )
        cost_norm = st.settings.default_cost_norm if body.cost_norm is None else body.cost_norm

        decision: RouteDecision | None = None
        if pinned_model is not None:
            if pinned_model not in st.settings.registry:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown model '{pinned_model}'. Use /models to inspect available IDs.",
                )
            if pinned_model not in st.active_models:
                raise HTTPException(
                    status_code=503,
                    detail=f"Model '{pinned_model}' is disabled or missing an API key in .env.",
                )
            candidate_models = [pinned_model]
        else:
            if not st.active_models:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "No provider API keys configured (check .env for OPENAI_API_KEY, "
                        "GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY)."
                    ),
                )
            decision = await run_in_threadpool(
                st.router.encode_and_route,
                prompt_text,
                st.embedder,
                lam,
                cost_norm,
                st.active_models,
            )
            candidate_models = [c.model for c in decision.ranked_candidates]

        forward_messages = [msg.model_dump() for msg in body.messages]
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())

        if not body.stream:
            try:
                outcome = await complete_with_fallback(
                    candidate_models=candidate_models,
                    registry=st.settings.registry,
                    messages=forward_messages,
                    temperature=body.temperature,
                    max_tokens=body.max_tokens,
                    max_fallbacks=st.settings.max_fallbacks,
                    timeout_s=st.settings.request_timeout_s,
                )
            except ProviderDispatchError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc

            total_ms = (time.perf_counter() - t_start) * 1000.0
            gateway_meta = _build_gateway_meta(
                mode_label=mode_label,
                requested_model=body.model,
                selected_model=outcome.selected_model,
                provider=outcome.provider,
                provider_model=outcome.provider_model,
                fallback_used=outcome.fallback_used,
                attempts=outcome.attempts,
                total_ms=total_ms,
                decision=decision,
                response_cost_usd=outcome.response_cost_usd,
            )
            headers = _build_response_headers(
                selected_model=outcome.selected_model,
                provider_model=outcome.provider_model,
                lam=lam,
                fallback_used=outcome.fallback_used,
                decision=decision,
            )
            return JSONResponse(
                content={
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": outcome.selected_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": outcome.content},
                            "finish_reason": outcome.finish_reason,
                        }
                    ],
                    "usage": outcome.usage,
                    "gateway_meta": gateway_meta,
                },
                headers=headers,
            )

        try:
            session = await open_stream_with_fallback(
                candidate_models=candidate_models,
                registry=st.settings.registry,
                messages=forward_messages,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                max_fallbacks=st.settings.max_fallbacks,
                timeout_s=st.settings.request_timeout_s,
            )
        except ProviderDispatchError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        async def sse_generator() -> AsyncIterator[str]:
            yield _make_sse_chunk(
                completion_id,
                created_ts,
                session.selected_model,
                delta={"role": "assistant"},
            )
            last_finish = "stop"
            last_usage: dict[str, int] | None = None

            async def _all_chunks() -> AsyncIterator[Any]:
                yield session.first_chunk
                async for item in session.stream_iter:
                    yield item

            try:
                async for chunk in _all_chunks():
                    delta_text, finish_reason, usage_dict = _extract_chunk_fields(chunk)
                    if usage_dict is not None:
                        last_usage = usage_dict
                    if finish_reason:
                        last_finish = finish_reason
                    if delta_text:
                        yield _make_sse_chunk(
                            completion_id,
                            created_ts,
                            session.selected_model,
                            delta={"content": delta_text},
                        )
            except Exception as exc:
                logger.exception("Mid-stream failure from %s", session.provider_model)
                err_payload = {"error": {"message": f"{type(exc).__name__}: {exc}", "type": "upstream_stream_error"}}
                yield f"data: {json.dumps(err_payload)}\n\n"
                yield "data: [DONE]\n\n"
                return

            total_ms = (time.perf_counter() - t_start) * 1000.0
            meta = _build_gateway_meta(
                mode_label=mode_label,
                requested_model=body.model,
                selected_model=session.selected_model,
                provider=session.provider,
                provider_model=session.provider_model,
                fallback_used=session.fallback_used,
                attempts=session.attempts,
                total_ms=total_ms,
                decision=decision,
            )
            yield _make_sse_chunk(
                completion_id,
                created_ts,
                session.selected_model,
                delta={},
                finish_reason=last_finish,
                usage=last_usage,
                gateway_meta=meta,
            )
            yield "data: [DONE]\n\n"

        headers = _build_response_headers(
            selected_model=session.selected_model,
            provider_model=session.provider_model,
            lam=lam,
            fallback_used=session.fallback_used,
            decision=decision,
        )
        return StreamingResponse(sse_generator(), media_type="text/event-stream", headers=headers)

    _mount_frontend_ui(app, frontend_dist_dir)
    return app


app = create_app()
