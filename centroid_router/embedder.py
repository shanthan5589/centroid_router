from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
from tokenizers import Tokenizer

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
ONNX_WEIGHT_CANDIDATES = ("onnx/model.onnx", "model.onnx")
OPTIONAL_CONFIG_FILES = (
    "tokenizer_config.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
)
PoolingMode = Literal["cls", "mean", "max"]


def _read_json_if_exists(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _resolve_pooling_mode(pooling_cfg: dict[str, Any]) -> PoolingMode:
    if pooling_cfg.get("pooling_mode_mean_tokens"):
        return "mean"
    if pooling_cfg.get("pooling_mode_max_tokens"):
        return "max"
    if pooling_cfg.get("pooling_mode_cls_token", True):
        return "cls"
    raise ValueError(f"Unsupported SentenceTransformers pooling config: {pooling_cfg}")


def _resolve_local_dir(model_dir: Path) -> dict[str, Path]:
    onnx_path = next((model_dir / rel for rel in ONNX_WEIGHT_CANDIDATES if (model_dir / rel).is_file()), None)
    tok_path = model_dir / "tokenizer.json"
    if onnx_path is None or not tok_path.is_file():
        raise FileNotFoundError(
            f"Local ONNX embedder directory '{model_dir}' must contain model.onnx (or onnx/model.onnx) and tokenizer.json."
        )
    files: dict[str, Path] = {"onnx": onnx_path, "tokenizer.json": tok_path}
    for rel in OPTIONAL_CONFIG_FILES:
        candidate = model_dir / rel
        if candidate.is_file():
            files[rel] = candidate
    return files


def _download_hf_file(repo_id: str, filename: str, *, local_files_only: bool) -> Path:
    if local_files_only or os.getenv("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return Path(hf_hub_download(repo_id, filename, local_files_only=True))
    try:
        return Path(hf_hub_download(repo_id, filename, local_files_only=True))
    except LocalEntryNotFoundError:
        return Path(hf_hub_download(repo_id, filename, local_files_only=False))


def resolve_onnx_model_files(
    model_name_or_path: str = DEFAULT_EMBED_MODEL,
    *,
    local_files_only: bool = False,
) -> dict[str, Path]:
    """Resolves ONNX model weights, tokenizer, and metadata from local disk or HF cache."""
    local_dir = Path(model_name_or_path)
    if local_dir.is_dir():
        return _resolve_local_dir(local_dir)

    onnx_path: Path | None = None
    last_missing: Exception | None = None
    for rel in ONNX_WEIGHT_CANDIDATES:
        try:
            onnx_path = _download_hf_file(model_name_or_path, rel, local_files_only=local_files_only)
            break
        except (EntryNotFoundError, LocalEntryNotFoundError) as exc:
            last_missing = exc

    if onnx_path is None:
        raise FileNotFoundError(
            f"No ONNX weights found for '{model_name_or_path}' (tried {ONNX_WEIGHT_CANDIDATES})."
        ) from last_missing

    files: dict[str, Path] = {
        "onnx": onnx_path,
        "tokenizer.json": _download_hf_file(
            model_name_or_path, "tokenizer.json", local_files_only=local_files_only
        ),
    }
    for rel in OPTIONAL_CONFIG_FILES:
        try:
            files[rel] = _download_hf_file(
                model_name_or_path, rel, local_files_only=local_files_only
            )
        except (EntryNotFoundError, LocalEntryNotFoundError):
            continue
    return files


class OnnxEmbeddingModel:
    """Lightweight ONNX Runtime text embedder matching SentenceTransformer.encode()."""

    def __init__(
        self,
        onnx_path: str | Path,
        tokenizer_path: str | Path,
        *,
        max_seq_length: int = 512,
        pad_token: str = "[PAD]",
        pooling_mode: PoolingMode = "cls",
    ) -> None:
        opts = ort.SessionOptions()
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.pooling_mode: PoolingMode = pooling_mode

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        pad_id = tokenizer.token_to_id(pad_token)
        if pad_id is None:
            pad_id = 0
        tokenizer.enable_truncation(max_length=max_seq_length)
        tokenizer.enable_padding(pad_id=int(pad_id), pad_token=pad_token)
        self.tokenizer = tokenizer

        out_shape = self.session.get_outputs()[0].shape
        self.embedding_dim = int(out_shape[-1]) if out_shape and isinstance(out_shape[-1], int) else 384

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = DEFAULT_EMBED_MODEL,
        *,
        local_files_only: bool = False,
    ) -> OnnxEmbeddingModel:
        files = resolve_onnx_model_files(
            model_name_or_path, local_files_only=local_files_only
        )
        tok_cfg = _read_json_if_exists(files.get("tokenizer_config.json"))
        sb_cfg = _read_json_if_exists(files.get("sentence_bert_config.json"))
        pool_cfg = _read_json_if_exists(files.get("1_Pooling/config.json"))

        raw_max_len = int(sb_cfg.get("max_seq_length") or tok_cfg.get("model_max_length") or 512)
        max_seq_length = raw_max_len if 0 < raw_max_len <= 100_000 else 512
        pad_token = str(tok_cfg.get("pad_token") or "[PAD]")
        pooling_mode = _resolve_pooling_mode(pool_cfg)

        return cls(
            onnx_path=files["onnx"],
            tokenizer_path=files["tokenizer.json"],
            max_seq_length=max_seq_length,
            pad_token=pad_token,
            pooling_mode=pooling_mode,
        )

    def _pool(self, last_hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        if self.pooling_mode == "cls":
            return last_hidden[:, 0, :].astype(np.float32, copy=False)

        mask = attention_mask[:, :, None].astype(np.float32)
        if self.pooling_mode == "mean":
            summed = (last_hidden * mask).sum(axis=1)
            counts = np.clip(mask.sum(axis=1), 1e-9, None)
            return (summed / counts).astype(np.float32, copy=False)

        masked = np.where(mask > 0, last_hidden, -1e9)
        return masked.max(axis=1).astype(np.float32, copy=False)

    def _encode_batch(self, texts: list[str], normalize_embeddings: bool) -> np.ndarray:
        encodings = self.tokenizer.encode_batch(texts)
        input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)
        token_type_ids = np.asarray([e.type_ids for e in encodings], dtype=np.int64)

        feeds: dict[str, np.ndarray] = {}
        if "input_ids" in self.input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self.input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = token_type_ids

        outputs = self.session.run(None, feeds)
        embeddings = self._pool(outputs[0], attention_mask)
        if normalize_embeddings:
            norms = np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12, None)
            embeddings = (embeddings / norms).astype(np.float32, copy=False)
        return embeddings

    def encode(
        self,
        sentences: str | Sequence[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        batch_size: int = 32,
        **_: Any,
    ) -> np.ndarray:
        del show_progress_bar  # Accepted for SentenceTransformer API compatibility.
        if isinstance(sentences, str):
            return self._encode_batch([sentences], normalize_embeddings=normalize_embeddings)[0]

        items = list(sentences)
        if not items:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        chunks = [
            self._encode_batch(items[i : i + batch_size], normalize_embeddings=normalize_embeddings)
            for i in range(0, len(items), batch_size)
        ]
        return np.vstack(chunks) if len(chunks) > 1 else chunks[0]


def load_embedder(model_name_or_path: str = DEFAULT_EMBED_MODEL) -> Any:
    """Loads the lightweight ONNX embedder, falling back to SentenceTransformer if available."""
    try:
        return OnnxEmbeddingModel.from_pretrained(model_name_or_path)
    except FileNotFoundError:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise FileNotFoundError(
                f"Could not load ONNX weights for '{model_name_or_path}', and sentence-transformers is not installed."
            ) from exc
        return SentenceTransformer(model_name_or_path)


if __name__ == "__main__":
    target = os.getenv("CENTROID_EMBED_MODEL", "").strip() or DEFAULT_EMBED_MODEL
    resolved = resolve_onnx_model_files(target, local_files_only=False)
    print(f"Cached ONNX model '{target}': {resolved['onnx']}")
