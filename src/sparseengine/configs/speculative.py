"""Validation and resolution for lossless speculative decoding settings."""
from __future__ import annotations

import json
from pathlib import Path

_VALID_SPECULATIVE_METHODS = frozenset(
    {"", "auto", "dflash", "dflash2", "mtp", "suffix", "ngram"}
)
_MTP_SUPPORTED_MODEL_TYPES = frozenset({"glm4_moe_lite"})
_SPARSE_METHODS_COMPATIBLE_WITH_SPECULATIVE = frozenset(
    {
        "",
        "omnikv",
        "snapkv",
        "streamingllm",
        "pyramidkv",
        "h2o",
        "kvzip",
        "rkv",
        "skipkv",
    }
)
_DEFAULT_MTP_DRAFT_TOKENS = 3
_DEFAULT_SUFFIX_DRAFT_TOKENS = 5
_DEFAULT_DFLASH_DRAFT_TOKENS = 15


def _model_supports_native_mtp(config) -> bool:
    hf_config = getattr(config, "hf_config", None)
    if hf_config is None:
        return False
    model_type = str(getattr(hf_config, "model_type", "") or "").lower()
    if model_type not in _MTP_SUPPORTED_MODEL_TYPES:
        return False
    num_mtp = int(getattr(hf_config, "num_nextn_predict_layers", 0) or 0)
    return num_mtp > 0


def _read_dflash_block_size(draft_model_path: str) -> int | None:
    cfg_path = Path(draft_model_path) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    dflash_cfg = raw.get("dflash_config") or {}
    block_size = dflash_cfg.get("block_size", raw.get("block_size"))
    return int(block_size) if block_size is not None else None


def normalize_speculative(config) -> None:
    """Normalize and validate speculative decoding config after model/method resolution."""
    raw_method = getattr(config, "speculative_method", None)
    draft_model = getattr(config, "speculative_draft_model", None)
    method = "" if raw_method is None else str(raw_method).strip().lower()
    if method == "none":
        method = ""
    if method not in _VALID_SPECULATIVE_METHODS:
        raise ValueError(
            "Unsupported speculative_method="
            f"{raw_method!r}; expected one of None, 'auto', 'dflash', 'dflash2', 'mtp', 'suffix', 'ngram'."
        )

    if method == "ngram":
        method = "suffix"
    elif method == "auto":
        if draft_model:
            method = "dflash"
        elif _model_supports_native_mtp(config):
            method = "mtp"
        else:
            method = "suffix"

    config.resolved_speculative_method = method

    if not method:
        config.resolved_num_speculative_tokens = 0
        return

    if method in {"dflash", "dflash2"}:
        if not draft_model:
            raise ValueError(
                f"speculative_method={method!r} requires speculative_draft_model "
                "pointing to a DFlash/DFlash2 checkpoint directory."
            )
        if not Path(str(draft_model)).is_dir():
            raise FileNotFoundError(
                f"speculative_draft_model directory does not exist: {draft_model!r}."
            )

    if method == "mtp" and not _model_supports_native_mtp(config):
        model_type = getattr(getattr(config, "hf_config", None), "model_type", None)
        num_mtp = getattr(
            getattr(config, "hf_config", None), "num_nextn_predict_layers", 0
        )
        raise ValueError(
            "speculative_method='mtp' requires a model with supported native MTP "
            f"weights; got model_type={model_type!r}, num_nextn_predict_layers={num_mtp}."
        )

    raw_k = getattr(config, "num_speculative_tokens", None)
    if raw_k is None:
        if method in {"dflash", "dflash2"}:
            block_size = _read_dflash_block_size(str(draft_model))
            k = (block_size - 1) if (block_size is not None and block_size >= 2) else _DEFAULT_DFLASH_DRAFT_TOKENS
        elif method == "mtp":
            k = _DEFAULT_MTP_DRAFT_TOKENS
        else:
            k = _DEFAULT_SUFFIX_DRAFT_TOKENS
    else:
        if isinstance(raw_k, bool) or not isinstance(raw_k, int) or not (1 <= raw_k <= 31):
            raise ValueError(
                f"num_speculative_tokens must be an integer in [1, 31], got {raw_k!r}."
            )
        k = int(raw_k)
    config.resolved_num_speculative_tokens = k

    min_n = int(getattr(config, "speculative_ngram_min_n", 2))
    max_n = int(getattr(config, "speculative_ngram_max_n", 8))
    if min_n < 2 or max_n < min_n:
        raise ValueError(
            "speculative_ngram_min_n must be >= 2 and <= speculative_ngram_max_n, "
            f"got min_n={min_n}, max_n={max_n}."
        )
    max_bs = int(getattr(config, "speculative_max_batch_size", 16))
    if max_bs <= 0:
        raise ValueError(
            f"speculative_max_batch_size must be positive, got {max_bs}."
        )
    conf_thr = float(getattr(config, "speculative_confidence_threshold", 0.0))
    if not (0.0 <= conf_thr <= 1.0):
        raise ValueError(
            f"speculative_confidence_threshold must be in [0.0, 1.0], got {conf_thr}."
        )

    # Validate runtime & sparse-method compatibility explicitly (fail fast).
    cache_method = str(getattr(config, "resolved_cache_sparse_method", "") or "")
    if cache_method not in _SPARSE_METHODS_COMPATIBLE_WITH_SPECULATIVE:
        raise ValueError(
            "Speculative decoding is not supported with "
            f"resolved_cache_sparse_method={cache_method!r}; supported methods: "
            f"{sorted(_SPARSE_METHODS_COMPATIBLE_WITH_SPECULATIVE)}."
        )
    if cache_method == "h2o" and bool(getattr(config, "h2o_decode_eviction", False)):
        raise ValueError(
            "Speculative decoding with H2O currently requires h2o_decode_eviction=False "
            "(prefill-eviction H2O is supported)."
        )
    if cache_method == "snapkv" and bool(getattr(config, "snapkv_decode_eviction", False)):
        raise ValueError(
            "Speculative decoding with SnapKV currently requires snapkv_decode_eviction=False "
            "(prefill-eviction SnapKV is supported)."
        )
    if getattr(config, "kv_cache_layout", "auto") == "head_slots":
        raise ValueError(
            "Speculative decoding does not support kv_cache_layout='head_slots'."
        )
    if getattr(config, "attn_dp_size", 1) > 1:
        raise ValueError(
            "Speculative decoding currently requires data_parallel_size=1."
        )
    if getattr(config, "resolved_prefix_cache_mode", "disabled") == "chain":
        raise ValueError(
            "Speculative decoding currently supports radix or disabled prefix caching, "
            "not chain prefix cache mode."
        )
    if getattr(config, "enable_multimodal", False):
        raise ValueError(
            "Speculative decoding currently supports text-only models."
        )
    runtime_layout = getattr(config, "runtime_layout", None)
    if runtime_layout is not None and getattr(
        runtime_layout, "linear_attention_layer_indices", ()
    ):
        raise ValueError(
            "Speculative decoding does not yet support hybrid linear-attention models."
        )
