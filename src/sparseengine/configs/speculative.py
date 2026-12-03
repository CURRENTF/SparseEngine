"""Validation and resolution for lossless speculative decoding settings."""
from __future__ import annotations

_VALID_SPECULATIVE_METHODS = frozenset({"", "auto", "mtp", "suffix", "ngram"})
_MTP_SUPPORTED_MODEL_TYPES = frozenset({"glm4_moe_lite"})
_DEFAULT_MTP_DRAFT_TOKENS = 3
_DEFAULT_SUFFIX_DRAFT_TOKENS = 5


def _model_supports_native_mtp(config) -> bool:
    hf_config = getattr(config, "hf_config", None)
    if hf_config is None:
        return False
    model_type = str(getattr(hf_config, "model_type", "") or "").lower()
    if model_type not in _MTP_SUPPORTED_MODEL_TYPES:
        return False
    num_mtp = int(getattr(hf_config, "num_nextn_predict_layers", 0) or 0)
    return num_mtp > 0


def normalize_speculative(config) -> None:
    """Normalize and validate speculative decoding config after model/method resolution."""
    raw_method = getattr(config, "speculative_method", None)
    method = "" if raw_method is None else str(raw_method).strip().lower()
    if method == "none":
        method = ""
    if method not in _VALID_SPECULATIVE_METHODS:
        raise ValueError(
            "Unsupported speculative_method="
            f"{raw_method!r}; expected one of None, 'auto', 'mtp', 'suffix', 'ngram'."
        )

    if method == "ngram":
        method = "suffix"
    elif method == "auto":
        method = "mtp" if _model_supports_native_mtp(config) else "suffix"

    config.resolved_speculative_method = method

    if not method:
        config.resolved_num_speculative_tokens = 0
        return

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
        k = _DEFAULT_MTP_DRAFT_TOKENS if method == "mtp" else _DEFAULT_SUFFIX_DRAFT_TOKENS
    else:
        if isinstance(raw_k, bool) or not isinstance(raw_k, int) or not (1 <= raw_k <= 16):
            raise ValueError(
                f"num_speculative_tokens must be an integer in [1, 16], got {raw_k!r}."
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

    # Validate runtime compatibility explicitly (fail fast, no silent fallback).
    if getattr(config, "resolved_cache_sparse_method", ""):
        raise ValueError(
            "Speculative decoding currently requires the standard dense KV cache "
            f"(got resolved_cache_sparse_method={config.resolved_cache_sparse_method!r})."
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
