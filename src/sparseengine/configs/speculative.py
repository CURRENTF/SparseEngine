"""Validation and resolution for lossless speculative decoding settings."""
from __future__ import annotations

import json
from pathlib import Path

from sparseengine.method_registry import resolve_speculative_verify_contract

_DRAFT_ARCHITECTURES = {"DFlashDraftModel": "dflash", "DFlash2DraftModel": "dflash2", "DSparkDraftModel": "dspark"}
_VALID_SPECULATIVE_METHODS = frozenset(
    {"", "auto", "dflash", "dflash2", "dspark", "mtp", "suffix", "ngram"}
)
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
    draft_model = getattr(config, "speculative_draft_model", None)
    method = "" if raw_method is None else str(raw_method).strip().lower()
    if method == "none":
        method = ""
    if method not in _VALID_SPECULATIVE_METHODS:
        raise ValueError(
            "Unsupported speculative_method="
            f"{raw_method!r}; expected one of None, 'auto', 'dflash', 'dflash2', 'dspark', 'mtp', 'suffix', 'ngram'."
        )

    raw = {}
    draft_window = None
    if method in _DRAFT_ARCHITECTURES.values() or (method == "auto" and draft_model):
        if not draft_model:
            raise ValueError(f"speculative_method={method!r} requires speculative_draft_model.")
        raw = json.loads((Path(draft_model) / "config.json").read_text(encoding="utf-8"))
        architectures = raw.get("architectures", [])
        families = {_DRAFT_ARCHITECTURES[a] for a in architectures if a in _DRAFT_ARCHITECTURES}
        if len(families) != 1:
            raise ValueError(f"Unsupported speculative draft architectures {architectures!r}.")
        family = families.pop()
        if method not in {"auto", family}:
            raise ValueError(f"Checkpoint is {family!r}, incompatible with speculative_method={method!r}.")
        method = family
        layers = raw.get("layer_types") or []
        if layers and all(layer == "sliding_attention" for layer in layers):
            draft_window = raw.get("sliding_window")
            if type(draft_window) is not int or draft_window <= 0:
                raise ValueError("Sliding attention draft requires a positive sliding_window.")

    if method == "ngram":
        method = "suffix"
    elif method == "auto":
        if _model_supports_native_mtp(config):
            method = "mtp"
        else:
            method = "suffix"

    config.resolved_speculative_method = method

    if not method:
        config.resolved_num_speculative_tokens = 0
        return

    if getattr(config, "speculative_verify_math_mode", "decode") not in {"decode", "packed"}:
        raise ValueError("speculative_verify_math_mode must be 'decode' or 'packed'.")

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
    checkpoint_k = None
    if raw:
        draft_config = raw.get("dspark_config") or raw.get("dflash_config") or {}
        width = draft_config.get("block_size", raw.get("block_size", 16))
        checkpoint_k = width if method == "dspark" else width - 1
    if raw_k is None:
        if checkpoint_k is not None:
            k = checkpoint_k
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
    if not 1 <= k <= 31:
        raise ValueError(f"Draft width requires num_speculative_tokens in [1, 31], got {k}.")
    if checkpoint_k is not None and k > checkpoint_k:
        raise ValueError(f"Requested {k} draft tokens exceeds checkpoint capacity {checkpoint_k}.")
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
    window = getattr(config, "speculative_draft_window_size", None)
    if window is not None and (type(window) is not int or window <= 0):
        raise ValueError("speculative_draft_window_size must be a positive integer.")
    contract = resolve_speculative_verify_contract(
        cache_method, speculative_method=method, draft_sliding_window=draft_window,
        explicit_draft_window=window, prefix_cache_offload=getattr(config, "enable_prefix_cache_offload", False),
        has_linear_attention=bool(getattr(getattr(config, "runtime_layout", None), "linear_attention_layer_indices", ())),
    )
    config.resolved_speculative_verify_contract = contract
    if not contract.allows_decode_eviction and getattr(config, f"{cache_method}_decode_eviction", False):
        raise ValueError(f"Speculative verification requires {cache_method}_decode_eviction=False.")
    if getattr(config, "kv_cache_layout", "auto") == "head_slots":
        raise ValueError(
            "Speculative decoding does not support kv_cache_layout='head_slots'."
        )
    if method != "suffix" and getattr(config, "tensor_parallel_size", 1) > 1:
        raise ValueError("Neural draft models currently require tensor_parallel_size=1.")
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
        model_cfg = getattr(config, "outer_hf_config", None) or config.hf_config
        if model_cfg.model_type not in {"qwen3_5", "qwen3_5_moe"}:
            raise ValueError(f"Hybrid model {model_cfg.model_type!r} has no recurrent verify participant.")
