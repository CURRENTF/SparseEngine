from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, auto

from sparseengine.distributed.topology import ParallelTopology
from sparseengine.models.spec import MODEL_SPECS
from sparseengine.operators.attention_capabilities import AttentionScoreKind

PREFILL_POLICY_ALL_CHUNKED = "all_chunked"
PREFILL_POLICY_LONG_BS1FULL_SHORT_BATCH = "long_bs1full_short_batch"
PREFILL_POLICY_AUTO = "auto"

SUPPORTED_PREFILL_POLICIES = {
    PREFILL_POLICY_ALL_CHUNKED,
    PREFILL_POLICY_LONG_BS1FULL_SHORT_BATCH,
}

METHOD_ALIASES = {
    None: "",
    "": "",
    "vanilla": "",
    "attention-sink": "streamingllm",
    "attention_sink": "streamingllm",
    "r-kv": "rkv",
    "r_kv": "rkv",
    "skip-kv": "skipkv",
    "skip_kv": "skipkv",
    "residualkv": "deltakv",
    # DeltaKV now has one public runtime.  The old names stay as aliases so old
    # config files still load, but all code routes through sparse_method="deltakv".
    "deltakv-less-memory": "deltakv",
    "deltakv_less_memory": "deltakv",
    "deltakv-less-memory-cudagraph": "deltakv",
    "deltakv_less_memory_cudagraph": "deltakv",
}

_KVZIP_INSTRUCTIONS = {
    "first": "\n\nRepeat the previous context exactly.",
    "continuation": "\n\nRepeat the part of the previous context exactly, starting with ",
}
# SNU KVzip model/template.py: preserve the assistant boundary, including the
# empty thinking block for Qwen3. These are assets, not user prompt wrappers.
SPARSE_AUXILIARY_PREFILL_TEMPLATES = {
    "kvzip": {
        "qwen2": dict(_KVZIP_INSTRUCTIONS, suffix="<|im_end|>\n<|im_start|>assistant\n"),
        "qwen3": dict(_KVZIP_INSTRUCTIONS, suffix="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "llama": dict(_KVZIP_INSTRUCTIONS, suffix="\n\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
    },
}
SPARSE_METHOD_MODEL_TYPES = {
    "deepseek_v4": frozenset({"deepseek_v4"}),
    "palu": frozenset({"llama", "qwen3"}),
    "kvzip": frozenset({"qwen2", "qwen3", "llama"}),
    # Dense explicit-KV families with full-width split-half RoPE.
    "pace": frozenset({"qwen2", "qwen3", "llama"}),
}

QUANTIZED_KV_METHODS = frozenset({"kivi", "turboquant", "fp8_kv"})

CANONICAL_SPARSE_METHODS = {
    "deepseek_v4",
    "palu",
    "",
    "streamingllm",
    "snapkv",
    "adakv",
    "kvzip",
    "h2o",
    "pace",
    "pyramidkv",
    "omnikv",
    "quest",
    "retroinfer",
    "rkv",
    "skipkv",
    "deltakv",
    *QUANTIZED_KV_METHODS,
}

class SpeculativeVerifySlotMode(Enum):
    UNSUPPORTED = auto()
    SHARED_TABLE = auto()
    PER_LAYER_TABLE = auto()
    COMPRESSED_RING = auto()


class DraftKVBindingMode(Enum):
    SHARED_SLOTS = auto()
    BOUNDED_RING = auto()


@dataclass(frozen=True)
class SpeculativeVerifyContract:
    slot_mode: SpeculativeVerifySlotMode
    default_draft_kv_binding: DraftKVBindingMode
    allows_decode_eviction: bool = False
    supports_radix_prefix_reuse: bool = False


_SHARED_VERIFY = SpeculativeVerifyContract(
    SpeculativeVerifySlotMode.SHARED_TABLE, DraftKVBindingMode.SHARED_SLOTS,
    supports_radix_prefix_reuse=True,
)
_PER_LAYER_VERIFY = SpeculativeVerifyContract(
    SpeculativeVerifySlotMode.PER_LAYER_TABLE, DraftKVBindingMode.BOUNDED_RING,
)
_NO_VERIFY = SpeculativeVerifyContract(
    SpeculativeVerifySlotMode.UNSUPPORTED, DraftKVBindingMode.BOUNDED_RING,
)
_SPECULATIVE_VERIFY_CONTRACTS = {
    **dict.fromkeys(("", "fp8_kv"), _SHARED_VERIFY),
    **dict.fromkeys(("snapkv", "streamingllm", "pyramidkv", "h2o", "kvzip", "rkv", "skipkv"), _PER_LAYER_VERIFY),
    **dict.fromkeys(("omnikv", "deepseek_v4", "quest", "retroinfer", "deltakv", "adakv", "pace", "palu", "kivi", "turboquant"), _NO_VERIFY),
}
if set(_SPECULATIVE_VERIFY_CONTRACTS) != CANONICAL_SPARSE_METHODS:
    raise RuntimeError("Speculative verify contracts must cover every canonical sparse method.")


def resolve_speculative_verify_contract(
    cache_method: str | None, *,
    draft_sliding_window: int | None = None, explicit_draft_window: int | None = None,
    has_linear_attention: bool = False, prefix_cache_offload: bool = False,
) -> SpeculativeVerifyContract:
    method = normalize_sparse_method(cache_method)
    base = _SPECULATIVE_VERIFY_CONTRACTS.get(method)
    if base is None or base.slot_mode is SpeculativeVerifySlotMode.UNSUPPORTED:
        raise ValueError(f"Cache method {method!r} does not implement speculative verification.")
    binding = base.default_draft_kv_binding
    if draft_sliding_window is not None or explicit_draft_window is not None or prefix_cache_offload:
        binding = DraftKVBindingMode.BOUNDED_RING
    return replace(
        base, default_draft_kv_binding=binding,
        supports_radix_prefix_reuse=base.supports_radix_prefix_reuse
        and binding is not DraftKVBindingMode.BOUNDED_RING,
    )


# Methods whose physical KV lifecycle is H2O cumulative-score eviction: one
# score vector per (layer, sequence), H2O prefill compaction and decode eviction.
# PACE (Planner-Aware Context Engine) adds a per-request foresight bonus to
# these scores and otherwise keeps the H2O lifecycle.
H2O_EVICTION_METHODS = frozenset({"h2o", "pace"})

SUPPORTED_SPARSE_METHODS = set(CANONICAL_SPARSE_METHODS)
SUPPORTED_SPARSE_METHOD_ALIASES = {str(k) for k in METHOD_ALIASES if k is not None and str(k)}

PREFILL_SPARSE_METHOD_ALIASES = {
    None: "",
    "": "",
    "dense": "",
    "h2o-prefill": "h2o_prefill",
    "h2o_prefill": "h2o_prefill",
    "flash-prefill-v2": "flashprefill_v2",
    "flash_prefill_v2": "flashprefill_v2",
    "flashprefill-v2": "flashprefill_v2",
    "flashprefill_v2": "flashprefill_v2",
}

CANONICAL_PREFILL_SPARSE_METHODS = {
    "",
    "h2o_prefill",
    "flashprefill_v2",
    "omnikv_prefill",
}

PREFILL_SPARSE_METHOD_COMPATIBILITY = {
    "": frozenset(CANONICAL_SPARSE_METHODS),
    "h2o_prefill": frozenset({"", "h2o", "pace"}),
    "omnikv_prefill": frozenset({"", "omnikv"}),
    "flashprefill_v2": frozenset({"", "omnikv", "quest", "snapkv", "h2o"}),
}


def normalize_prefill_sparse_method(method: str | None) -> str:
    if method in PREFILL_SPARSE_METHOD_ALIASES:
        return PREFILL_SPARSE_METHOD_ALIASES[method]
    return str(method).strip().lower().replace("-", "_")


def resolve_prefill_sparse_method(
    method: str | None,
    *,
    sparse_method: str | None,
) -> str:
    """Resolve the prefill algorithm, including cache-method defaults."""

    # A missing value keeps old `sparse_method="h2o"` configurations combined.
    # An explicit empty string is different: it requests decode-only H2O.
    if method is None and uses_h2o_eviction(sparse_method):
        return "h2o_prefill"
    return normalize_prefill_sparse_method(method)


def resolve_cache_sparse_method(
    sparse_method: str | None,
    *,
    prefill_sparse_method: str | None,
) -> str:
    """Resolve the method that owns physical KV state and step lifecycle."""

    normalized = normalize_sparse_method(sparse_method)
    resolved_prefill = resolve_prefill_sparse_method(
        prefill_sparse_method,
        sparse_method=normalized,
    )
    if resolved_prefill == "h2o_prefill":
        # H2O prefill eviction needs an H2O-lifecycle owner; a decode method
        # outside that family (including vanilla) is owned by plain H2O.
        return normalized if normalized in H2O_EVICTION_METHODS else "h2o"
    return normalized


def omnikv_prefill_layer_indices(config) -> tuple[int, ...]:
    """Logical KV consumers eligible for global cross-layer prefill selection."""
    layout = getattr(config, "runtime_layout", None)
    layer_types = getattr(config.hf_config, "layer_types", None)
    return tuple(
        layer for layer in range(config.hf_config.num_hidden_layers)
        if (layout is None or layout.is_full_attention(layer))
        and (layer_types is None or layer_types[layer] != "sliding_attention")
    )


def prefill_sparse_method_fingerprint(config) -> dict[str, object]:
    """Return prefill semantics that can change cached hidden-state-derived KV."""

    method = resolve_prefill_sparse_method(
        getattr(config, "prefill_sparse_method", ""),
        sparse_method=getattr(config, "sparse_method", ""),
    )
    payload: dict[str, object] = {"prefill_sparse_method": method}
    if method == "omnikv_prefill":
        for field_name in (
            "omnikv_prefill_full_attention_layers",
            "omnikv_prefill_keep_tokens",
            "omnikv_prefill_sink_keep_tokens",
            "omnikv_prefill_recent_keep_tokens",
            "sparse_attn_score_dtype",
            "engine_prefill_chunk_size",
            "max_num_batched_tokens",
        ):
            payload[field_name] = getattr(config, field_name, None)
    if method == "flashprefill_v2":
        for field_name in (
            "flashprefill_v2_k_block_m",
            "flashprefill_v2_k_block_n",
            "flashprefill_v2_abs_threshold",
            "flashprefill_v2_attention_sink_blocks",
            "flashprefill_v2_window_blocks",
            "flashprefill_v2_last_query_blocks",
            "flashprefill_v2_min_sparse_q_len",
            "flashprefill_v2_use_mean_correction",
        ):
            payload[field_name] = getattr(config, field_name, None)
    return payload

PREFIX_CACHE_SUPPORTED_METHODS = {
    "fp8_kv",
    "deltakv",
    "deepseek_v4",
    "",
    "streamingllm",
    "omnikv",
    "quest",
    "snapkv",
    "adakv",
    "h2o",
    "pace",
    "pyramidkv",
    "rkv",
    "skipkv",
}

H2O_SUPPORTED_MODEL_TYPES = frozenset(MODEL_SPECS) - {"gemma4"}

SKIPKV_ASSET_MODEL_NAMES = frozenset(
    {
        "DeepSeek-R1-Distill-Llama-8B",
        "DeepSeek-R1-Distill-Qwen-7B",
        "DeepSeek-R1-Distill-Qwen-14B",
    }
)


@dataclass(frozen=True)
class ModelRuntimeCompatibility:
    sparse_methods: frozenset[str]
    prefix_cache_methods: frozenset[str]
    decode_graph_methods: frozenset[str] = frozenset()


class PrefillScoreCollectionKind(Enum):
    NONE = auto()
    METHOD_OWNED_POSTHOC_REDUCED = auto()
    MAIN_ATTENTION_REDUCED = auto()
    MAIN_ATTENTION_PER_HEAD = auto()


@dataclass(frozen=True)
class SparsePrefillAttentionContract:
    main_score_kind: AttentionScoreKind
    score_collection: PrefillScoreCollectionKind
    layer_varying_page_table: bool
    optional_score_output: bool = False


_PREFILL_POSTHOC_SCORE_METHODS = frozenset(
    {"snapkv", "adakv", "pyramidkv", "h2o", "pace"}
)

# Prefill provider planning may be reused across transformer layers only when
# every layer reads the same physical slot table. OmniKV keeps Standard's
# shared table, and QuEST does not apply its query-aware page selection until
# decode. SnapKV-family managers and DeltaKV own per-layer physical tables.
_PREFILL_LAYER_VARYING_PAGE_TABLE = {
    "deepseek_v4": True,
    "palu": False,
    **dict.fromkeys(QUANTIZED_KV_METHODS, False),
    "": False,
    "streamingllm": True,
    "snapkv": True,
    "adakv": True,
    "kvzip": True,
    "h2o": True,
    "pace": True,
    "pyramidkv": True,
    "omnikv": False,
    "quest": False,
    "retroinfer": False,
    "rkv": True,
    "skipkv": True,
    "deltakv": True,
}
if set(_PREFILL_LAYER_VARYING_PAGE_TABLE) != CANONICAL_SPARSE_METHODS:
    raise RuntimeError(
        "Prefill page-table contracts must cover every canonical sparse method."
    )

# Static method score contracts let providers bind before CUDA Graph capture
# instead of changing the score-producing implementation during replay.
_DECODE_ATTENTION_SCORE_KINDS = {
    "omnikv": AttentionScoreKind.RAW_QK_PER_HEAD,
    "skipkv": AttentionScoreKind.RAW_QK_PER_HEAD,
    "deltakv": AttentionScoreKind.RAW_QK_PER_HEAD,
}


def resolve_sparse_prefill_score_mode(
    method: str | None,
    configured_mode: str | None,
) -> str:
    """Resolve the method-owned prefill score mode before provider binding."""

    normalized = normalize_sparse_method(method)
    if configured_mode is None:
        return (
            "logits"
            if normalized == "snapkv" or normalized in H2O_EVICTION_METHODS
            else "probability"
        )
    return str(configured_mode).strip().lower()


def sparse_prefill_attention_contract(
    method: str | None,
    *,
    prefill_sparse_method: str | None = None,
    sparse_prefill_score_mode: str | None = None,
    h2o_prefill_score_window: int = 128,
) -> SparsePrefillAttentionContract:
    normalized = normalize_sparse_method(method)
    if normalized not in CANONICAL_SPARSE_METHODS:
        raise ValueError(f"Unknown sparse method {normalized!r}.")
    resolved_prefill_method = resolve_prefill_sparse_method(
        prefill_sparse_method,
        sparse_method=normalized,
    )
    if resolved_prefill_method == "omnikv_prefill":
        return SparsePrefillAttentionContract(
            main_score_kind=AttentionScoreKind.RAW_QK_PER_HEAD,
            score_collection=PrefillScoreCollectionKind.MAIN_ATTENTION_PER_HEAD,
            layer_varying_page_table=True,
            optional_score_output=True,
        )
    cache_method = resolve_cache_sparse_method(
        normalized,
        prefill_sparse_method=resolved_prefill_method,
    )
    h2o_score_collection = cache_method in H2O_EVICTION_METHODS
    layer_varying_page_table = _PREFILL_LAYER_VARYING_PAGE_TABLE[cache_method]
    fused_h2o_score = (
        h2o_score_collection
        and resolved_prefill_method != "flashprefill_v2"
        and resolve_sparse_prefill_score_mode(
            cache_method,
            sparse_prefill_score_mode,
        )
        == "logits"
        and int(h2o_prefill_score_window) == 0
    )
    if fused_h2o_score:
        return SparsePrefillAttentionContract(
            main_score_kind=AttentionScoreKind.RAW_QK_REDUCED,
            score_collection=PrefillScoreCollectionKind.MAIN_ATTENTION_REDUCED,
            layer_varying_page_table=layer_varying_page_table,
        )
    collection = (
        PrefillScoreCollectionKind.METHOD_OWNED_POSTHOC_REDUCED
        if cache_method in _PREFILL_POSTHOC_SCORE_METHODS
        else PrefillScoreCollectionKind.NONE
    )
    return SparsePrefillAttentionContract(
        main_score_kind=AttentionScoreKind.NONE,
        score_collection=collection,
        layer_varying_page_table=layer_varying_page_table,
    )


def h2o_uses_fused_prefill_score(config) -> bool:
    return (
        resolve_cache_sparse_method(
            getattr(config, "sparse_method", None),
            prefill_sparse_method=getattr(config, "prefill_sparse_method", None),
        )
        in H2O_EVICTION_METHODS
        and resolve_prefill_sparse_method(
            getattr(config, "prefill_sparse_method", None),
            sparse_method=getattr(config, "sparse_method", None),
        )
        != "flashprefill_v2"
        and resolve_sparse_prefill_score_mode(
            "h2o",
            getattr(config, "sparse_prefill_score_mode", None),
        )
        == "logits"
        and int(getattr(config, "h2o_prefill_score_window", 128)) == 0
    )


def skipkv_can_reach_decode_eviction(config) -> bool:
    """SkipKV needs per-token scores only when a request can reach compaction."""
    budget = config.sink_keep_tokens + config.decode_keep_tokens + config.recent_keep_tokens
    return budget > 0 and config.max_model_len >= budget + config.skipkv_compression_interval


def sparse_decode_attention_requires_scores(
    method: str | None,
    *,
    h2o_decode_eviction: bool = False,
    runtime_config=None,
) -> bool:
    """Return whether a prepared decode implementation must support scores."""
    if normalize_sparse_method(method) == "skipkv" and runtime_config is not None:
        return skipkv_can_reach_decode_eviction(runtime_config)

    return (
        sparse_decode_attention_score_kind(
            method, h2o_decode_eviction=h2o_decode_eviction,
        )
        is not AttentionScoreKind.NONE
    )


def sparse_decode_attention_score_kind(
    method: str | None,
    *,
    h2o_decode_eviction: bool = False,
    attention_cache_layout: str = "explicit_kv",
) -> AttentionScoreKind:
    """Return the score representation consumed by sparse decode logic.

    OmniKV, SkipKV, and DeltaKV normalize each head in ``SparseController``
    before reducing across heads, so providers must preserve raw per-head QK.
    SnapKV and PyramidKV score cached query windows after the decode step.
    Explicit-KV H2O consumes probabilities summed over heads. MLA H2O uses
    an explicit head-reduced-logit softmax approximation in its runtime.
    """

    normalized = normalize_sparse_method(method)
    if normalized not in CANONICAL_SPARSE_METHODS:
        raise ValueError(f"Unknown sparse method {normalized!r}.")
    if normalized in H2O_EVICTION_METHODS and h2o_decode_eviction:
        if attention_cache_layout == "mla_latent":
            return AttentionScoreKind.RAW_QK_REDUCED
        return AttentionScoreKind.ATTENTION_PROBABILITY_REDUCED
    return _DECODE_ATTENTION_SCORE_KINDS.get(
        normalized,
        AttentionScoreKind.NONE,
    )


_MOE_SPARSE_METHODS = frozenset(
    {"", "streamingllm", "snapkv", "h2o", "pyramidkv", "omnikv", "quest", "rkv"}
)

DENSE_MODEL_COMPATIBILITY = ModelRuntimeCompatibility(
    sparse_methods=frozenset(CANONICAL_SPARSE_METHODS),
    prefix_cache_methods=frozenset(PREFIX_CACHE_SUPPORTED_METHODS),
    decode_graph_methods=frozenset(CANONICAL_SPARSE_METHODS - {"retroinfer"}),
)

QWEN3_MOE_EP_COMPATIBILITY = ModelRuntimeCompatibility(
    sparse_methods=_MOE_SPARSE_METHODS | QUANTIZED_KV_METHODS | {"retroinfer"},
    prefix_cache_methods=frozenset(
        {"", "omnikv", "quest", "snapkv", "h2o", "pyramidkv", "rkv"}
    ),
    decode_graph_methods=_MOE_SPARSE_METHODS | QUANTIZED_KV_METHODS,
)

QWEN3_MOE_TP_EP_COMPATIBILITY = ModelRuntimeCompatibility(
    sparse_methods=_MOE_SPARSE_METHODS | QUANTIZED_KV_METHODS,
    prefix_cache_methods=frozenset({"", "snapkv"}),
    decode_graph_methods=_MOE_SPARSE_METHODS | QUANTIZED_KV_METHODS,
)

QWEN3_MOE_TP_COMPATIBILITY = QWEN3_MOE_TP_EP_COMPATIBILITY

QWEN35_MOE_COMPATIBILITY = ModelRuntimeCompatibility(
    sparse_methods=_MOE_SPARSE_METHODS,
    prefix_cache_methods=frozenset({""}),
    decode_graph_methods=_MOE_SPARSE_METHODS,
)

MINIMAX_M2_EP_COMPATIBILITY = ModelRuntimeCompatibility(
    sparse_methods=_MOE_SPARSE_METHODS | {"retroinfer"},
    prefix_cache_methods=frozenset({"", "omnikv", "quest", "snapkv"}),
    decode_graph_methods=_MOE_SPARSE_METHODS,
)

MINIMAX_M2_TP_EP_COMPATIBILITY = ModelRuntimeCompatibility(
    sparse_methods=MINIMAX_M2_EP_COMPATIBILITY.sparse_methods,
    prefix_cache_methods=MINIMAX_M2_EP_COMPATIBILITY.prefix_cache_methods,
    decode_graph_methods=MINIMAX_M2_EP_COMPATIBILITY.decode_graph_methods,
)

GLM4_MOE_LITE_EP_COMPATIBILITY = ModelRuntimeCompatibility(
    sparse_methods=frozenset(
        {"", "streamingllm", "snapkv", "h2o", "pyramidkv", "omnikv", "quest", "rkv"}
    ),
    prefix_cache_methods=frozenset(
        {"", "streamingllm", "snapkv", "h2o", "omnikv", "quest", "rkv"}
    ),
    decode_graph_methods=frozenset(
        {"", "streamingllm", "snapkv", "h2o", "omnikv", "quest", "rkv"}
    ),
)

GEMMA4_COMPATIBILITY = ModelRuntimeCompatibility(
    sparse_methods=frozenset({"", "streamingllm", "omnikv"}),
    prefix_cache_methods=frozenset({"", "streamingllm", "omnikv"}),
    decode_graph_methods=frozenset({"", "streamingllm", "omnikv"}),
)

MODEL_RUNTIME_COMPATIBILITY = {
    "deepseek_v4": ModelRuntimeCompatibility(
        sparse_methods=frozenset({"deepseek_v4"}), prefix_cache_methods=frozenset({"deepseek_v4"}),
        decode_graph_methods=frozenset({"deepseek_v4"}),
    ),
    **{
        model_type: DENSE_MODEL_COMPATIBILITY
        for model_type in ("qwen2", "qwen3", "qwen3_5", "llama")
    },
    "qwen3_moe": QWEN3_MOE_EP_COMPATIBILITY,
    "qwen3_5_moe": QWEN35_MOE_COMPATIBILITY,
    "minimax_m2": MINIMAX_M2_EP_COMPATIBILITY,
    "glm4_moe_lite": GLM4_MOE_LITE_EP_COMPATIBILITY,
    "gemma4": GEMMA4_COMPATIBILITY,
}

DECODE_CUDA_GRAPH_SUPPORTED_METHODS = set(CANONICAL_SPARSE_METHODS) - {"retroinfer"}
TP_DECODE_CUDA_GRAPH_SUPPORTED_METHODS = {
    "kvzip",
    *QUANTIZED_KV_METHODS,
    "",
    "streamingllm",
    "snapkv",
    "h2o",
    "pyramidkv",
    "omnikv",
    "quest",
    "rkv",
    "skipkv",
}


def decode_graph_path_id(method: str) -> str:
    """One graph-stable decode family for all request lengths."""
    return "unified" if method else "dense"


_DEFAULT_PREFILL_POLICY_BY_METHOD = {
    "deepseek_v4": PREFILL_POLICY_ALL_CHUNKED,
    "palu": PREFILL_POLICY_ALL_CHUNKED,
    **dict.fromkeys(QUANTIZED_KV_METHODS, PREFILL_POLICY_ALL_CHUNKED),
    "": PREFILL_POLICY_ALL_CHUNKED,
    "streamingllm": PREFILL_POLICY_ALL_CHUNKED,
    "snapkv": PREFILL_POLICY_ALL_CHUNKED,
    "adakv": PREFILL_POLICY_ALL_CHUNKED,
    "kvzip": PREFILL_POLICY_ALL_CHUNKED,
    "h2o": PREFILL_POLICY_ALL_CHUNKED,
    "pace": PREFILL_POLICY_ALL_CHUNKED,
    "pyramidkv": PREFILL_POLICY_LONG_BS1FULL_SHORT_BATCH,
    "omnikv": PREFILL_POLICY_ALL_CHUNKED,
    "quest": PREFILL_POLICY_ALL_CHUNKED,
    "retroinfer": PREFILL_POLICY_ALL_CHUNKED,
    "rkv": PREFILL_POLICY_ALL_CHUNKED,
    "skipkv": PREFILL_POLICY_ALL_CHUNKED,
    "deltakv": PREFILL_POLICY_LONG_BS1FULL_SHORT_BATCH,
}

PREFILL_POLICY_BY_METHOD = {
    **_DEFAULT_PREFILL_POLICY_BY_METHOD,
    **{
        alias: _DEFAULT_PREFILL_POLICY_BY_METHOD[method]
        for alias, method in METHOD_ALIASES.items() if alias
    },
}


def normalize_sparse_method(method: str | None) -> str:
    if method is None:
        return ""
    normalized = str(method).strip().lower()
    return METHOD_ALIASES.get(normalized, normalized)


def uses_h2o_eviction(method: str | None) -> bool:
    """Return whether the method owns KV state through the H2O eviction lifecycle."""
    return normalize_sparse_method(method) in H2O_EVICTION_METHODS


def validate_sparse_method_assets(method: str | None, model_path: str) -> None:
    if normalize_sparse_method(method) != "skipkv":
        return
    model_name = str(model_path).rstrip("/").split("/")[-1]
    if model_name not in SKIPKV_ASSET_MODEL_NAMES:
        supported = ", ".join(sorted(SKIPKV_ASSET_MODEL_NAMES))
        raise ValueError(
            "SkipKV is supported only for models with released steering assets: "
            f"{supported}. Got model basename {model_name!r}."
        )


# PACE renumbers once next_physical + headroom reaches the position limit. Renumber
# checks run after every prefill chunk and every decode step, so at most one prefill
# chunk is appended between two checks; the margin is extra slack on top of that. It is
# kept equal to the reference implementation's value so the native method renumbers at
# exactly the same points (parity). It is therefore a constant, not a tuning knob.
PACE_POSITION_HEADROOM_MARGIN = 64


def pace_position_headroom(engine_prefill_chunk_size: int) -> int:
    """Positions that may be appended between two PACE renumber checks."""
    return int(engine_prefill_chunk_size) + PACE_POSITION_HEADROOM_MARGIN


def request_logical_length_limit(config) -> int | None:
    """Largest prompt + generation length a request may declare, or None if unbounded.

    PACE with bounded positions keeps physical rows and RoPE positions bounded
    independently of the logical session length; ``max_model_len`` then bounds
    the physical row, which its cache manager validates per step.
    """
    if (
        normalize_sparse_method(getattr(config, "sparse_method", "")) == "pace"
        and bool(getattr(config, "pace_bounded_positions", False))
    ):
        return None
    return int(config.max_model_len)


def resolve_decode_context_capacity(config) -> int:
    """Return the context capacity required by the decode attention provider."""
    capacity = int(config.max_model_len)
    if normalize_sparse_method(config.sparse_method) != "quest":
        return capacity
    page_size = int(config.quest_chunk_size)
    token_budget = int(config.quest_token_budget)
    page_budget = max(3, token_budget // page_size)
    return min(capacity, max(token_budget, page_budget * page_size, page_size))


def validate_prefix_prune_keep_tokens(config, keep_tokens: int) -> None:
    """Validate method-specific keep budgets before enqueueing a prune job."""
    if normalize_sparse_method(config.sparse_method) != "quest":
        return
    page_size = int(config.prefix_cache_block_size)
    if int(keep_tokens) % page_size:
        raise ValueError(
            "QuEST prefix pruning requires keep_tokens to be page aligned: "
            f"keep_tokens={keep_tokens} page_size={page_size}."
        )


def is_deltakv_method(method: str | None) -> bool:
    return normalize_sparse_method(method) == "deltakv"


def is_decode_cuda_graph_supported(method: str | None) -> bool:
    return normalize_sparse_method(method) in DECODE_CUDA_GRAPH_SUPPORTED_METHODS


def is_tp_decode_cuda_graph_supported(method: str | None) -> bool:
    return normalize_sparse_method(method) in TP_DECODE_CUDA_GRAPH_SUPPORTED_METHODS


def validate_model_runtime_compatibility(
    *,
    model_type: str,
    sparse_method: str | None,
    topology: ParallelTopology,
    decode_graph: bool,
    enable_prefix_caching: bool,
    decode_sparse_method: str | None = None,
    use_compression: bool = True,
) -> ModelRuntimeCompatibility:
    model_type = str(model_type or "").strip().lower()
    method = normalize_sparse_method(sparse_method)
    decode_method = normalize_sparse_method(
        sparse_method if decode_sparse_method is None else decode_sparse_method
    )
    model_types = SPARSE_METHOD_MODEL_TYPES.get(method)
    if model_types is not None and model_type not in model_types:
        raise NotImplementedError(
            f"{method} requires one of {sorted(model_types)}; "
            f"its lifecycle for {model_type!r} is not implemented."
        )
    if method == "retroinfer" and topology.attn_tp_size != 1:
        raise ValueError("RetroInfer GPU-only v1 requires attention TP=1.")
    if method == "pace" and (
        topology.attn_tp_size, topology.moe_ep_size, topology.attn_dp_size
    ) != (1, 1, 1):
        raise ValueError(
            "PACE is validated only for TP=EP=DP=1; got "
            f"TP={topology.attn_tp_size} EP={topology.moe_ep_size} "
            f"DP={topology.attn_dp_size}."
        )
    compatibility = MODEL_RUNTIME_COMPATIBILITY.get(model_type)
    if model_type == "qwen3_moe" and topology.attn_tp_size > 1:
        compatibility = QWEN3_MOE_TP_EP_COMPATIBILITY
    if model_type == "qwen3_5_moe" and not use_compression and topology.attn_tp_size == 1:
        compatibility = replace(
            compatibility,
            sparse_methods=compatibility.sparse_methods | {"deltakv"},
            prefix_cache_methods=compatibility.prefix_cache_methods | {"deltakv"},
            decode_graph_methods=compatibility.decode_graph_methods | {"deltakv"},
        )
    if compatibility is None:
        raise NotImplementedError(
            f"Unsupported SparseEngine model_type={model_type!r}."
        )

    if bool(decode_graph) and decode_method not in compatibility.decode_graph_methods:
        supported = ", ".join(
            "'vanilla'" if item == "" else repr(item)
            for item in sorted(compatibility.decode_graph_methods)
        )
        raise ValueError(
            f"{model_type} v1 decode_graph is validated only for {supported}; "
            f"got method={decode_method!r}."
        )
    if method not in compatibility.sparse_methods:
        supported = ", ".join(
            "'vanilla'" if item == "" else repr(item)
            for item in sorted(compatibility.sparse_methods)
        )
        raise ValueError(
            f"Unsupported {model_type} sparse method "
            f"{method!r}; validated methods: {supported}."
        )
    if bool(enable_prefix_caching) and method not in compatibility.prefix_cache_methods:
        supported = ", ".join(
            "'vanilla'" if item == "" else repr(item)
            for item in sorted(compatibility.prefix_cache_methods)
        )
        raise ValueError(
            f"{model_type} prefix caching is validated only for {supported}; got method={method!r}."
        )
    return compatibility


def get_default_prefill_schedule_policy(method: str | None) -> str:
    normalized = normalize_sparse_method(method)
    if normalized not in _DEFAULT_PREFILL_POLICY_BY_METHOD:
        supported = ", ".join(repr(name) for name in sorted(CANONICAL_SPARSE_METHODS) if name)
        aliases = ", ".join(repr(name) for name in sorted(SUPPORTED_SPARSE_METHOD_ALIASES))
        raise ValueError(
            f"Unsupported sparse_method={method!r}. Supported methods: '', {supported}. "
            f"Supported aliases: {aliases}."
        )
    return _DEFAULT_PREFILL_POLICY_BY_METHOD[normalized]


def resolve_prefill_schedule_policy(method: str | None, policy: str | None) -> str:
    default_policy = get_default_prefill_schedule_policy(method)
    if policy is None:
        return default_policy

    requested = str(policy).strip().lower()
    if requested in {"", PREFILL_POLICY_AUTO}:
        return default_policy
    if requested not in SUPPORTED_PREFILL_POLICIES:
        supported = ", ".join(repr(name) for name in sorted(SUPPORTED_PREFILL_POLICIES))
        raise ValueError(
            f"Unsupported prefill_schedule_policy={policy!r}. Supported policies: {supported}, "
            f"or {PREFILL_POLICY_AUTO!r}."
        )
    if requested != default_policy:
        raise ValueError(
            "prefill_schedule_policy must match the registry default for reproducibility. "
            f"method={normalize_sparse_method(method)!r} requested={requested!r} default={default_policy!r}."
        )
    return requested
