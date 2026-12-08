import torch
import triton
import triton.language as tl
from torch import nn

from sparseengine.kernels.external.flashinfer.sampling import (
    resolve_flashinfer_sampling,
    sampling_compute_capability,
)


_SAMPLING_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_NUCLEUS_TILE_SIZE = 1024
_INVALID_DISTRIBUTION = (
    "Stochastic sampling requires a finite maximum, finite temperature and top_p in (0, 1]"
)


@triton.jit(debug=True, do_not_specialize=["width"])
def _prepare_ranked_logits(
    values, row_max, temperatures, top_ps, top_ks, scaled,
    width, block_size: tl.constexpr, compact_nucleus: tl.constexpr,
    invalid_distribution: tl.constexpr,
):
    row = tl.program_id(0)
    rank = tl.program_id(1) * block_size + tl.arange(0, block_size)
    temperature = tl.load(temperatures + row).to(tl.float32)
    greedy = temperature <= 1e-10
    temperature = tl.where(greedy, 1.0, temperature)
    maximum = tl.load(row_max + row).to(tl.float32)
    allowed = rank < width
    if top_ks is not None:
        k = tl.load(top_ks + row)
        allowed &= (k <= 0) | (rank < k)
    logits = tl.load(values + row * width + rank, allowed, other=-float("inf")).to(tl.float32)
    # Center before dividing so even large finite logits stay safe at low T.
    logits = tl.div_rn(logits * 0.5 - maximum * 0.5, temperature * 0.5)
    row_valid = (tl.abs(maximum) < float("inf")) & (temperature < float("inf"))
    if top_ps is not None:
        p = tl.load(top_ps + row)
        row_valid &= (p > 0) & (p <= 1)
    tl.device_assert(greedy | row_valid, invalid_distribution)
    if compact_nucleus:
        weights = tl.exp(logits)
        probs = tl.div_rn(weights, tl.sum(weights, axis=0))
        cumulative = tl.cumsum(probs)
        previous = tl.gather(cumulative, tl.maximum(rank - 1, 0), axis=0)
        # Keep exactly the ranked prefix, including the first token after equality.
        logits = tl.where((rank > 0) & (p < 1.0) & (previous > p), -float("inf"), logits)
    tl.store(scaled + row * width + rank, logits, rank < width)


@triton.jit(debug=True)
def _map_sampled_tokens(
    samples, token_ids, temperatures, greedy_tokens, output, rows, width,
    block_size: tl.constexpr,
):
    row = tl.program_id(0) * block_size + tl.arange(0, block_size)
    sample = tl.load(samples + row, row < rows, other=0)
    valid = (sample >= 0) & (sample < width)
    tl.device_assert((row >= rows) | valid, "FlashInfer returned an out-of-range sample")
    if token_ids is not None:
        sample = tl.load(token_ids + row * width + sample, (row < rows) & valid, other=0)
    greedy = tl.load(temperatures + row, row < rows, other=1.0) <= 1e-10
    greedy_token = tl.load(greedy_tokens + row, row < rows, other=0)
    tl.store(output + row, tl.where(greedy, greedy_token, sample), row < rows)


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    def apply_penalties(
        self,
        logits: torch.Tensor,
        *,
        presence_penalties: list[float],
        repetition_penalties: list[float],
        presence_token_ids: list[torch.Tensor | None],
        repetition_token_ids: list[torch.Tensor | None],
    ) -> torch.Tensor:
        batch_size = int(logits.shape[0])
        inputs = (
            presence_penalties,
            repetition_penalties,
            presence_token_ids,
            repetition_token_ids,
        )
        if any(len(values) != batch_size for values in inputs):
            raise ValueError(
                "Sampling penalties must provide one value/token set per logits row."
            )
        if not any(
            presence_penalty != 0.0 or repetition_penalty != 1.0
            for presence_penalty, repetition_penalty in zip(
                presence_penalties,
                repetition_penalties,
            )
        ):
            return logits

        penalized_logits = logits.to(dtype=torch.float32, copy=True)
        for row, (
            presence_penalty,
            repetition_penalty,
            completion_ids,
            prompt_and_completion_ids,
        ) in enumerate(
            zip(
                presence_penalties,
                repetition_penalties,
                presence_token_ids,
                repetition_token_ids,
            )
        ):
            row_logits = penalized_logits[row]
            if repetition_penalty != 1.0 and prompt_and_completion_ids is not None:
                repeated_logits = row_logits[prompt_and_completion_ids]
                repeated_logits = torch.where(
                    repeated_logits > 0,
                    repeated_logits / repetition_penalty,
                    repeated_logits * repetition_penalty,
                )
                row_logits[prompt_and_completion_ids] = repeated_logits
            if presence_penalty != 0.0 and completion_ids is not None:
                row_logits[completion_ids] -= presence_penalty
        return penalized_logits

    def _sample_flashinfer(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor,
        top_ks: torch.Tensor | None,
        *,
        all_unfiltered: bool,
        max_top_k: int | None,
        top_k,
        sample,
        fuse_preparation: bool,
    ) -> torch.Tensor:
        vocab_size = logits.size(1)
        candidate_count = max_top_k
        if candidate_count is None and not all_unfiltered:
            # FlashInfer's exact radix selector takes a host scalar. The serving
            # caller already supplies this bound for top-k-only batches.
            candidate_count = vocab_size
            if top_ks is not None:
                host_ks = top_ks.tolist()
                if all(k <= 0 or k >= vocab_size for k in host_ks):
                    top_ks = None
                elif all(k > 0 for k in host_ks):
                    candidate_count = min(max(host_ks), vocab_size)

        logits = logits.contiguous()
        row_max, greedy_tokens = logits.max(dim=1)
        if all_unfiltered:
            values = logits
            token_ids = None
            top_ks = None
        elif candidate_count < vocab_size:
            values, token_ids = top_k(logits, candidate_count, sorted=True, deterministic=True, tie_break=1)
        else:
            values, token_ids = torch.sort(logits, dim=-1, descending=True, stable=True)
        batch_size, width = values.shape
        filter_p = not all_unfiltered and max_top_k is None
        block_size = min(triton.next_power_of_2(width), _NUCLEUS_TILE_SIZE)
        compact_nucleus = fuse_preparation and filter_p and width <= block_size
        if fuse_preparation:
            temperatures = temperatures.contiguous()
            scaled = torch.empty(values.shape, device=values.device, dtype=torch.float32)
            _prepare_ranked_logits[(batch_size, triton.cdiv(width, block_size))](
                values, row_max, temperatures,
                top_ps.contiguous() if filter_p else None,
                top_ks.contiguous() if top_ks is not None else None, scaled,
                width, block_size, compact_nucleus, _INVALID_DISTRIBUTION, enable_fp_fusion=False,
            )
        else:
            # FlashInfer sampling supports SM75, below Triton's NVIDIA minimum.
            greedy = temperatures <= 1e-10
            safe_temperatures = torch.where(greedy, 1.0, temperatures).float()
            valid = torch.isfinite(row_max) & torch.isfinite(safe_temperatures)
            if filter_p:
                valid &= (top_ps > 0) & (top_ps <= 1)
            torch._assert_async((greedy | valid).all(), _INVALID_DISTRIBUTION)
            scaled = (values.float() * 0.5 - row_max.float()[:, None] * 0.5) / (safe_temperatures[:, None] * 0.5)
            if top_ks is not None:
                positions = torch.arange(width, device=logits.device)
                scaled.masked_fill_((top_ks[:, None] > 0) & (positions >= top_ks[:, None]), -torch.inf)
        if filter_p and not compact_nucleus:
            cumulative = torch.softmax(scaled, dim=-1).cumsum(dim=-1)
            p = top_ps[:, None]
            scaled[:, 1:].masked_fill_((p < 1.0) & (cumulative[:, :-1] > p), -torch.inf)
        sampled = sample(scaled.contiguous())
        if not fuse_preparation:
            tokens = sampled.long()
            if token_ids is not None:
                tokens = token_ids.gather(1, tokens[:, None]).squeeze(1)
            return torch.where(greedy, greedy_tokens, tokens)
        output = torch.empty_like(greedy_tokens)
        _map_sampled_tokens[(triton.cdiv(batch_size, 128),)](
            sampled, token_ids, temperatures, greedy_tokens, output, batch_size, width, 128,
        )
        return output

    def _sample(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor,
        top_ks: torch.Tensor,
        *,
        all_unfiltered: bool = False,
        max_top_k: int | None = None,
    ):
        logits = logits.float()
        greedy_mask = temperatures <= 1e-10
        safe_temperatures = torch.where(greedy_mask, torch.ones_like(temperatures), temperatures)
        sampled_logits = (logits - logits.amax(dim=1, keepdim=True)) / safe_temperatures[:, None]

        if all_unfiltered:
            # The host already owns these sampling parameters; do not read a
            # device tensor to select this path. No sort/cumsum is necessary.
            probs = torch.softmax(sampled_logits, dim=-1)
            sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
            return torch.where(greedy_mask, logits.argmax(dim=-1), sample_tokens)

        if max_top_k is not None:
            # Host-selected top-k-only batch; retain per-row truncation.
            # Use the low word for ascending token-ID tie breaks while retaining
            # bounded top-k selection on backends without the FlashInfer kernel.
            bits = (sampled_logits + 0.).contiguous().view(torch.int32)
            ordered = torch.where(bits < 0, bits ^ 0x7fffffff, bits).long()
            ids = torch.arange(logits.size(1), device=logits.device)
            keys = (ordered << 32) | (0xffffffff - ids)
            indices = keys.topk(max_top_k, dim=-1).indices
            values = sampled_logits.gather(1, indices)
            positions = torch.arange(max_top_k, device=logits.device)
            limits = torch.where(greedy_mask, max_top_k, top_ks)
            values = values.masked_fill(positions[None, :] >= limits[:, None], -torch.inf)
            probs = torch.softmax(values, dim=-1)
            chosen = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(-1)
            tokens = indices.gather(1, chosen[:, None]).squeeze(1)
            return torch.where(greedy_mask, logits.argmax(-1), tokens)

        sorted_logits, sorted_indices = torch.sort(sampled_logits, dim=-1, descending=True, stable=True)
        vocab_size = sorted_logits.shape[-1]
        top_k_limits = torch.where(
            top_ks <= 0,
            torch.full_like(top_ks, vocab_size),
            top_ks.clamp(max=vocab_size),
        )
        top_k_positions = torch.arange(vocab_size, device=logits.device).unsqueeze(0)
        top_k_mask = top_k_positions >= top_k_limits.unsqueeze(1)
        # Nucleus mass is conditional on the candidates surviving top-k.
        sorted_logits = sorted_logits.masked_fill(top_k_mask, -torch.inf)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        top_p_mask = cumulative_probs > top_ps.unsqueeze(dim=1)
        top_p_mask[:, 1:] = top_p_mask[:, :-1].clone()
        top_p_mask[:, 0] = False
        remove_mask = top_p_mask | top_k_mask
        sampled_logits = sorted_logits.masked_fill(remove_mask, -torch.inf)

        probs = torch.softmax(sampled_logits, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        sample_tokens = sorted_indices.gather(1, sample_tokens.unsqueeze(1)).squeeze(1)
        greedy_tokens = logits.argmax(dim=-1)
        return torch.where(greedy_mask, greedy_tokens, sample_tokens)

    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor | None,
        top_ps: torch.Tensor | None = None,
        top_ks: torch.Tensor | None = None,
        all_greedy: bool = False,
        all_unfiltered: bool = False,
        max_top_k: int | None = None,
    ):
        if all_greedy:
            return logits.argmax(dim=-1)
        if temperatures is None:
            raise ValueError("temperatures must be provided when all_greedy=False")
        if top_ps is None:
            raise ValueError("top_ps must be provided when all_greedy=False")
        if (
            logits.is_cuda
            and torch.version.cuda is not None
            and logits.dtype in _SAMPLING_DTYPES
            and temperatures.dtype in _SAMPLING_DTYPES
            and top_ps.dtype in _SAMPLING_DTYPES
            and logits.numel() > 0
        ):
            if logits.ndim != 2:
                raise ValueError("Sampling requires logits of shape [batch, vocab]")
            for name, param in (("temperatures", temperatures), ("top_ps", top_ps), ("top_ks", top_ks)):
                if param is not None and (param.shape != logits.shape[:1] or param.device != logits.device):
                    raise ValueError(f"{name} must provide one value per row on {logits.device}")
            if max_top_k is not None and not 0 < max_top_k <= logits.size(1):
                raise ValueError("max_top_k must be between 1 and the vocabulary size")
            if top_ks is not None and top_ks.dtype not in (torch.int32, torch.int64):
                raise TypeError("top_ks must contain int32 or int64 values")
            capability = sampling_compute_capability(logits.device)
            if capability >= (7, 5):
                with torch.cuda.device(logits.device):
                    if not torch.cuda.is_current_stream_capturing():
                        provider = resolve_flashinfer_sampling()
                        if provider is not None:
                            top_k, sample = provider
                            return self._sample_flashinfer(
                                logits, temperatures, top_ps, top_ks,
                                all_unfiltered=all_unfiltered, max_top_k=max_top_k,
                                top_k=top_k, sample=sample,
                                fuse_preparation=capability >= (8, 0),
                            )
        if top_ks is None:
            top_ks = torch.zeros_like(temperatures, dtype=torch.int64)
        return self._sample(logits, temperatures, top_ps, top_ks, all_unfiltered=all_unfiltered, max_top_k=max_top_k)
