# Adapted from SGLang (python/sglang/srt/speculative/sharded_verify.py, Apache-2.0).
# Adapted from SGLang (python/sglang/kernels/ops/speculative/dspark/markov_sample.py, Apache-2.0).
"""Vocabulary-parallel token selection for speculative decoding."""
import torch
import triton
import triton.language as tl


# key of (-inf, token id 0xFFFFFFFF): below every real column's key
_KEY_FLOOR = -2139095041 << 32


@triton.jit
def _shard_key_kernel(
    logits_ptr,
    stride_row,
    keys_ptr,
    start,
    valid,
    vocab_size,
    span,
    temperatures, noise_offset, noise_key, step,
    SAMPLE: tl.constexpr, KEY_FLOOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # program (row, part): columns [part * span, (part + 1) * span) of the row's shard
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    lo = part * span
    hi = tl.minimum(lo + span, valid)
    best = tl.full([BLOCK], KEY_FLOOR, tl.int64)
    for off in range(lo, hi, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        gid = start + cols
        mask = (cols < hi) & (gid < vocab_size)
        x = tl.load(
            logits_ptr + row * stride_row + cols, mask=mask, other=float("-inf")
        )
        x = x.to(tl.float32)
        if SAMPLE:
            temperature = tl.load(temperatures + row)
            if temperature > 0:
                offset = tl.load(noise_offset)
                word, _, _, _ = tl.philox(noise_key, gid.to(tl.uint32), row.to(tl.uint32),
                                          tl.cast(step, tl.uint32), offset.to(tl.uint32), 10)
                u = tl.minimum((word.to(tl.float32) + 0.5) * 2.3283064365386963e-10,
                               0.9999999403953552)
                x = x / temperature - tl.log(-tl.log(u))
        # NaN never wins, as after sanitize_nan_logits; -0.0 ties +0.0 as in torch.argmax
        x = tl.where(x == x, x, float("-inf")) + 0.0
        bits = x.to(tl.int32, bitcast=True)
        # monotone in x as a signed int32; the low word prefers the smaller token id
        ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
        key = (ordered << 32) | (4294967295 - gid.to(tl.int64))
        key = tl.where(mask, key, KEY_FLOOR)
        best = tl.maximum(best, key)
    tl.store(keys_ptr + row * tl.num_programs(1) + part, tl.max(best, axis=0))


def shard_keys(logits, start, temperatures=None, noise=None, step=0):
    rows, width = logits.shape
    parts = triton.cdiv(width, 2048)
    keys = torch.empty((rows, parts), device=logits.device, dtype=torch.int64)
    _shard_key_kernel[(rows, parts)](
        logits, logits.stride(0), keys, start, width, start + width, 2048,
        temperatures, noise.offset if noise else None, noise.key if noise else 0, step,
        SAMPLE=noise is not None, KEY_FLOOR=_KEY_FLOOR, BLOCK=2048, num_warps=8,
    )
    return keys.amax(dim=1)


def gather_shards(local, group):
    gathered = local.new_empty((group.size, *local.shape))
    group.all_gather_into_tensor(gathered.view(-1), local.contiguous().view(-1))
    return gathered


def keys_to_tokens(gathered):
    return 0xFFFFFFFF - (gathered.amax(dim=0) & 0xFFFFFFFF)


def sharded_argmax(logits, start, group, temperatures=None, noise=None, step=0):
    if group.size == 1 and noise is None:
        return logits.argmax(dim=-1)
    flat = logits.reshape(-1, logits.shape[-1])
    keys = shard_keys(flat, start, temperatures, noise, step)
    return keys_to_tokens(gather_shards(keys, group)).reshape(logits.shape[:-1])


def candidate_topk(logits, k, start, group):
    """Exchange only K values and global token IDs per shard and position."""
    from flashinfer import top_k

    flat = logits.reshape(-1, logits.shape[-1]).contiguous()
    local_k = min(k, flat.size(1))
    values, ids = top_k(flat, local_k, sorted=True, deterministic=True, tie_break=1)
    ids = ids + start
    if group is not None and group.size > 1:
        packed = torch.stack((values.float().view(torch.int32), ids.int()), dim=-1)
        gathered = gather_shards(packed, group).transpose(0, 1).reshape(flat.size(0), -1, 2)
        scores = gathered[..., 0].contiguous().view(torch.float32)
        # Rank-major gather and unstable topk can pick a different tied token
        # when the same vocabulary is partitioned over a different TP count.
        by_id = gathered[..., 1].argsort(dim=-1)
        scores = scores.gather(1, by_id)
        values, order = scores.sort(dim=-1, descending=True, stable=True)
        count = min(k, scores.size(1))
        values = values[:, :count]
        ids = gathered[..., 1].gather(1, by_id.gather(1, order[:, :count])).long()
    shape = (*logits.shape[:-1], values.size(-1))
    return values.to(logits.dtype).reshape(shape), ids.reshape(shape)
