# Adapted from SGLang (python/sglang/srt/speculative/dspark_components/dspark_draft.py, Apache-2.0).
# Adapted from SGLang (python/sglang/kernels/ops/speculative/dspark/blockwise_rejection.py, Apache-2.0).
"""Counter-based random draws shared across attention TP ranks and graph replays."""
import torch
import triton
import triton.language as tl


class DraftNoise:
    def __init__(self, seed, device):
        self.key = (int(seed) ^ 0x2D2A9C317E44B1F3) & 0x7FFFFFFFFFFFFFFF
        self.offset = torch.zeros(1, dtype=torch.int64, device=device)

    def uniforms(self, batch, columns):
        out = torch.empty((batch, columns), dtype=torch.float32, device=self.offset.device)
        _uniforms[(batch, triton.cdiv(columns, 128))](
            out, self.offset, self.key, columns, DRAFT=True, BLOCK=128,
        )
        return out


class RejectionNoise:
    def __init__(self, seed, device):
        self.key = (int(seed) ^ 0x5B1E3C7A9D2F4E61) & 0x7FFFFFFFFFFFFFFF
        self.counter = torch.zeros(1, dtype=torch.int64, device=device)

    def uniforms(self, batch, columns):
        out = torch.empty((batch, columns), dtype=torch.float32, device=self.counter.device)
        _uniforms[(batch, triton.cdiv(columns, 128))](
            out, self.counter, self.key, columns, DRAFT=False, BLOCK=128,
        )
        return out


@triton.jit
def _rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _murmur3_mix(h, key):
    key *= 0xCC9E2D51
    key = _rotl32(key, 15)
    key *= 0x1B873593
    h ^= key
    h = _rotl32(h, 13)
    return h * 5 + 0xE6546B64


@triton.jit
def _murmur3_uniform32(seed, pos, offset):
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    offset = offset.to(tl.uint32)
    h = (seed ^ seed).to(tl.uint32)
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, offset)
    h ^= 16
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    h ^= h >> 16
    # Both 16-bit halves convert exactly: (h + 0.5) * 2**-32 keeps the u -> 0 tail.
    hi16 = (h >> 16).to(tl.int32)
    lo16 = (h & 0xFFFF).to(tl.int32)
    return (
        hi16.to(tl.float32) * 1.52587890625e-05
        + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    )


@triton.jit(do_not_specialize=["width"])
def _uniforms(out, counter, key, width, DRAFT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    step = tl.load(counter)
    if DRAFT:
        word, _, _, _ = tl.philox(key, col.to(tl.uint32), row.to(tl.uint32),
                                  step.to(tl.uint32), (step >> 32).to(tl.uint32), 10)
        uniform = (word.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    else:
        uniform = _murmur3_uniform32(key + step * 0x632BE59BD9B4E019, row, col)
    tl.store(out + row * width + col, tl.minimum(uniform, 0.9999999403953552), mask=col < width)
