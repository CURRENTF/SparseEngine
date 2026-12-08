# Adapted from SGLang (python/sglang/srt/sampling/penalties.py, Apache-2.0).
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["BATCH"])
def _apply_verify_penalties(
    logits, drafts, seen, presence, repetition, output,
    BATCH, WIDTH: tl.constexpr, VOCAB: tl.constexpr, SEEN_STRIDE: tl.constexpr,
    STRIDE_ROW: tl.constexpr, STRIDE_POS: tl.constexpr, STRIDE_TOKEN: tl.constexpr,
    DRAFT_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.program_id(1)
    token = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    in_vocab = token < VOCAB
    logits_offset = row * STRIDE_ROW + pos * STRIDE_POS + token * STRIDE_TOKEN
    values = tl.load(logits + logits_offset, mask=in_vocab, other=0).to(tl.float32)
    additive = tl.load(presence + row)
    repeat = tl.load(repetition + row)
    if additive != 0 or repeat != 1:
        prefix_seen = tl.full((BLOCK,), False, tl.int1)
        for i in tl.static_range(WIDTH - 1):
            prefix_id = tl.load(drafts + row * DRAFT_STRIDE + i, mask=i < pos, other=-1)
            prefix_seen |= token == prefix_id
        if repeat != 1:
            repeated = tl.load(seen + (BATCH + row) * SEEN_STRIDE + token, mask=in_vocab, other=False)
            scaled = tl.where(values > 0, values / repeat, values * repeat)
            values = tl.where(repeated | prefix_seen, scaled, values)
        if additive != 0:
            present = tl.load(seen + row * SEEN_STRIDE + token, mask=in_vocab, other=False)
            values -= tl.where(present | prefix_seen, additive, 0.0)
    tl.store(output + (row * WIDTH + pos) * VOCAB + token, values, mask=in_vocab)


def apply_verify_penalties(logits, drafts, seen, presence, repetition):
    """Apply penalties from pre-step history and the proposed prefix before each logit row."""
    batch, width, vocab = logits.shape
    out = torch.empty((batch, width, vocab), dtype=torch.float32, device=logits.device)
    block = 256
    _apply_verify_penalties[(batch, width, triton.cdiv(vocab, block))](
        logits, drafts, seen, presence, repetition, out, batch, width, vocab, seen.size(-1),
        *logits.stride(), drafts.stride(0), block, enable_fp_fusion=False,
    )
    return out


@triton.jit(do_not_specialize=["batch"])
def _populate_seen(metadata, seen, batch, vocab: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0)
    kind = tl.program_id(1)
    entry = (kind * batch + row) * 2
    ptr = tl.load(metadata + entry).to(tl.pointer_type(tl.int64))
    size = tl.load(metadata + entry + 1)
    for offset in range(0, size, tile):
        pos = offset + tl.arange(0, tile)
        ids = tl.load(ptr + pos, mask=pos < size, other=vocab)
        ids = tl.where((ids >= 0) & (ids < vocab), ids, vocab)
        tl.store(seen + (kind * batch + row) * (vocab + 1) + ids, True, mask=pos < size)


def populate_seen(metadata, seen):
    _, batch, stride = seen.shape
    _populate_seen[(batch, 2)](metadata, seen, batch, stride - 1, tile=256)
