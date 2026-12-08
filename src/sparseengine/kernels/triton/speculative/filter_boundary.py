"""Rank-count correction at FlashInfer top-k and nucleus probability thresholds."""
import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_tiles(probs, renorm, summary, vocab: tl.constexpr, tiles: tl.constexpr, block: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    ids = tile * block + tl.arange(0, block)
    index = row * vocab + ids
    value = tl.load(probs + index, ids < vocab, 0.)
    kept = tl.load(renorm + index, ids < vocab, 0.) > 0
    base = row * 3 * tiles + tile
    tl.store(summary + base, tl.min(tl.where(kept, value, float('inf')), 0))
    tl.store(summary + base + tiles, tl.max(tl.where(kept, 0., value), 0))
    tl.store(summary + base + 2 * tiles, tl.sum(tl.where(kept, value, 0.), 0))


@triton.jit
def _count_ties(probs, summary, limits, counts, vocab: tl.constexpr, tiles: tl.constexpr,
                nucleus: tl.constexpr, block: tl.constexpr, reduce_block: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    t = tl.arange(0, reduce_block)
    base = summary + row * 3 * tiles + t
    cutoff = tl.min(tl.load(base, t < tiles, float('inf')), 0)
    if nucleus:
        next_prob = tl.max(tl.load(base + tiles, t < tiles, 0.), 0)
        mass = tl.sum(tl.load(base + 2 * tiles, t < tiles, 0.), 0)
        limit = tl.load(limits + row)
        # The ranked sampler includes the token after an exact cumulative equality.
        cutoff = tl.where((mass <= limit) & (next_prob > 0), next_prob, cutoff)
        cutoff = tl.where(limit >= 1., 0., cutoff)
    ids = tile * block + tl.arange(0, block)
    values = tl.load(probs + row * vocab + ids, ids < vocab, 0.)
    above = values > cutoff
    tied = (values == cutoff) & (ids < vocab)
    dst = counts + row * 4 * tiles + tile
    tl.store(dst, cutoff)
    tl.store(dst + tiles, tl.sum(above.to(tl.int32), 0))
    tl.store(dst + 2 * tiles, tl.sum(tied.to(tl.int32), 0))
    tl.store(dst + 3 * tiles, tl.sum(tl.where(above, values, 0.), 0))


@triton.jit
def _exact_renorm(probs, counts, limits, out, vocab: tl.constexpr, tiles: tl.constexpr,
                  nucleus: tl.constexpr, block: tl.constexpr, reduce_block: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    t = tl.arange(0, reduce_block)
    base = counts + row * 4 * tiles
    cutoff = tl.load(base)
    ties = tl.load(base + 2 * tiles + t, t < tiles, 0.).to(tl.int32)
    mass_above = tl.sum(tl.load(base + 3 * tiles + t, t < tiles, 0.), 0)
    limit = tl.load(limits + row)
    if nucleus:
        # Using FP64 for this scalar division avoids rounding a near-integer
        # quotient upward and admitting a token outside the requested prefix.
        n = tl.floor((limit.to(tl.float64) - mass_above.to(tl.float64))
                     / tl.maximum(cutoff, 1.e-38).to(tl.float64)) + 1
        n = tl.minimum(tl.maximum(n, 0.), tl.sum(ties, 0)).to(tl.int32)
    else:
        above = tl.sum(tl.load(base + tiles + t, t < tiles, 0.), 0).to(tl.int32)
        n = tl.minimum(tl.sum(ties, 0), tl.maximum(0, limit - above))
    denom = mass_above + n * cutoff
    ids = tile * block + tl.arange(0, block)
    values = tl.load(probs + row * vocab + ids, ids < vocab, 0.)
    rank = tl.sum(tl.where(t < tile, ties, 0), 0) + tl.cumsum((values == cutoff).to(tl.int32))
    keep = (values > cutoff) | ((values == cutoff) & (rank <= n))
    tl.store(out + row * vocab + ids, tl.where(keep, values / denom, 0.), ids < vocab)


def exact_filter_boundary(probs, renorm, limits, *, nucleus):
    """Trim only boundary ties in token-ID order, without sorting the vocabulary."""
    rows, vocab = probs.shape
    block = min(1024, triton.next_power_of_2(vocab))
    tiles = triton.cdiv(vocab, block)
    reduce_block = triton.next_power_of_2(tiles)
    summary = probs.new_empty((rows, 3, tiles))
    counts = probs.new_empty((rows, 4, tiles))
    grid = (rows, tiles)
    _threshold_tiles[grid](probs, renorm, summary, vocab, tiles, block)
    _count_ties[grid](probs, summary, limits, counts, vocab, tiles, nucleus, block, reduce_block)
    # The threshold producer has finished reading the upstream output on this stream.
    _exact_renorm[grid](probs, counts, limits, renorm, vocab, tiles, nucleus, block, reduce_block)
    return renorm
