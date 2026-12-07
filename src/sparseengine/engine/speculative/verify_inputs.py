"""Populate the target model inputs for a static verify graph bucket."""
from __future__ import annotations

from sparseengine.engine.speculative.protocol import GpuSpeculativeProposal


def pack_verify_inputs(seqs, drafts, width, input_ids, positions, host_input_ids, host_positions):
    if isinstance(drafts, GpuSpeculativeProposal):
        from sparseengine.kernels.triton.speculative.verify_inputs import pack_verify_inputs_from_gpu

        pack_verify_inputs_from_gpu(drafts, input_ids, positions)
        return

    tokens = host_input_ids.numpy().reshape(-1, width)
    pos = host_positions.numpy().reshape(-1, width)
    for row, (seq, row_drafts) in enumerate(zip(seqs, drafts, strict=True)):
        count = min(len(row_drafts), width - 1)
        anchor = int(seq.decode_input_token)
        start = int(seq.decode_input_position)
        tokens[row, 0] = anchor
        tokens[row, 1:1 + count] = row_drafts[:count]
        tokens[row, 1 + count:] = anchor
        pos[row] = range(start, start + width)
    tokens[len(seqs):] = tokens[0]
    pos[len(seqs):] = pos[0]
    non_blocking = host_input_ids.is_pinned()
    input_ids.copy_(host_input_ids, non_blocking=non_blocking)
    positions.copy_(host_positions, non_blocking=non_blocking)
