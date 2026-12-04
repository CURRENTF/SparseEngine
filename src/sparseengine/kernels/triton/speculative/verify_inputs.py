import triton
import triton.language as tl


@triton.jit
def _pack_verify_inputs(
    anchors, starts, drafts, counts, token_out, position_out,
    REAL_BATCH: tl.constexpr, WIDTH: tl.constexpr, DRAFT_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
):
    output_row = tl.program_id(0)
    row = tl.where(output_row < REAL_BATCH, output_row, 0)
    pos = tl.arange(0, BLOCK)
    anchor = tl.load(anchors + row)
    start = tl.load(starts + row)
    count = tl.load(counts + row)
    use_draft = (pos > 0) & (pos <= count) & (pos < WIDTH)
    token = tl.load(drafts + row * DRAFT_STRIDE + pos - 1, mask=use_draft, other=0)
    output = output_row * WIDTH + pos
    tl.store(token_out + output, tl.where(use_draft, token, anchor), mask=pos < WIDTH)
    tl.store(position_out + output, start + pos, mask=pos < WIDTH)


def pack_verify_inputs_from_gpu(proposal, input_ids, positions):
    width = proposal.verify_width
    _pack_verify_inputs[(input_ids.numel() // width,)](
        proposal.anchors_gpu, proposal.positions_gpu, proposal.draft_tokens_gpu,
        proposal.draft_counts_gpu, input_ids, positions, len(proposal), width,
        proposal.draft_tokens_gpu.stride(0), triton.next_power_of_2(width), num_warps=1,
    )
