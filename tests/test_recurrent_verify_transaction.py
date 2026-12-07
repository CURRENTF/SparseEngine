"""Compare GDN verify and partial replay to independent single-token CUDA decode."""
from types import SimpleNamespace

import pytest
import torch

from sparseengine.engine.recurrent_state_manager import (
    RecurrentStateManager,
    RecurrentStateSpec,
    RecurrentTensorSpec,
)
from sparseengine.models.qwen3_5 import Qwen35LinearAttention
from sparseengine.operators.gated_delta_rule import GatedDeltaRuleProvider, PreparedGatedDeltaRuleOp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GDN kernels")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_verify_and_mixed_retention_match_token_by_token_decode(state_dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(137)
    batch, width, hv, hk, dim = 3, 5, 4, 2, 128
    conv_dim = (2 * hk + hv) * dim

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16) * .25

    op = PreparedGatedDeltaRuleOp(None, GatedDeltaRuleProvider())
    layer_indices = (1, 3)
    layers = [None] * (layer_indices[-1] + 1)
    for idx in layer_indices:
        layers[idx] = SimpleNamespace(linear_attn=SimpleNamespace(
            conv_dim=conv_dim, tp_key_dim=hk * dim, tp_value_dim=hv * dim, num_k_heads=hk,
            head_k_dim=dim, num_v_heads=hv, head_v_dim=dim, conv_kernel_dim=4,
            conv1d=SimpleNamespace(weight=rand(conv_dim, 4), bias=None), activation="silu",
            gated_delta_rule_op=op, dt_bias=rand(hv).float(), A_log=rand(hv).float(),
        ))

    manager = RecurrentStateManager(
        SimpleNamespace(
            runtime_layout=SimpleNamespace(linear_attention_layer_indices=layer_indices),
            max_num_seqs_in_gpu=batch,
        ),
        SimpleNamespace(world_rank=0, world_size=1, attn_tp_rank=0, attn_tp_size=1,
                        moe_ep_rank=0, moe_ep_size=1),
        device=device,
        state_spec=RecurrentStateSpec("test GDN", (
            RecurrentTensorSpec("conv_state", (conv_dim, 3), torch.bfloat16),
            RecurrentTensorSpec("recurrent_state", (hv, dim, dim), state_dtype),
        )),
    )
    for tensor in manager.all_layer_buffers.values():
        tensor.normal_(std=.25)
    for seq_id in range(batch):
        manager._allocate_row(seq_id)
    seqs = [SimpleNamespace(seq_id=i) for i in (2, 0, 1)]
    rows = torch.tensor([s.seq_id for s in seqs], device=device, dtype=torch.int32)
    # An actual verify bucket may be narrower than the shared staging capacity.
    manager.init_verify_buffers(layers, batch + 1, width + 3)
    before = {name: buf.clone() for name, buf in manager.all_layer_buffers.items()}
    expected = {name: buf.clone() for name, buf in before.items()}
    keeps = [1, 3, width]
    layer_inputs = {}
    layer_outputs = {}
    for local, idx in enumerate(layer_indices):
        layer = layers[idx].linear_attn
        current = {name: buf[local].clone() for name, buf in before.items()}
        ar = SimpleNamespace(get_decode_layer_state=lambda *args, **kwargs: (current, rows))
        raw, z, b, a = (
            rand(batch + 1, width, *shape) for shape in ((conv_dim,), (hv, dim), (hv,), (hv,))
        )
        layer_inputs[idx] = (raw, z, b, a)
        ctx = SimpleNamespace(now_layer_idx=idx, seqs=seqs, verify_width=width)
        outputs = []
        for t in range(width):
            args = [val[:batch, t] for val in layer_inputs[idx]]
            out, _ = Qwen35LinearAttention._decode_gdn(layer, *args, ctx, ar)
            outputs.append(out.reshape(batch, hv, dim))
            for seq_idx, keep in enumerate(keeps):
                if t + 1 == keep:
                    row = seqs[seq_idx].seq_id
                    for name, buf in expected.items():
                        buf[local, row].copy_(current[name][row])
        layer_outputs[idx] = torch.stack(outputs, dim=1)

    for commit in (False, True):
        manager.begin_verify(seqs, verify_width=width, graph_batch_size=batch + 1, device=device)
        for idx in layer_indices:
            ctx = SimpleNamespace(now_layer_idx=idx, seqs=seqs, verify_width=width)
            args = [val.flatten(0, 1) for val in layer_inputs[idx]]
            actual, _ = Qwen35LinearAttention._verify_gdn(layers[idx].linear_attn, *args, ctx, manager)
            torch.testing.assert_close(
                actual.reshape(batch + 1, width, hv, dim)[:batch], layer_outputs[idx], rtol=1e-3, atol=1e-3,
            )
        for name, buf in manager.all_layer_buffers.items():
            assert torch.equal(buf, before[name])

        if commit:
            counts = torch.tensor(keeps, dtype=torch.int32, device=device) if state_dtype == torch.bfloat16 else keeps
            manager.commit_verify(seqs, counts)
            for name, buf in manager.all_layer_buffers.items():
                torch.testing.assert_close(buf, expected[name], rtol=1e-4, atol=1e-4)
        else:
            manager.rollback_verify()
            for name, buf in manager.all_layer_buffers.items():
                assert torch.equal(buf, before[name])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GDN kernels")
@torch.inference_mode()
def test_mixed_radix_boundary_snapshot_matches_exact_single_token_stop():
    from sparseengine.engine.prefix_cache import RadixPrefixIndex
    from sparseengine.engine.prefix_cache_coordinator import PrefixCacheCoordinator
    from sparseengine.engine.runtime_state import RuntimeState
    from sparseengine.engine.sequence import Sequence

    torch.manual_seed(964)
    device = torch.device("cuda:0")
    heads, key_heads, dim, block, width = 4, 2, 128, 64, 5
    conv_dim = (2 * key_heads + heads) * dim
    dtype = torch.bfloat16

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=dtype) * .125

    layers = [
        SimpleNamespace(linear_attn=SimpleNamespace(
            conv_dim=conv_dim, tp_key_dim=key_heads * dim, tp_value_dim=heads * dim,
            num_k_heads=key_heads, num_v_heads=heads, head_k_dim=dim, head_v_dim=dim,
            conv_kernel_dim=4,
            conv1d=SimpleNamespace(weight=rand(conv_dim, 4), bias=None), activation="silu",
            gated_delta_rule_op=PreparedGatedDeltaRuleOp(None, GatedDeltaRuleProvider()),
            dt_bias=rand(heads).float(), A_log=rand(heads).float(),
        ))
        for _ in range(2)
    ]
    config = SimpleNamespace(
        max_num_seqs_in_gpu=2, prefix_cache_block_size=block,
        runtime_layout=SimpleNamespace(linear_attention_layer_indices=(0, 1)),
    )
    recurrent = RecurrentStateManager(
        config,
        SimpleNamespace(world_rank=0, world_size=1, attn_tp_rank=0, attn_tp_size=1, moe_ep_rank=0, moe_ep_size=1),
        device=device,
        state_spec=RecurrentStateSpec("boundary GDN", (
            RecurrentTensorSpec("conv_state", (conv_dim, 3), dtype),
            RecurrentTensorSpec("recurrent_state", (heads, dim, dim), dtype),
        )),
    )
    for storage in recurrent.all_layer_buffers.values():
        storage.copy_(rand(*storage.shape))
    crossing = Sequence(list(range(block - 2)))
    crossing.append_token(81)
    uninterrupted = Sequence([111, 112, 113])
    uninterrupted.append_token(114)
    seqs = [crossing, uninterrupted]
    rows = [recurrent._allocate_row(seq.seq_id) for seq in seqs]
    gpu_rows = torch.tensor(rows, dtype=torch.int32, device=device)
    recurrent.init_verify_buffers(layers, 2, width)
    recurrent.begin_verify(seqs, verify_width=width, graph_batch_size=2, device=device)
    boundary, final = {}, {}
    for idx, layer in enumerate(layers):
        layer = layer.linear_attn
        buf = recurrent.layer_buffers[idx]
        current = {name: tensor.clone() for name, tensor in buf.items()}
        ar = SimpleNamespace(get_decode_layer_state=lambda *args, **kwargs: (current, gpu_rows))
        inputs = [rand(2, width, *shape) for shape in ((conv_dim,), (heads, dim), (heads,), (heads,))]
        ctx = SimpleNamespace(now_layer_idx=idx, seqs=seqs, verify_width=width)
        for pos in range(width):
            Qwen35LinearAttention._decode_gdn(layer, *(x[:, pos] for x in inputs), ctx, ar)
            if pos == 1:
                boundary[idx] = {name: tensor[rows[0]].clone() for name, tensor in current.items()}
        final[idx] = {name: tensor.clone() for name, tensor in current.items()}
        Qwen35LinearAttention._verify_gdn(layer, *(x.flatten(0, 1) for x in inputs), ctx, recurrent)

    cache = SimpleNamespace(
        commit_verify_step=lambda *args: None,
        build_prefix_kv_payload=lambda seq, start, end: (seq.seq_id, start, end),
        prefix_kv_payload_nbytes=lambda payload: 1,
        mark_materialized_prefix_kv_payload=lambda seq, payload: None,
        on_forward_end=lambda *args: None,
    )
    coordinator = object.__new__(PrefixCacheCoordinator)
    coordinator.cache_manager, coordinator.recurrent_state_manager = cache, recurrent
    coordinator.prefix_cache_block_size = block
    coordinator.prefix_cache = RadixPrefixIndex(block_size=block, fingerprint=b"gdn-boundary")
    coordinator.max_recurrent_bytes = 2 * recurrent.prefix_recurrent_snapshot_nbytes()
    coordinator.pending_block_ids, coordinator.capacity_limited_seq_ids = set(), set()
    coordinator.pending_duplicate_refs, coordinator._prefix_offload_step_h2d_operations = {}, {}
    coordinator.pending_recurrent_bytes, coordinator.skipped_capacity_blocks = 0, 0
    coordinator._init_prefix_cache_runtime()
    coordinator._record_tokens(crossing, crossing.token_ids[:-1])
    coordinator._record_tokens(uninterrupted, uninterrupted.token_ids[:-1])

    runtime = RuntimeState(config, cache, recurrent, coordinator)
    runtime._verify_batch = ([seq.seq_id for seq in seqs], width)
    runtime.commit_verify_step(seqs, [width, width], [[81, 82, 83, 84, 85], [114, 115, 116, 117, 118]])

    assert len(coordinator.prefix_cache.blocks) == 1
    payload = next(iter(coordinator.prefix_cache.blocks.values())).payload
    assert payload.kv_payload == (crossing.seq_id, 0, block)
    assert payload.recurrent_payload.token_count == block
    for idx in range(len(layers)):
        for name, expected in boundary[idx].items():
            torch.testing.assert_close(payload.recurrent_payload.layer_states[idx][name], expected, rtol=0, atol=0)
        for name, expected in final[idx].items():
            actual = recurrent.layer_buffers[idx][name]
            if name == "conv_state":
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            else:
                # The working BF16 state allows one representable rounding step.
                lower = torch.nextafter(expected, torch.full_like(expected, -torch.inf))
                upper = torch.nextafter(expected, torch.full_like(expected, torch.inf))
                assert torch.all((actual >= lower) & (actual <= upper))
