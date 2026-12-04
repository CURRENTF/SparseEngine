"""Compare GDN verify and partial replay to independent single-token CUDA decode."""
from types import SimpleNamespace

import pytest
import torch

from sparseengine.engine.recurrent_state_manager import RecurrentStateManager
from sparseengine.models.qwen3_5 import Qwen35LinearAttention
from sparseengine.operators.gated_delta_rule import GatedDeltaRuleProvider, PreparedGatedDeltaRuleOp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GDN kernels")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_verify_and_mixed_retention_match_token_by_token_decode(dtype):
    device = torch.device("cuda")
    torch.manual_seed(137)
    batch, width, hv, hk, dim = 3, 5, 4, 2, 128
    conv_dim = (2 * hk + hv) * dim
    def rand(*shape):
        return torch.randn(shape, device=device, dtype=dtype) * .25

    op = object.__new__(PreparedGatedDeltaRuleOp)
    op.provider, op.spec, op._closed = GatedDeltaRuleProvider(), None, False
    layer = SimpleNamespace(
        conv_dim=conv_dim, tp_key_dim=hk * dim, tp_value_dim=hv * dim, num_k_heads=hk,
        head_k_dim=dim, num_v_heads=hv, head_v_dim=dim, conv_kernel_dim=4,
        conv1d=SimpleNamespace(weight=rand(conv_dim, 4), bias=None), activation="silu",
        gated_delta_rule_op=op, dt_bias=rand(hv).float(), A_log=rand(hv).float(),
    )
    seqs = [SimpleNamespace(seq_id=i) for i in [2, 0, 1]]
    rows = torch.tensor([s.seq_id for s in seqs], device=device, dtype=torch.int32)
    manager = object.__new__(RecurrentStateManager)
    manager.device, manager.scratch_row = device, batch
    manager.pending_prefix_payloads = {}
    manager.seq_id_to_row = {s.seq_id: s.seq_id for s in seqs}
    buffers = dict(conv_state=rand(batch + 1, conv_dim, 3), recurrent_state=rand(batch + 1, hv, dim, dim).float())
    manager.layer_buffers = {0: buffers}
    manager.init_verify_buffers([SimpleNamespace(linear_attn=layer)], batch + 1, width)
    current = {k: v.clone() for k, v in buffers.items()}
    ar = SimpleNamespace(get_decode_layer_state=lambda *args, **kwargs: (current, rows))
    raw, z, b, a = (rand(batch + 1, width, *shape) for shape in [(conv_dim,), (hv, dim), (hv,), (hv,)])
    ctx = SimpleNamespace(now_layer_idx=0, seqs=seqs, verify_width=width)
    keeps = [1, 3, width]
    expected = {k: v.clone() for k, v in buffers.items()}
    outputs = []
    for t in range(width):
        args = [val[:batch, t] for val in (raw, z, b, a)]
        out, _ = Qwen35LinearAttention._decode_gdn(layer, *args, ctx, ar)
        outputs.append(out.reshape(batch, hv, dim))
        for i, keep in enumerate(keeps):
            if t + 1 == keep:
                for k, v in expected.items():
                    v[rows[i]].copy_(current[k][rows[i]])
    before = {k: v.clone() for k, v in buffers.items()}
    for commit in (False, True):
        manager.begin_verify(seqs, verify_width=width, graph_batch_size=batch + 1, device=device)
        args = [val.flatten(0, 1) for val in (raw, z, b, a)]
        actual, _ = Qwen35LinearAttention._verify_gdn(layer, *args, ctx, manager)
        assert all(torch.equal(v, before[k]) for k, v in buffers.items())
        tol = 1e-3 if dtype is torch.bfloat16 else 1e-5
        torch.testing.assert_close(actual.reshape(batch + 1, width, hv, dim)[:batch],
                                   torch.stack(outputs, dim=1), rtol=tol, atol=tol)
        if commit:
            manager.commit_verify(seqs, keeps)
            for k, v in buffers.items():
                torch.testing.assert_close(v, expected[k], rtol=1e-4, atol=1e-4)
        else:
            manager.rollback_verify()
            assert all(torch.equal(v, before[k]) for k, v in buffers.items())
