"""Catch decode output corruption from FP32 rounding, packed strides or stale graph inputs."""

import pytest
import torch
import torch.nn.functional as F

from sparseengine.operators.gate_up_swiglu import (
    GateUpSwiGLUOpSpec,
    resolve_gate_up_swiglu_provider,
)
from sparseengine.operators.qwen35_mrope import resolve_qwen35_decode_attention_ops


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _check_eager_and_replay(run, reference, inputs, updates):
    expected = reference(*inputs)
    eager = run(*inputs)
    torch.testing.assert_close(eager, expected, rtol=0.008, atol=0.002)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run(*inputs)
    graph.replay()
    torch.testing.assert_close(result, expected, rtol=0.008, atol=0.002)

    for original, update in zip(inputs, updates, strict=True):
        original.copy_(update)
    updated = reference(*inputs)
    graph.replay()
    torch.testing.assert_close(result, updated, rtol=0.008, atol=0.002)
    outputs = (result,) if isinstance(result, torch.Tensor) else result
    previous = (expected,) if isinstance(expected, torch.Tensor) else expected
    assert all(not torch.equal(out, old) for out, old in zip(outputs, previous, strict=True))


@pytest.mark.parametrize(
    ("leading_shape", "intermediate", "weight_dtype"),
    [
        ((8,), 17408, torch.float8_e4m3fn),
        ((8,), 512, torch.float8_e4m3fn),
        ((2, 4), 133, torch.bfloat16),
    ],
)
def test_gate_up_swiglu_produces_dense_output(leading_shape, intermediate, weight_dtype):
    torch.manual_seed(5)
    spec = GateUpSwiGLUOpSpec(
        hidden_size=32,
        intermediate_size=intermediate,
        tp_size=1,
        activation_dtype=torch.bfloat16,
        weight_dtype=weight_dtype,
        cuda_graph=True,
    )
    provider = resolve_gate_up_swiglu_provider(spec)
    # The projection produces the same [..., 2 * intermediate] contract
    # for BF16 and checkpoint FP8 weights. Exercise its activation boundary.
    packed = torch.randn(*leading_shape, 2 * intermediate, device="cuda", dtype=torch.bfloat16)

    def run(x):
        result = provider.run(spec, x, lambda projected: projected)
        assert result.is_contiguous()
        return result

    def reference(x):
        gate, up = x.float().chunk(2, dim=-1)
        silu = F.silu(gate).to(x.dtype).float()
        return (silu * up).to(x.dtype)

    _check_eager_and_replay(run, reference, (packed,), (torch.randn_like(packed),))


@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "head_dim", "rotary_dim", "axes", "dtype"),
    [
        (24, 4, 256, 64, 1, torch.bfloat16),
        (16, 2, 256, 64, 3, torch.bfloat16),
        (3, 1, 38, 38, 1, torch.float16),
    ],
)
def test_qk_offset_norm_and_rope_on_packed_projection(
    q_heads, kv_heads, head_dim, rotary_dim, axes, dtype,
):
    torch.manual_seed(7)
    qk_norm_rope, _ = resolve_qwen35_decode_attention_ops(dtype, cuda_graph=True)
    assert qk_norm_rope is not None
    tokens = 8
    half = rotary_dim // 2
    sections = (11, 11, 10) if axes == 3 else None
    width = (2 * q_heads + 2 * kv_heads) * head_dim
    packed = torch.randn(tokens, width, device="cuda", dtype=dtype)
    position_shape = (tokens,) if axes == 1 else (3, tokens)
    positions = torch.randint(128, position_shape, device="cuda")
    phase = torch.randn(128, 1, half, device="cuda")
    cache = torch.cat((phase.cos(), phase.sin()), dim=-1)
    weights = tuple(torch.randn(head_dim, device="cuda", dtype=dtype) for _ in range(2))
    eps = (1e-6, 1e-5)

    def split(x):
        q, k, _, _ = x.split(
            (q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim, q_heads * head_dim),
            dim=-1,
        )
        return q.view(tokens, q_heads, head_dim), k.view(tokens, kv_heads, head_dim)

    def run(x, pos):
        q, k = split(x)
        result = qk_norm_rope(q, k, *weights, *eps, cache, pos, sections)
        assert all(t.is_contiguous() for t in result)
        return result

    def reference(x, pos):
        if axes == 1:
            angles = phase[pos]
        else:
            temporal, height, width = phase[pos]
            angles = temporal.clone()
            angles[..., 1:3 * sections[1]:3] = height[..., 1:3 * sections[1]:3]
            angles[..., 2:3 * sections[2]:3] = width[..., 2:3 * sections[2]:3]
        outputs = []
        for head, weight, epsilon in zip(split(x), weights, eps, strict=True):
            values = head.float()
            rms = torch.sqrt(values.square().mean(dim=-1, keepdim=True) + epsilon)
            normalized = (values / rms * (1.0 + weight.float())).to(dtype).float()
            lo = normalized[..., :half]
            hi = normalized[..., half:rotary_dim]
            outputs.append(torch.cat((
                lo * angles.cos() - hi * angles.sin(),
                hi * angles.cos() + lo * angles.sin(),
                normalized[..., rotary_dim:],
            ), dim=-1).to(dtype))
        return tuple(outputs)

    _check_eager_and_replay(
        run, reference, (packed, positions),
        (torch.randn_like(packed), (positions + 17) % 128),
    )


def test_attention_sigmoid_gate_with_strided_logits():
    torch.manual_seed(11)
    _, apply_gate = resolve_qwen35_decode_attention_ops(torch.bfloat16, cuda_graph=True)
    assert apply_gate is not None
    output = torch.randn(8, 6145, device="cuda", dtype=torch.bfloat16)
    packed_logits = torch.randn(8, 12303, device="cuda", dtype=torch.bfloat16)

    def run(x, packed):
        return apply_gate(x, packed[:, -x.shape[-1]:])

    def reference(x, packed):
        sigmoid = packed[:, -x.shape[-1]:].float().sigmoid().to(x.dtype)
        return (x.float() * sigmoid.float()).to(x.dtype)

    _check_eager_and_replay(
        run, reference, (output, packed_logits),
        (torch.randn_like(output), torch.randn_like(packed_logits)),
    )
