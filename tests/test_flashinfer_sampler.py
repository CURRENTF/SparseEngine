import importlib.util
import subprocess
import sys

import pytest
import torch

from sparseengine.layers import sampler as sampler_module
from sparseengine.layers.sampler import Sampler


pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def cuda_sampler():
    if torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("requires NVIDIA CUDA")
    if importlib.util.find_spec("flashinfer") is None:
        pytest.skip("requires FlashInfer")
    return Sampler()


def _reference(logits, temperature, top_p, top_k):
    """Build the exact ranked prefix and probabilities independently in FP64."""
    expected = torch.zeros_like(logits, dtype=torch.float64)
    if temperature == 0:
        expected[logits.argmax()] = 1
        return expected
    width = min(top_k, logits.numel()) if top_k > 0 else logits.numel()
    ids = logits.argsort(descending=True, stable=True)[:width]
    weights = (logits[ids].double() / temperature).softmax(0)
    if top_p < 1:
        width = min(int((weights.cumsum(0) <= top_p).sum()) + 1, width)
    expected[ids[:width]] = weights[:width] / weights[:width].sum()
    return expected


@pytest.mark.parametrize(
    ("parameters", "hints"),
    [
        ([(0.7, 0.8, 20), (1.1, 0.92, 9)], {}),
        ([(0.7, 1.0, 20), (1.2, 1.0, 4)], {"max_top_k": 20}),
        ([(0.7, 1.0, 0), (0.0, 1.0, 0)], {"all_unfiltered": True}),
        ([(0.0, 0.8, 20), (0.7, 0.8, 20), (1.1, 0.95, 0), (0.8, 0.85, -1)], {}),
    ],
)
def test_flashinfer_sampling_support_and_distribution(cuda_sampler, parameters, hints):
    # P1: an incorrect cutoff or conditional distribution changes generation and eval results.
    draws = 16384
    vocab = 29
    cpu_logits = torch.linspace(-2.0, 1.25, vocab)[torch.arange(vocab) * 7 % vocab]
    rows = draws * len(parameters)
    logits = cpu_logits.to("cuda").expand(rows, -1)
    temperatures, top_ps, top_ks = (
        torch.tensor(param, device="cuda").repeat(draws) for param in zip(*parameters)
    )
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(42)
        sampled = cuda_sampler(logits, temperatures, top_ps, top_ks, **hints)
    assert sampled.dtype == torch.long
    for column, setting in enumerate(parameters):
        actual = sampled[column::len(parameters)].cpu()
        expected = _reference(cpu_logits, *setting)
        assert (expected[actual] > 0).all()
        frequencies = actual.bincount(minlength=vocab).double() / draws
        assert (frequencies - expected).abs().sum() / 2 < 0.035


def test_large_vocab_support_and_reseeding(cuda_sampler):
    # P1: out-of-support IDs or unseeded kernels invalidate large-model reproducibility.
    generator = torch.Generator().manual_seed(481)
    cpu_logits = torch.randn(8, 248320, generator=generator)
    logits = cpu_logits.to("cuda")
    temperatures = torch.full((8,), 0.7, device="cuda")
    top_ps = torch.full((8,), 0.8, device="cuda")
    top_ks = torch.full((8,), 20, device="cuda")
    expected = torch.stack([_reference(row, 0.7, 0.8, 20) for row in cpu_logits])

    def draw():
        return torch.stack([cuda_sampler(logits, temperatures, top_ps, top_ks) for _ in range(64)])

    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(62)
        sampled = draw()
        torch.manual_seed(62)
        assert torch.equal(sampled, draw())
    assert (expected.gather(1, sampled.cpu().T) > 0).all()
    assert sampled.unique(dim=0).size(0) > 1


def test_exact_boundaries_with_ties_and_large_logits(cuda_sampler):
    # P1: threshold-only kernels include all ties or omit the token after an exact equality.
    draws = 4096
    device = "cuda"
    tied = torch.tensor([[3e38, 3e38, 3e38, 3e38, -3e38]], device=device)
    temperature = torch.full((draws,), 0.7, device=device)
    torch.manual_seed(42)
    for k, p, expected_count in [(1, 1.0, 1), (2, 1.0, 2), (2, 0.5, 2), (2, 0.01, 1), (6, 0.5, 3)]:
        out = cuda_sampler(tied.expand(draws, -1), temperature,
                           torch.full((draws,), p, device=device),
                           torch.full((draws,), k, device=device))
        assert out.max() < 4
        assert out.unique().numel() == expected_count
    assert cuda_sampler(tied, None, all_greedy=True).tolist() == [0]


def test_bfloat16_penalties_feed_stochastic_sampling(cuda_sampler):
    # P1: presence and repetition adjustments must affect the same sampled row.
    logits = torch.tensor([[4.0, 3.0, 0.0]], dtype=torch.bfloat16, device="cuda")
    temperatures = torch.tensor([0.7], device="cuda")
    top_ps = torch.ones_like(temperatures)
    top_ks = torch.ones(1, dtype=torch.int32, device="cuda")
    assert cuda_sampler(logits, temperatures, top_ps, top_ks, max_top_k=1).tolist() == [0]
    zero = torch.tensor([0], device="cuda")
    logits = cuda_sampler.apply_penalties(
        logits, presence_penalties=[0.5], repetition_penalties=[2.0],
        presence_token_ids=[zero], repetition_token_ids=[zero],
    )
    assert cuda_sampler(logits, temperatures, top_ps, top_ks, max_top_k=1).tolist() == [1]


def test_noncontiguous_rows_keep_token_mapping(cuda_sampler):
    # P1: sorting a transposed logits view must preserve each row's token IDs.
    logits = torch.tensor([[0.0, 1.0], [3.0, 0.0], [1.0, 5.0]], device="cuda").T
    temperatures = torch.ones(2, device="cuda")
    top_ps = torch.full_like(temperatures, 0.01)
    assert cuda_sampler(logits, temperatures, top_ps).tolist() == [1, 2]


def test_cuda_graph_uses_capture_safe_sampler(cuda_sampler):
    # P1: provider RNG bookkeeping and the top-k host read are incompatible with capture.
    logits = torch.tensor([[0.0, 3.0, 1.0]], device="cuda")
    temperatures = torch.ones(1, device="cuda")
    top_ps = torch.full((1,), 0.8, device="cuda")
    top_ks = torch.ones(1, dtype=torch.long, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens = cuda_sampler(logits, temperatures, top_ps, top_ks)
    graph.replay()
    assert tokens.tolist() == [1]


def test_missing_provider_uses_torch_and_kernel_errors_propagate(cuda_sampler, monkeypatch):
    # P1: a missing dependency can degrade, but kernel failures must terminate inference.
    logits = torch.tensor([[0.0, 3.0, 1.0]], device="cuda")
    temperatures = torch.ones(1, device="cuda")
    top_ps = torch.ones_like(temperatures)
    monkeypatch.setattr(sampler_module, "resolve_flashinfer_sampling", lambda: None)
    assert cuda_sampler(logits, temperatures, top_ps, torch.ones_like(temperatures, dtype=torch.long)).tolist() == [1]

    def fail(*args):
        raise RuntimeError("FlashInfer kernel launch failed")

    monkeypatch.setattr(sampler_module, "resolve_flashinfer_sampling", lambda: (fail, fail))
    with pytest.raises(RuntimeError, match="FlashInfer kernel launch failed"):
        cuda_sampler(logits, temperatures, top_ps, all_unfiltered=True)


def test_nonfinite_stochastic_logits_raise(cuda_sampler):
    # P1: an invalid row must fail explicitly instead of silently generating token IDs.
    # Isolate the CUDA assertion because it invalidates the process's CUDA context.
    program = """
import torch
from sparseengine.layers.sampler import Sampler

logits = torch.tensor([[1.0, float('nan'), 2.0]], device='cuda')
Sampler()(logits, torch.ones(1, device='cuda'), torch.ones(1, device='cuda'),
          all_unfiltered=True)
torch.cuda.synchronize()
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert "Stochastic sampling requires a finite maximum" in result.stderr
