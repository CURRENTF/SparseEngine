"""Independent metric oracles: request weighting, waiting, and stage boundaries."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmark.efficiency.metrics import (
    event_window_metrics,
    request_metrics,
    request_summary,
    stage_throughput,
)


def test_pool_requests_instead_of_batch_maxima_or_means():
    # Unequal iteration populations catch averaging summaries; existing probe
    # tests cover one batch only. Linear quantiles have an independent oracle.
    batches = [
        [request_metrics(0.1, 0.2, 3), request_metrics(0.3, 0.6, 4)],
        [request_metrics(0.8, 0, 1)],
    ]
    result = request_summary([row for batch in batches for row in batch])
    assert result["ttft_ms_mean"] == pytest.approx(400)
    assert result["ttft_ms_p50"] == pytest.approx(300)
    assert result["ttft_ms_p95"] == pytest.approx(750)
    assert result["ttft_ms_p99"] == pytest.approx(790)
    assert result["tpot_ms_mean"] == pytest.approx(150)
    assert result["tpot_ms_p50"] == pytest.approx(150)
    assert result["tpot_ms_p95"] == pytest.approx(195)
    assert result["tpot_ms_p99"] == pytest.approx(199)
    assert result["measured_request_count"] == 3
    assert result["tpot_request_count"] == 2


def test_prefill_interference_remains_in_request_tpot():
    # Two decode steps (0.1 s each) separated by another request's 0.8 s
    # prefill: request TPOT is 0.5 s, while decode stage rate is 10 token/s.
    row = request_metrics(0.2, 1.0, 3)
    assert row["tpot_ms"] == pytest.approx(500)
    assert stage_throughput(2, 0.1 + 0.1) == pytest.approx(10)
    windows = event_window_metrics(
        total_input_tokens=10, total_output_tokens=3, request_count=1,
        prefill_elapsed_s=0.2, decode_elapsed_s=1.0,
    )
    assert windows["batch_decode_token_throughput_tps"] == pytest.approx(2)
    assert windows["stage_metrics_status"] == "not_measured"


@pytest.mark.parametrize("change", [
    {"status": "model_failed"}, {"ttft_ms": float("nan")},
    {"tpot_ms": 3}, {"generated_tokens": 0},
])
def test_bad_artifact_cannot_silently_produce_valid_statistics(change):
    with pytest.raises(ValueError):
        request_summary([{**request_metrics(0.1, 0.2, 3), **change}])


def test_single_token_and_unmeasured_stage_have_no_decode_rate():
    result = request_summary([request_metrics(0.1, 0, 1)])
    assert result["tpot_ms_mean"] is None
    assert result["tpot_ms_p99"] is None
    assert stage_throughput(0, 0) is None
    with pytest.raises(ValueError):
        stage_throughput(2, 0)


def test_engine_summary_rejects_mixed_finish_events():
    with pytest.raises(ValueError, match="timing_source"):
        request_summary([
            {**request_metrics(0.1, 0.2, 3), "timing_source": source}
            for source in ("finished_time", "last_token_ts")
        ])


def test_suite_rejects_old_batch_maximum_contract():
    from benchmark.efficiency.validate_unified_suite import _validate_synthetic_rows

    errors = []
    _validate_synthetic_rows(
        [{"scenario": "fixed_batch", "status": "success"}],
        system="sengine-vanilla", errors=errors,
    )
    assert any("request metric contract mismatch" in error for error in errors)


def test_cli_preserves_workload_and_timing_source_boundaries(tmp_path):
    path = tmp_path / "request_samples.jsonl"
    common = dict(engine="vllm", sparse_method="vanilla", scenario="fixed_batch",
                  nominal_prompt_len=16, nominal_output_len=3, concurrency=2,
                  status="success")
    rows = [
        {**common, "timing_source": source, **request_metrics(ttft, 0.2, 3)}
        for source, ttft in [("legacy", 0.1), ("legacy", 0.3), ("v1", 0.9)]
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    command = [sys.executable, "benchmark/efficiency/metrics.py", str(path)]
    completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                               check=True, capture_output=True, text=True)
    records = json.loads(completed.stdout)["records"]
    assert len(records) == 2
    assert records[0]["ttft_ms_mean"] == pytest.approx(200)
    assert records[1]["ttft_ms_mean"] == pytest.approx(900)


def test_speculative_acceptance_weights_requests_and_proposals_across_batches():
    from benchmark.efficiency.metrics import speculative_acceptance_metrics

    batches = [
        dict(verified_sequences=1, total_emitted_tokens=5, total_proposed_tokens=4,
             total_accepted_draft_tokens=4),
        dict(verified_sequences=3, total_emitted_tokens=3, total_proposed_tokens=12,
             total_accepted_draft_tokens=0),
    ]
    result = speculative_acceptance_metrics(batches)
    assert result["avg_accept_len"] == 2
    assert result["draft_acceptance_rate"] == .25


@pytest.mark.parametrize("backend", ["sglang-spec", "sparseengine-spec"])
def test_quality_acceptance_counts_returned_tokens_after_prefill(tmp_path, backend):
    from benchmark.efficiency.speculative_quality import write_quality_acceptance

    path = tmp_path / "acceptance.json"
    raw = [{"status": "invalid_input"}]
    if backend == "sglang-spec":
        outputs = [
            dict(output_ids=[1, 2, 3, 4], meta_info=dict(spec_verify_ct=2, spec_num_correct_drafts=3)),
            dict(output_ids=[5, 6], meta_info=dict(spec_verify_ct=1, spec_num_correct_drafts=0)),
            dict(output_ids=[7], meta_info={}), dict(output_ids=[], meta_info={}),
        ]
    else:
        path.write_text(json.dumps(dict(verified_sequences=3, total_emitted_tokens=3, avg_accept_len=1)))
        outputs = [dict(token_ids=ids) for ids in ([1, 2, 3, 4], [5, 6], [7], [])]
    raw.extend(dict(status="success", output=out) for out in outputs)
    write_quality_acceptance(tmp_path, backend, raw)
    result = json.loads(path.read_text())
    assert result["avg_accept_len"] == (2 if backend == "sglang-spec" else 1)
    assert result["successful_requests"] == 4
    assert result["returned_postprefill_tokens"] == 4
    assert result["returned_postprefill_tokens_per_verify"] == pytest.approx(4 / 3)


def test_quality_acceptance_has_no_rate_before_first_verification(tmp_path):
    from benchmark.efficiency.speculative_quality import write_quality_acceptance

    write_quality_acceptance(tmp_path, "sglang-spec", [
        dict(status="success", output=dict(output_ids=[1], meta_info={})),
    ])
    result = json.loads((tmp_path / "acceptance.json").read_text())
    assert result["verified_sequences"] == 0
    assert result["returned_postprefill_tokens_per_verify"] is None


@pytest.mark.parametrize("corrupt", [False, True])
def test_speculative_window_counts_each_rows_emission_and_checks_next_context(corrupt):
    from benchmark.efficiency.metrics import PipelinedDecodeWindow

    stats = {"capture_count": 1, "replay_count": 1, "eager_decode_count": 0}
    window = PipelinedDecodeWindow(2, 2, 1, clock=iter([1., 3.]).__next__,
                                  synchronize=lambda: None, graph_stats=lambda: dict(stats),
                                  variable_width=True)
    def step(contexts, emitted):
        ticket = window.submit(is_decode=True, request_ids=["b", "a"], tokens=2,
                               admission_complete=True, context_lengths=contexts)
        window.complete(ticket, decode_tokens=sum(emitted), emitted_counts=dict(zip(["b", "a"], emitted)))
    step([8, 5], [3, 2])
    window.boundary()
    step([11, 7], [1, 4])
    step([12, 10 if corrupt else 11], [3, 2])
    stats["replay_count"] += 2
    if corrupt:
        with pytest.raises(RuntimeError, match="per-request emissions"):
            window.boundary()
    else:
        window.boundary()
        result = window.require_result()
        assert result["decode_stage_tokens"] == 10
        assert result["context_lengths_end"] == [13, 15]
        assert result["decode_stage_throughput_tps"] == 5


def test_speculative_http_probe_sends_distinct_reproducible_prompts(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from benchmark.efficiency.metrics_calculator import ModelArchitectureSpecs
    from benchmark.efficiency.speculative_efficiency import measure_requests
    from benchmark.sparseengine_regression import agent_trace

    monkeypatch.setattr(ModelArchitectureSpecs, "from_model_path_or_name",
                        lambda _: SimpleNamespace(vocab_size=4096))
    received = []

    def respond(client, url, body):
        received.append(body["prompt"])
        return {"usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": 4},
                "benchmark_request_metrics": {**request_metrics(.1, .3, 4),
                                               "timing_source": "test"}}

    monkeypatch.setattr(agent_trace, "post_streamed_replay", respond)
    args = SimpleNamespace(request_api_base="http://localhost/v1", output_dir=tmp_path, model="test",
                           served_model_name=None, prompt_len=32, output_len=4, batch=2, seed=42,
                           temperature=0., top_p=1., presence_penalty=0.)
    measure_requests(args)
    recorded = [json.loads(line)["prompt_token_ids"] for line in (tmp_path / "inputs.jsonl").read_text().splitlines()]
    assert recorded[0] != recorded[1]
    assert sorted(received) == sorted(recorded)
    received.clear()
    measure_requests(args)
    assert sorted(received) == sorted(recorded)
