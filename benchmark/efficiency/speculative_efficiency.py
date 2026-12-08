"""Measure local SGLang with the same completed-work window used by bench_probe."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def scheduler_process(*args, **kwargs):
    from benchmark.hisparse_microbench import measured_window_process
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
    arguments = inspect.signature(run_scheduler_process).bind(*args, **kwargs).arguments
    server = arguments["server_args"]
    return measured_window_process(Scheduler, run_scheduler_process, *args, window_backend="sglang",
                                   window_rank=arguments["tp_rank"], window_tp=server.tp_size,
                                   variable_width=bool(server.speculative_algorithm), **kwargs)


def worker(args):
    import sglang
    from sglang.srt.entrypoints.engine import Engine
    from benchmark.efficiency.metrics import decode_window_fields

    class MeasuredEngine(Engine):
        run_scheduler_process_func = staticmethod(scheduler_process)

    folder = args.output_dir
    os.environ.update(HISPARSE_STAGE_STEPS=str(folder / "steps.jsonl"),
                      HISPARSE_STAGE_BATCH=str(args.batch), HISPARSE_WINDOW_STEPS=str(args.decode_only_steps),
                      HISPARSE_STAGE_WARMUP=str(args.decode_only_warmup_steps))
    options = dict(model_path=args.model, tp_size=args.tp, random_seed=42, max_running_requests=args.batch,
                   mem_fraction_static=args.memory, context_length=args.prompt_len + args.output_len + 2,
                   chunked_prefill_size=4096, max_prefill_tokens=4096, skip_tokenizer_init=True,
                   disable_radix_cache=False)
    if args.algorithm:
        options.update(speculative_algorithm=args.algorithm, speculative_draft_model_path=args.draft_model)
    (folder / "config.json").write_text(json.dumps(dict(argv=sys.argv, options=options,
        sglang=sglang.__version__, devices=os.getenv("CUDA_VISIBLE_DEVICES")), indent=2))
    engine = MeasuredEngine(**options)
    try:
        samples = engine.generate(input_ids=[[100] * args.prompt_len for _ in range(args.batch)],
                    sampling_params=dict(temperature=args.temperature, top_p=args.top_p,
                                         presence_penalty=args.presence_penalty,
                                         max_new_tokens=args.output_len, ignore_eos=True))
        if isinstance(samples, dict):
            samples = [samples]
        (folder / "raw_outputs.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
        if len(samples) != args.batch or any(len(s["output_ids"]) != args.output_len for s in samples):
            raise RuntimeError("SGLang returned an incomplete workload")
    finally:
        engine.shutdown()
    window = json.loads((folder / "window.json").read_text())
    peak_bytes_by_rank = [window["peak_allocated_bytes"]]
    for rank in range(1, args.tp):
        peer = json.loads((folder / f"rank{rank}/window.json").read_text())
        peak_bytes_by_rank.append(peer["peak_allocated_bytes"])
        for key in ("request_ids", "decode_stage_tokens", "context_lengths_start", "context_lengths_end",
                    "graph_counter_delta"):
            if window[key] != peer[key]:
                raise RuntimeError(f"Rank {rank} disagrees on {key}")
    stats = {}
    if args.algorithm:
        meta = [sample["meta_info"] for sample in samples]
        verified = sum(row["spec_verify_ct"] for row in meta)
        accepted = sum(row["spec_num_correct_drafts"] for row in meta)
        stats = dict(verified_sequences=verified, total_accepted_draft_tokens=accepted,
                     avg_accept_len=1 + accepted / verified if verified else None)
        stats["window_bypass_rate"] = window["bypass_steps"] / window["completed_steps"]
    row = dict(status="success", engine="sglang", actual_overlap_scheduling=window["overlap_scheduling"],
               peak_allocated_bytes_by_rank=peak_bytes_by_rank, batch_size=args.batch, length=args.prompt_len,
               output_len=args.output_len, speculative_stats=stats, **decode_window_fields(window))
    (folder / "performance.jsonl").write_text(json.dumps(row) + "\n")


def measure_requests(args):
    import httpx
    from benchmark.efficiency.metrics import request_summary
    from benchmark.efficiency.metrics_calculator import ModelArchitectureSpecs
    from benchmark.efficiency.workload import build_request_trace, derive_trace_seed
    from benchmark.sparseengine_regression.agent_trace import post_streamed_replay

    base = args.request_api_base.rstrip("/")
    seed = derive_trace_seed(args.seed, scenario="fixed", phase=f"http-t{args.temperature}",
                             nominal_prompt_len=args.prompt_len, nominal_output_len=args.output_len,
                             concurrency=args.batch, iteration=0)
    trace = build_request_trace(
        seed=seed, request_count=args.batch, nominal_prompt_len=args.prompt_len,
        nominal_output_len=args.output_len, prompt_jitter_fraction=0., output_jitter_fraction=0.,
        vary_output_lengths=False, vocab_size=ModelArchitectureSpecs.from_model_path_or_name(args.model).vocab_size,
    )
    (args.output_dir / "inputs.jsonl").write_text("".join(
        json.dumps({"prompt_token_ids": req.prompt_token_ids, "digest": req.prompt_digest}) + "\n" for req in trace
    ))
    body = dict(model=args.served_model_name or args.model,
                max_tokens=args.output_len, ignore_eos=True, temperature=args.temperature,
                top_p=args.top_p, presence_penalty=args.presence_penalty)
    (args.output_dir / "config.json").write_text(json.dumps(dict(argv=sys.argv, body=body, trace_seed=seed), indent=2))
    with httpx.Client(timeout=900, trust_env=False) as client:
        def send(index):
            try:
                response = post_streamed_replay(client, base + "/completions",
                                                dict(body, prompt=trace[index].prompt_token_ids))
                if (response["usage"]["completion_tokens"] != args.output_len
                        or response["usage"]["prompt_tokens"] != args.prompt_len):
                    raise ValueError("Incomplete output token count")
                return dict(index=index, status="success", response=response)
            except Exception as exc:
                return dict(index=index, status="model_failed", error=repr(exc))

        with ThreadPoolExecutor(max_workers=args.batch) as pool:
            start = perf_counter()
            results = list(pool.map(send, range(args.batch)))
            elapsed = perf_counter() - start
    (args.output_dir / "raw_outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    failures = [r for r in results if r["status"] != "success"]
    row = dict(status="model_failed" if failures else "success", elapsed_s=elapsed,
               batch_size=args.batch, prompt_len=args.prompt_len, output_len=args.output_len,
               request_prompt_mode="independent_token_trace")
    if not failures:
        timings = [r["response"]["benchmark_request_metrics"] for r in results]
        row.update(request_summary(timings), timing_source=timings[0]["timing_source"],
                   output_token_throughput_tps=sum(r["generated_tokens"] for r in timings) / elapsed)
    (args.output_dir / "performance.jsonl").write_text(json.dumps(row) + "\n")
    if failures:
        raise RuntimeError(f"{len(failures)} request measurements failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "draft-model", "sglang-python"):
        p.add_argument("--" + arg, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--algorithm", choices=("DFLASH", "DSPARK"))
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--prompt-len", type=int, required=True)
    p.add_argument("--output-len", type=int, required=True)
    p.add_argument("--decode-only-steps", type=int, default=256)
    p.add_argument("--decode-only-warmup-steps", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.)
    p.add_argument("--top-p", type=float, default=1.)
    p.add_argument("--presence-penalty", type=float, default=0.)
    p.add_argument("--memory", type=float, default=.94)
    p.add_argument("--request-api-base", help="Measure request latency on an already-running local /v1 endpoint.")
    p.add_argument("--served-model-name")
    p.add_argument("--seed", type=int, default=42, help="Request-mode prompt trace seed.")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.worker:
        worker(args)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.request_api_base:
        measure_requests(args)
        return
    command = [args.sglang_python, __file__, *sys.argv[1:], "--worker"]
    process = subprocess.run(command)
    if process.returncode:
        (args.output_dir / "performance.jsonl").write_text(json.dumps(dict(status="model_failed",
            worker_exitcode=process.returncode, command=command)) + "\n")
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
