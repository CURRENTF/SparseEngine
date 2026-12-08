"""Run matched, tokenized GSM8K or LongBench samples against a local engine."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_quality_acceptance(folder, backend, raw):
    """Retain backend counters and expose one output-based cross-engine metric."""
    path = folder / "acceptance.json"
    outputs = [row["output"] for row in raw if row["status"] == "success"]
    if backend == "sglang-spec":
        lengths = [len(output["output_ids"]) for output in outputs]
        # SGLang omits speculative counters for requests that finish at prefill.
        meta = [output["meta_info"] for output, length in zip(outputs, lengths)
                if length > 1 or "spec_verify_ct" in output["meta_info"]]
        verified = sum(m["spec_verify_ct"] for m in meta)
        accepted = sum(m["spec_num_correct_drafts"] for m in meta)
        counts = dict(verified_sequences=verified, accepted_draft_tokens=accepted,
                      avg_accept_len=1 + accepted / verified if verified else None)
    else:
        if not path.exists():
            return  # The native worker exited before publishing its final counters.
        counts = json.loads(path.read_text())
        verified = counts["verified_sequences"]
        lengths = [len(output["token_ids"]) for output in outputs]
    # Count only returned IDs past the first token. This includes bypass output
    # and excludes verified tokens clipped by EOS or the request length limit.
    postprefill = sum(max(length - 1, 0) for length in lengths)
    counts.update(successful_requests=len(outputs), returned_postprefill_tokens=postprefill,
                  returned_postprefill_tokens_per_verify=postprefill / verified if verified else None)
    path.write_text(json.dumps(counts))


def prepare_inputs(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.tasks == ["gsm8k"]:
        import pyarrow.parquet as pq
        from benchmark.math_bench.pred import _build_prompt

        data = pq.read_table(args.dataset).to_pylist()
        for idx, row in enumerate(data[:args.samples]):
            prompt = _build_prompt("gsm8k", row["question"], "", "default")
            ids = tokenizer.apply_chat_template([dict(role="user", content=prompt)], tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False)
            if hasattr(ids, "input_ids"):
                ids = ids.input_ids
            yield dict(id=idx, task="gsm8k", input_ids=ids, max_tokens=args.max_tokens,
                       gold=row["answer"].split("####")[-1].strip())
        return

    from benchmark.long_bench.pred import build_chat
    config = ROOT / "benchmark/long_bench/config"
    templates = json.loads((config / "dataset2prompt.json").read_text())
    limits = json.loads((config / "dataset2maxlen.json").read_text())
    for task in args.tasks:
        rows = read_rows(args.dataset / f"{task}.jsonl")
        for idx, row in enumerate(rows[:args.samples]):
            prompt = build_chat(tokenizer, templates[task].format(**row), task)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            yield dict(id=f"{task}/{idx}", task=task, input_ids=ids, max_tokens=limits[task],
                       all_classes=row.get("all_classes"), gold=row["answers"])


def score(row, raw):
    if raw["status"] != "success":
        failure = dict(id=row["id"], status=raw["status"], error=raw["error"])
        return failure, dict(failure, score=0.)
    text = raw["output"]["text"]
    if row["task"] == "gsm8k":
        from benchmark.math_bench.eval import evaluate_record
        parsed, sample = evaluate_record(dict(id=row["id"], pred=text, gold=row["gold"]), dataset="gsm8k",
                                         parse_timeout=5, verify_timeout=5)
        return parsed, dict(sample, score=float(sample["correct"]))
    sys.path.insert(0, str(ROOT / "benchmark/long_bench"))
    from benchmark.long_bench.eval import scorer
    result = dict(id=row["id"], prediction=text, gold=row["gold"], status="success")
    try:
        value = scorer(row["task"], [text], [row["gold"]], row["all_classes"]) / 100.
    except Exception as exc:
        return result, dict(result, status="metric_failed", error=repr(exc), score=0.)
    return result, dict(result, score=value)


def run_worker(args):
    import torch
    torch.manual_seed(args.seed)
    sgl = args.backend.startswith("sglang")
    spec = args.backend.endswith("spec")
    if sgl:
        import sglang
        options = dict(model_path=args.model, tp_size=args.tp, context_length=args.context,
                       max_running_requests=args.batch, mem_fraction_static=args.memory, random_seed=args.seed,
                       chunked_prefill_size=4096, max_prefill_tokens=4096)
        if spec:
            options.update(speculative_algorithm=args.algorithm, speculative_draft_model_path=args.draft_model)
    else:
        from sparseengine import LLM, SamplingParams
        options = dict(tensor_parallel_size=args.tp, max_model_len=args.context, max_num_batched_tokens=4096,
                       max_decoding_seqs=args.batch, max_num_seqs_in_batch=args.batch, max_num_seqs_in_gpu=args.batch,
                       gpu_memory_utilization=args.memory, enable_prefix_caching=not args.sparse_method,
                       speculative_max_batch_size=args.batch)
        if args.sparse_method:
            options.update(sparse_method=args.sparse_method, sink_keep_tokens=4, recent_keep_tokens=256,
                           decode_keep_tokens=512, h2o_prefill_budget=768, h2o_decode_budget=512)
        if spec:
            options.update(speculative_method="auto", speculative_draft_model=args.draft_model)
    (args.output_dir / "runtime.json").write_text(json.dumps(dict(options=options, torch=torch.__version__,
        transformers=version("transformers"), sglang=sglang.__version__ if sgl else None,
        devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]), indent=2))
    engine = sglang.Engine(**options) if sgl else LLM(args.model, **options)
    try:
        dataset = read_rows(args.output_dir / "inputs.jsonl")
        for temp in args.temperatures:
            folder = args.output_dir / f"t{temp}"
            before = engine.speculative_stats() if spec and not sgl else None
            with (folder / "raw.partial.jsonl").open("x") as stream:
                for start in range(0, len(dataset), args.batch):
                    batch = dataset[start:start + args.batch]
                    valid = [r for r in batch if len(r["input_ids"]) + r["max_tokens"] <= args.context]
                    results = {}
                    if valid:
                        tokens = [r["input_ids"] for r in valid]
                        sampling = dict(temperature=temp, top_p=.95 if temp else 1.)
                        if sgl:
                            values = engine.generate(input_ids=tokens, sampling_params=[
                                dict(**sampling, max_new_tokens=r["max_tokens"]) for r in valid])
                        else:
                            values = engine.generate(tokens, [SamplingParams(**sampling, max_tokens=r["max_tokens"])
                                                             for r in valid], use_tqdm=False)
                        results = {r["id"]: v for r, v in zip(valid, values, strict=True)}
                    for r in batch:
                        row = (dict(status="success", output=results[r["id"]]) if r["id"] in results else
                               dict(status="invalid_input", error="Prompt plus requested output exceeds context"))
                        stream.write(json.dumps(dict(id=r["id"], **row), ensure_ascii=False) + "\n")
                    stream.flush()
            if before:
                after = engine.speculative_stats()
                counts = {k: after[k] - before[k] for k in ("total_emitted_tokens", "verified_sequences",
                                                             "verify_steps", "bypass_steps")}
                counts["avg_accept_len"] = counts["total_emitted_tokens"] / max(1, counts["verified_sequences"])
                (folder / "acceptance.json").write_text(json.dumps(counts))
    finally:
        engine.shutdown() if sgl else engine.exit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("model", "draft-model", "sglang-python"):
        p.add_argument("--" + option, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=["gsm8k"])
    p.add_argument("--backend", choices=["sglang-base", "sglang-spec", "sparseengine-base", "sparseengine-spec"], required=True)
    p.add_argument("--sparse-method", default="")
    p.add_argument("--algorithm", default="DFLASH")
    p.add_argument("--temperatures", nargs="+", type=float, default=[0., .6])
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--memory", type=float, default=.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        run_worker(args)
        return
    if args.sparse_method and args.backend.startswith("sglang"):
        p.error("SGLang reference uses its native dense cache")
    if "gsm8k" in args.tasks and len(args.tasks) != 1:
        p.error("GSM8K requires its parquet split as the sole dataset")
    data = list(prepare_inputs(args))
    if len(data) != args.samples * len(args.tasks):
        p.error("The dataset contains fewer than the requested number of samples")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_rows(args.output_dir / "inputs.jsonl", data)
    config = dict(vars(args), git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  tracked_patch_sha256=sha256(subprocess.check_output(["git", "diff", "HEAD"])).hexdigest(),
                  input_sha256=sha256((args.output_dir / "inputs.jsonl").read_bytes()).hexdigest(),
                  devices=os.getenv("CUDA_VISIBLE_DEVICES"), argv=sys.argv)
    (args.output_dir / "config.json").write_text(json.dumps(config, default=str, indent=2))
    for temp in args.temperatures:
        (args.output_dir / f"t{temp}").mkdir()
    interpreter = args.sglang_python if args.backend.startswith("sglang") else sys.executable
    process = subprocess.run([interpreter, __file__, *sys.argv[1:], "--worker"])
    for temp in args.temperatures:
        folder = args.output_dir / f"t{temp}"
        partial = folder / "raw.partial.jsonl"
        observed = {r["id"]: r for r in read_rows(partial)} if partial.exists() else {}
        raw = [observed.get(r["id"], dict(id=r["id"], status="model_failed",
               error=f"Worker ended with exit code {process.returncode} before publishing result")) for r in data]
        write_rows(folder / "raw.jsonl", raw)
        partial.unlink(missing_ok=True)
        if args.backend.endswith("-spec"):
            write_quality_acceptance(folder, args.backend, raw)
        parsed, samples = zip(*(score(row, result) for row, result in zip(data, raw, strict=True)))
        write_rows(folder / "parsed.jsonl", parsed)
        write_rows(folder / "samples.jsonl", samples)
        metrics = {}
        for task in args.tasks:
            group = [r for row, r in zip(data, samples) if row["task"] == task]
            metrics[task] = dict(samples=len(group), status=Counter(r["status"] for r in group),
                                 mean_score=sum(r["score"] for r in group) / len(group))
        (folder / "aggregate.json").write_text(json.dumps(metrics, indent=2))
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
