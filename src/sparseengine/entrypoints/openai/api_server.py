import argparse
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from sparseengine.config import Config
from sparseengine.entrypoints.openai.dispatcher import AsyncEngineDispatcher
from sparseengine.entrypoints.openai.reasoning import detect_reasoning_capabilities
from sparseengine.entrypoints.openai.routes.chat import router as chat_router
from sparseengine.entrypoints.openai.routes.completion import router as completion_router
from sparseengine.entrypoints.openai.routes.models import router as models_router
from sparseengine.entrypoints.openai.routes.prefix_cache import router as prefix_cache_router
from sparseengine.entrypoints.openai.routes.responses import router as responses_router
from sparseengine.entrypoints.openai.routes.worker import router as worker_router
from sparseengine.entrypoints.openai.sampling import _coerce_cli_value, load_model_sampling_defaults
from sparseengine.entrypoints.openai.serving.response_parsing import TransformersResponseParser
from sparseengine.llm import LLM
from sparseengine.method_registry import normalize_sparse_method


UNSUPPORTED_SERVING_METHOD_PREFIXES = ("deltakv",)
SUPPORTED_RESPONSE_PARSERS = ("auto", "qwen3", "minimax_m2", "glm47")
SEMANTIC_ENGINE_ARGS = {
    "sparse_method",
    "deltakv_checkpoint_path",
    "decode_keep_tokens",
    "sink_keep_tokens",
    "recent_keep_tokens",
    "full_attention_layers",
    "engine_prefill_chunk_size",
    "deltakv_neighbor_count",
}


def create_app(
    model: str,
    engine_kwargs: dict[str, Any] | None = None,
    *,
    served_model_name: str | None = None,
    engine: LLM | None = None,
    request_log_dir: str | None = None,
    response_parser: str | None = None,
) -> FastAPI:
    served_model_name = served_model_name or model
    engine_kwargs = dict(engine_kwargs or {})
    if engine is None:
        engine_kwargs.setdefault("throughput_log_interval_s", 0.0)
    _validate_serving_method(engine_kwargs, engine)
    if response_parser not in (None, *SUPPORTED_RESPONSE_PARSERS):
        raise ValueError(f"Unsupported response parser {response_parser!r}.")
    engine = engine or LLM(model, **engine_kwargs)
    model_path = getattr(getattr(engine, "config", None), "model", None) or model
    model_sampling_defaults = load_model_sampling_defaults(model_path)
    dispatcher = AsyncEngineDispatcher(engine)
    response_parser_impl = TransformersResponseParser.from_tokenizer(
        getattr(engine, "tokenizer", None)
    )
    reasoning_capabilities = detect_reasoning_capabilities(
        getattr(engine, "tokenizer", None)
    )
    request_log_path = Path(request_log_dir) if request_log_dir else None
    if request_log_path is not None:
        request_log_path.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            dispatcher.close()

    app = FastAPI(title="SparseEngine OpenAI-compatible API", lifespan=lifespan)
    app.state.engine = engine
    app.state.dispatcher = dispatcher
    app.state.served_model_name = served_model_name
    app.state.request_log_dir = request_log_path
    app.state.model_sampling_defaults = model_sampling_defaults
    app.state.response_parser_name = response_parser
    app.state.response_parser = response_parser_impl
    app.state.reasoning_capabilities = reasoning_capabilities
    app.include_router(models_router)
    app.include_router(worker_router)
    app.include_router(prefix_cache_router)
    app.include_router(completion_router)
    app.include_router(chat_router)
    app.include_router(responses_router)
    return app


def _validate_serving_method(engine_kwargs: dict[str, Any], engine: LLM | None = None):
    method = (
        getattr(getattr(engine, "config", None), "sparse_method", "")
        if engine is not None
        else engine_kwargs.get("sparse_method", "")
    )
    method = normalize_sparse_method(method)
    if any(method.startswith(prefix) for prefix in UNSUPPORTED_SERVING_METHOD_PREFIXES):
        raise ValueError(
            f"sparse_method={method!r} is not supported by the OpenAI API server yet. "
            "Run this method through the offline experiment entrypoints until serving support is validated."
        )


def _load_engine_kwargs_arg(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    stripped = value.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
    else:
        path = Path(value)
        if not path.exists():
            raise FileNotFoundError(f"--engine-kwargs path does not exist: {value}")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("--engine-kwargs must resolve to a JSON object")
    return data


def _parse_engine_kwargs(raw_args: list[str]) -> dict[str, Any]:
    config_fields = {
        name: config_field
        for name, config_field in Config.__dataclass_fields__.items()
        if config_field.init
    }
    allowed_fields = set(config_fields) | SEMANTIC_ENGINE_ARGS
    kwargs: dict[str, Any] = {}
    idx = 0
    while idx < len(raw_args):
        key = raw_args[idx]
        if not key.startswith("--"):
            raise ValueError(f"Unexpected engine argument {key!r}; expected --name value.")
        name = key[2:].replace("-", "_")
        if name not in allowed_fields:
            raise ValueError(f"Unknown SparseEngine engine argument {key!r}.")
        if idx + 1 >= len(raw_args) or raw_args[idx + 1].startswith("--"):
            if name not in config_fields or not isinstance(config_fields[name].default, bool):
                raise ValueError(f"Missing value for SparseEngine engine argument {key!r}.")
            value: Any = True
            idx += 1
        else:
            value = _coerce_cli_value(raw_args[idx + 1])
            idx += 2
        kwargs[name] = value
    return kwargs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve SparseEngine with an OpenAI-compatible completions API.")
    parser.add_argument("--model", required=True, help="Local Hugging Face model path to load.")
    parser.add_argument("--served-model-name", default=None, help="Model name accepted by OpenAI-compatible endpoints.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--engine-kwargs", default=None, help="JSON object or JSON file with SparseEngine engine kwargs.")
    parser.add_argument("--request-log-dir", default=None, help="Optional directory for per-request JSON logs.")
    parser.add_argument(
        "--response-parser",
        choices=SUPPORTED_RESPONSE_PARSERS,
        default=None,
        help="Parse model output into reasoning, content, and tool calls.",
    )
    return parser


def _run_server(app: FastAPI, *, host: str, port: int) -> int:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port))

    def _stop_after_fatal_engine_error(_message: str) -> None:
        server.should_exit = True

    app.state.dispatcher.set_fatal_callback(_stop_after_fatal_engine_error)
    server.run()
    return 1 if app.state.dispatcher.failure_message is not None else 0


def main():
    parser = build_arg_parser()
    args, raw_engine_args = parser.parse_known_args()
    engine_kwargs = _load_engine_kwargs_arg(args.engine_kwargs)
    cli_engine_kwargs = _parse_engine_kwargs(raw_engine_args)
    duplicate_keys = sorted(set(engine_kwargs) & set(cli_engine_kwargs))
    if duplicate_keys:
        raise ValueError(
            "--engine-kwargs and CLI engine flags both set the same keys: "
            f"{duplicate_keys}"
        )
    engine_kwargs.update(cli_engine_kwargs)
    app = create_app(
        args.model,
        engine_kwargs,
        served_model_name=args.served_model_name,
        request_log_dir=args.request_log_dir,
        response_parser=args.response_parser,
    )

    exit_code = _run_server(app, host=args.host, port=args.port)
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
