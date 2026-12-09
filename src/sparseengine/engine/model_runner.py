# Adapted from SGLang (python/sglang/srt/speculative/dflash_worker_v2.py, Apache-2.0).
import copy
import inspect
import os
import pickle
import socket
import time
import uuid
import torch
import torch.distributed as dist
from sparseengine.utils.log import logger
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from sparseengine.config import (
    Config,
    _resolve_decode_cuda_graph_capture_sizes,
)
from sparseengine.configs.cuda_graph import (
    _resolve_decode_static_batch_capacity,
)
from sparseengine.distributed import (
    ParallelCollectiveRuntime,
    init_parallel_context,
    reset_parallel_context,
)
from sparseengine.distributed.topology import parallel_group_ranks
from sparseengine.engine.sparse_methods.base import AuxiliaryPrefillRequest
from sparseengine.engine.sequence import Sequence
from sparseengine.engine.async_scheduling.execution import AsyncExecution, DeviceLogprobs
from sparseengine.env import (
    debug_runtime_enabled,
    debug_slots_enabled,
    env_is_one,
    env_optional_str,
    tp_rpc_ack_timeout_s,
    tp_rpc_status_timeout_s,
)
from sparseengine.models.qwen2 import Qwen2ForCausalLM
from sparseengine.models.deepseek_v4 import DeepseekV4ForCausalLM
from sparseengine.models.llama import LlamaForCausalLM
from sparseengine.layers.linear import bind_row_parallel_collectives
from sparseengine.layers.sampler import Sampler
from sparseengine.kernels.external.required import (
    validate_required_cuda_kernel_families,
)
from sparseengine.kernels.external.flashinfer.jit_cache import configure_trtllm_cache
from sparseengine.operators import registry as operator_registry
from sparseengine.operators.decode_attention import (
    collect_decode_graph_participants,
    validate_decode_graph_model,
    validate_speculative_verify_model,
)
from sparseengine.operators.workspace import (
    close_workspace_manager,
    init_workspace_manager,
    lock_workspace_manager,
)
from sparseengine.utils.context import set_context, get_context, reset_context
from sparseengine.utils.loader import load_model, sync_deltakv_config_from_checkpoint
from sparseengine.utils.process_title import set_engine_process_title

from sparseengine.engine.cache_manager import CacheManager
from sparseengine.engine import prefix_prune_executor, runner_diagnostics
from sparseengine.engine.decode_cuda_graph import DecodeCudaGraphRunner
from sparseengine.engine.prefix_cache_coordinator import PrefixCacheCoordinator
from sparseengine.engine.chain_cache import ChainAdmissionPlan, ChainCacheCoordinator
from sparseengine.engine.recurrent_state_manager import RecurrentStateManager, RecurrentStateSpec
from sparseengine.engine.runtime_state import RuntimeState
from sparseengine.engine.startup import (
    CacheRuntimeBuildMeasurement,
    DeviceMemorySnapshot,
    StartupMemoryProfiler,
    feasible_startup_graph_plan,
    profiling_kv_budget_bytes,
    profiling_kv_slots,
    release_unused_device_memory,
)
from sparseengine.multimodal.runtime import MultiModalRuntime
from sparseengine.engine.sparse_controller import SparseController
from sparseengine.models.spec import ModelSpec
import sparseengine.platforms as platforms
from sparseengine.platforms import device_runtime
from sparseengine.utils.profiler import cpu_timing, profiler

try:
    from sparseengine.models.qwen3 import Qwen3ForCausalLM
except ImportError:
    Qwen3ForCausalLM = None

try:
    from sparseengine.models.qwen3_moe import Qwen3MoeForCausalLM
except ImportError:
    Qwen3MoeForCausalLM = None

try:
    from sparseengine.models.glm4_moe_lite import Glm4MoeLiteForCausalLM
except ImportError:
    Glm4MoeLiteForCausalLM = None

try:
    from sparseengine.models.minimax_m2 import MiniMaxM2ForCausalLM
except ImportError:
    MiniMaxM2ForCausalLM = None

try:
    from sparseengine.models.qwen3_5 import Qwen35ForCausalLM
except ImportError:
    Qwen35ForCausalLM = None

try:
    from sparseengine.models.qwen3_5_moe import Qwen35MoeForCausalLM
except ImportError:
    Qwen35MoeForCausalLM = None

try:
    from sparseengine.models.gemma4 import Gemma4ForCausalLM
except ImportError:
    Gemma4ForCausalLM = None


_INIT_PROCESS_GROUP_SUPPORTS_DEVICE_ID = (
    "device_id" in inspect.signature(dist.init_process_group).parameters
)


def _init_process_group(
    *,
    backend: str,
    init_method: str,
    world_size: int,
    rank: int,
    device: torch.device,
) -> None:
    kwargs = {
        "backend": backend,
        "init_method": init_method,
        "world_size": world_size,
        "rank": rank,
    }
    if _INIT_PROCESS_GROUP_SUPPORTS_DEVICE_ID:
        kwargs["device_id"] = device
    dist.init_process_group(**kwargs)


def _close_runtime_bindings(runtime_bindings: dict) -> None:
    closed_ids: set[int] = set()
    for binding in runtime_bindings.values():
        if id(binding) in closed_ids:
            continue
        close = getattr(binding, "close", None)
        if callable(close):
            close()
            closed_ids.add(id(binding))


def _create_model(hf_config, model_spec: ModelSpec, **runtime_kwargs):
    class_name = model_spec.runtime_class_name
    model_class = globals().get(class_name)
    if model_class is None:
        raise ImportError(f"{class_name} is unavailable for {model_spec.name}.")
    builder = getattr(model_class, "build_runtime_kwargs", None)
    model_runtime_kwargs = (
        builder(hf_config, **runtime_kwargs) if callable(builder) else {}
    )
    model = None
    try:
        model = model_class(hf_config, **model_runtime_kwargs)
        engine_config = runtime_kwargs.get("engine_config")
        configure_multimodal = getattr(model, "configure_multimodal", None)
        if (
            callable(configure_multimodal)
            and bool(getattr(engine_config, "enable_multimodal", False))
            and getattr(engine_config, "outer_hf_config", hf_config) is not hf_config
        ):
            configure_multimodal(engine_config.outer_hf_config)
        return model
    except BaseException:
        close_runtime_operators = (
            None
            if model is None
            else getattr(model, "close_runtime_operators", None)
        )
        if callable(close_runtime_operators):
            close_runtime_operators()
        else:
            _close_runtime_bindings(model_runtime_kwargs)
        raise


TP_SHM_NAME_PREFIX = "sparseengine_"
TP_SHM_SIZE = 2**20
TP_RUN_STATUS_PENDING = 0
TP_RUN_STATUS_SUCCESS = 1
TP_RUN_STATUS_FAILED = 2
DEFAULT_MASTER_PORT = 2333
PREFIX_CACHE_CONTROL_RPC_METHODS = {
    "prefix_cache_inspect",
    "prefix_cache_match",
    "prefix_cache_delete_subtree",
    "prefix_cache_set_eviction_priority",
    "prefix_cache_prune",
    "prefix_cache_prune_batch",
    "prefix_cache_prune_batch_start",
    "prefix_cache_prune_batch_step",
    "prefix_cache_prune_batch_abort",
}
DECODE_GRAPH_HOST_STATUS_SYNC_METHODS = {
    "begin_decode_cuda_graph_capture",
    "capture_decode_cuda_graph_warmup",
    "capture_speculative_verify_warmup",
    "collect_decode_cuda_graph_metadata",
    "exchange_decode_cuda_graph_metadata",
    "register_decode_cuda_graph_buffers",
    "seal_decode_cuda_graph_startup_plan",
}
STARTUP_HOST_STATUS_SYNC_METHODS = {
    "arm_runtime_compilation_guard",
    "begin_startup_memory_profile",
    "build_production_cache_runtime",
    "capture_startup_memory_snapshot",
    "finish_startup_memory_profile",
    "profile_startup_prefill",
    "release_profiling_cache_runtime",
    "resolve_startup_decode_graph_plan",
    "startup_capture_prefill_fits",
    "startup_capture_decode_fits",
}
RECOVERABLE_TP_CONTROL_RPC_METHODS = PREFIX_CACHE_CONTROL_RPC_METHODS | {
    "chain_validate_admission_plan",
    "finish_slots_batch",
    "free_multimodal",
    "free_slots",
    "free_slots_batch",
    "register_multimodal_shared",
} | DECODE_GRAPH_HOST_STATUS_SYNC_METHODS | STARTUP_HOST_STATUS_SYNC_METHODS
TP_RPC_STATUS_SYNC_METHODS = PREFIX_CACHE_CONTROL_RPC_METHODS | {
    "chain_admission_plan",
    "chain_apply_admission",
    "chain_reclaim_idle",
    "chain_finish",
    "chain_invalidate",
    "chain_validate_admission_plan",
    "debug_hidden_states_cpu",
    "debug_moe_states_cpu",
    "free_slots",
    "free_slots_batch",
    "finish_slots_batch",
    "free_multimodal",
    "log_operator_implementations",
    "refresh_prefix_cache_hit",
    "refresh_prefix_cache_hits",
    "reset_after_warmup",
    "run",
    "run_speculative_verify",
    "run_speculative_step",
    "submit_async",
    "submit_speculative",
    "collect_speculative",
    "collect_async",
    "retire_async",
    "register_multimodal_shared",
    "warmup_moe_workspace",
} | DECODE_GRAPH_HOST_STATUS_SYNC_METHODS | STARTUP_HOST_STATUS_SYNC_METHODS


class _RPCPayloadTooLarge(RuntimeError):
    """The command was rejected before any worker was signalled."""


def make_tp_shm_name() -> str:
    return f"{TP_SHM_NAME_PREFIX}{os.getpid()}_{uuid.uuid4().hex}"


def select_master_port() -> int:
    configured = env_optional_str("SPARSEENGINE_MASTER_PORT")
    if configured is not None:
        try:
            port = int(configured)
        except ValueError as exc:
            raise ValueError(
                f"SPARSEENGINE_MASTER_PORT must be an integer, got {configured!r}."
            ) from exc
        if not 1 <= port <= 65535:
            raise ValueError(f"SPARSEENGINE_MASTER_PORT must be in [1, 65535], got {port}.")
    else:
        port = DEFAULT_MASTER_PORT

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # torch.distributed's TCPStore may leave the just-finished master port in
        # TIME_WAIT. Match the store's reusable-listener semantics so a serial
        # benchmark can safely reuse its explicitly assigned port, while an
        # active listener still fails the bind below.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            if configured is not None:
                raise RuntimeError(
                    f"SPARSEENGINE_MASTER_PORT={port} is already in use."
                ) from exc
            sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ModelRunner:
    """
    负责模型执行的类。每个 GPU Rank 进程都拥有一个 ModelRunner 实例。
    主要职责：权重加载、显存分配 (KV Cache)、槽位管理 (Rank-Local)、前向计算。
    """

    def __init__(
        self,
        config: Config,
        rank: int,
        event: tuple[Event, Event] | list[tuple[Event, Event]],
        tp_shm_name: str | None = None,
        master_port: int | None = None,
        trtllm_cache_root: str | None = None,
    ):
        self.config = config
        self._slot_release_states: dict[int, str] = {}
        # Inference-only engine: disable autograd graph construction globally in this process.
        # (This is process-local; must be set inside every spawned TP worker.)
        torch.set_grad_enabled(False)
        profiler.set_rank(rank)
        profiler.set_enabled(config.enable_profiler and rank == 0)
        hf_config = config.hf_config
        self.world_size = config.world_size
        self.rank = rank
        self.event = event
        self.tp_shm_name = tp_shm_name
        self.platform = platforms.current_platform
        if self.platform.enum is platforms.PlatformEnum.CUDA:
            cache_path = configure_trtllm_cache(rank, trtllm_cache_root)
            logger.info("Worker {} TensorRT-LLM DeepGEMM cache: {}", rank, cache_path)
        self.platform.validate_inference()
        self.platform.init_backend()
        self.device = self.platform.get_device(rank)

        # 初始化分布式环境并绑定对应的设备
        self.platform.set_device(self.device)
        if self.platform.enum is platforms.PlatformEnum.CUDA:
            validate_required_cuda_kernel_families()
        if not dist.is_initialized():
            master_port = select_master_port() if master_port is None else master_port
            _init_process_group(
                backend=self.platform.get_distributed_backend(),
                init_method=f"tcp://localhost:{master_port}",
                world_size=self.world_size,
                rank=rank,
                device=self.device,
            )
        self.parallel_context = init_parallel_context(
            topology=config.parallel_topology,
        )
        # Prefix lookup agreement contains host metadata only. Using the CUDA
        # group would enqueue object collectives behind in-flight model work
        # and synchronously copy their results back to the scheduler.
        self.tp_control_group = None
        for ranks in parallel_group_ranks(config.parallel_topology)["attn_tp"]:
            if len(ranks) > 1:
                group = dist.new_group(list(ranks), backend="gloo")
                if rank in ranks:
                    self.tp_control_group = group
        self.dp_control_group = (
            dist.new_group(backend="gloo") if config.attn_dp_size > 1 else None
        )
        self.dp_control_buffer = (
            torch.empty(config.attn_dp_size + 1, dtype=torch.int64, device="cpu")
            if config.attn_dp_size > 1
            else None
        )
        self.dp_idle_graphs = {}
        self.dp_idle_replay_count = 0
        self.dp_idle_eager_count = 0
        set_engine_process_title(self.parallel_context)
        # CUDA allocator peaks are process-global and survive LLMEngine.exit().
        # Start a new lifecycle before model construction so KV sizing observes
        # only this engine's model load and persistent allocations.
        self.platform.reset_peak_memory_stats(self.device)
        
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device(self.device)
        setattr(hf_config, "mlp_chunk_size", config.mlp_chunk_size)
        setattr(
            hf_config,
            "moe_max_num_tokens",
            min(
                int(
                    getattr(
                        config,
                        "max_num_batched_tokens",
                        config.mlp_chunk_size,
                    )
                ) * config.attn_dp_size,
                int(config.mlp_chunk_size),
            ),
        )
        setattr(
            hf_config,
            "decode_graph",
            bool(getattr(config, "decode_graph", False)),
        )
        decode_static_capture_sizes = _resolve_decode_cuda_graph_capture_sizes(
            config.decode_graph_capture_sizes,
            int(config.max_decoding_seqs),
        )
        max_decode_tokens = _resolve_decode_static_batch_capacity(
            decode_static_capture_sizes, max_decoding_seqs=config.max_decoding_seqs,
        )
        spec_method = str(getattr(config, "resolved_speculative_method", "") or "")
        if spec_method:
            verify_batch = min(config.max_decoding_seqs, config.speculative_max_batch_size)
            max_decode_tokens = max(max_decode_tokens, verify_batch * (config.resolved_num_speculative_tokens + 1))
            hf_config.moe_max_num_tokens = max(hf_config.moe_max_num_tokens, max_decode_tokens)
        self.collective_runtime = ParallelCollectiveRuntime(
            self.parallel_context,
            cuda_graph=config.decode_graph,
            device_index=int(self.device.index or 0),
        )
        init_workspace_manager(self.device)
        try:
            self.model = _create_model(
                hf_config,
                config.model_spec,
                engine_config=config,
                parallel_context=self.parallel_context,
                collective_runtime=self.collective_runtime,
                device=self.device,
                max_decode_tokens=max_decode_tokens,
            )
            bind_row_parallel_collectives(
                self.model, self.collective_runtime, max_rows=max_decode_tokens,
                activation_dtype=hf_config.dtype,
            )
            self.dflash_draft_model = None
            if spec_method:
                from sparseengine.engine.speculative.dflash import DFlashDraftModel

                self.dflash_draft_model = DFlashDraftModel.from_pretrained(
                    config.speculative_draft_model,
                    parallel_context=self.parallel_context,
                    device=self.device,
                    dtype=hf_config.dtype,
                )
                bind_row_parallel_collectives(
                    self.dflash_draft_model, self.collective_runtime,
                    max_rows=verify_batch * self.dflash_draft_model.block_size,
                    activation_dtype=hf_config.dtype,
                )
            self.collective_runtime.prepare()
        except BaseException:
            model = getattr(self, "model", None)
            close_runtime_operators = getattr(model, "close_runtime_operators", None)
            if callable(close_runtime_operators):
                close_runtime_operators()
            self.collective_runtime.close()
            close_workspace_manager()
            raise
        if self.config.decode_graph:
            validate_decode_graph_model(self.model)
        if config.tiny_random:
            from sparseengine.debug.tiny_random import initialize_sparse_model

            initialize_sparse_model(
                self.model,
                hf_config,
                seed=config.tiny_random_seed,
                quantized=config.quantization_config.enabled,
            )
        else:
            load_model(
                self.model,
                config.model,
                tp_rank=self.parallel_context.attn_tp_rank,
                tp_size=self.parallel_context.attn_tp_size,
                num_threads=config.weight_loading_workers_per_rank,
                show_progress=self.parallel_context.world_rank == 0,
                progress_rank=0 if self.parallel_context.world_rank == 0 else None,
            )
        self.model.eval()
        from sparseengine.operators.moe_execution import prepare_model_moe_execution

        self.moe_aux_stream = prepare_model_moe_execution(
            self.model, self.device,
        )
        self.multimodal_runtime = MultiModalRuntime(self.model, self.device)
        self._prefill_inputs_embeds = None
        self._prefill_multimodal_mask = None
        warmup_moe = getattr(self.model, "warmup_moe", None)
        if callable(warmup_moe):
            warmup_moe()
        lock_workspace_manager()
        
        self.sampler = Sampler()
        self._tokenizer_metadata: tuple[tuple[int, ...], tuple[int, ...] | None] | None = None

        # DeltaKV cache allocation depends on latent dimension / compressor architecture.
        # Sync those fields from the compressor checkpoint before creating CacheManager.
        sync_deltakv_config_from_checkpoint(config)
        
        has_linear_layers = bool(getattr(config.runtime_layout, "linear_attention_layer_indices", ()))
        state_spec_provider = getattr(self.model, "recurrent_state_spec", None)
        if has_linear_layers and not callable(state_spec_provider):
            raise RuntimeError(
                f"Model {type(self.model).__name__} declares linear-attention layers but does not "
                "provide recurrent_state_spec()."
            )
        state_spec = (
            state_spec_provider(config.hf_config, self.parallel_context.attn_tp_size)
            if has_linear_layers
            else None
        )
        if state_spec is not None and not isinstance(state_spec, RecurrentStateSpec):
            raise TypeError(
                f"recurrent_state_spec() must return RecurrentStateSpec, got {type(state_spec).__name__}."
            )
        self.recurrent_state_manager = None
        if state_spec is not None:
            self.recurrent_state_manager = RecurrentStateManager(
                config,
                self.parallel_context,
                device=self.device,
                platform=self.platform,
                state_spec=state_spec,
            )
            if config.resolved_speculative_method:
                self.recurrent_state_manager.init_verify_buffers(
                    self.model.model.layers, min(config.speculative_max_batch_size, config.max_decoding_seqs),
                    config.resolved_num_speculative_tokens + 1,
                )
                logger.debug(
                    "Persistent GDN verify staging: {} bytes.",
                    self.recurrent_state_manager.exact_verify_stage_bytes(),
                )
        self.draft_kv_store = None
        self.dflash_proposer = None
        self.speculative_controller = None
        self._startup_warmup_active = False
        self.verify_width_buckets: tuple[int, ...] = ()
        if spec_method:
            from sparseengine.engine.speculative.tp_sync import SpeculativeTpSync
            self.speculative_tp_sync = SpeculativeTpSync(self.parallel_context.attn_tp)
            from sparseengine.engine.speculative.confidence_scheduler import build_verify_width_buckets

            self.verify_width_buckets = build_verify_width_buckets(config.resolved_num_speculative_tokens)
            from sparseengine.engine.speculative.confidence_scheduler import (
                ConfidenceScheduler,
            )
            from sparseengine.engine.speculative.dflash import DFlashProposer

            self._spec_aux_stream = device_runtime.new_stream(self.device)
            self._spec_aux_done = device_runtime.new_event(self.device)
            self._spec_copy_stream = device_runtime.new_stream(self.device)
            self._spec_publish_host_buf = None
            self._spec_aux_pending = False
            backbone = self.model.model
            layer_ids = self.dflash_draft_model.target_layer_ids
            if (not getattr(backbone, "supports_draft_feature_capture", False)
                    or not layer_ids or tuple(sorted(set(layer_ids))) != layer_ids
                    or layer_ids[0] < 0 or layer_ids[-1] >= len(backbone.layers)):
                raise ValueError(f"Target backbone cannot supply requested draft feature layers {layer_ids}.")
            max_k = int(config.resolved_num_speculative_tokens)
            conf_sched = ConfidenceScheduler(
                available_widths=self.verify_width_buckets,
                enabled=config.speculative_confidence_scheduling,
                min_survival_threshold=float(
                    getattr(config, "speculative_confidence_threshold", 0.0)
                ),
            )
            from sparseengine.engine.cache_manager.draft_kv import create_draft_kv_store

            self.draft_kv_store = create_draft_kv_store(config, self.dflash_draft_model.kv_spec())
            config.draft_kv_bytes_per_shared_slot = self.draft_kv_store.extra_bytes_per_target_slot()
            from sparseengine.engine.speculative.gpu_rejection_sampling import VerifySamplingWorkspace

            seed = getattr(config, "seed", 0)
            self.verify_sampling_workspace = VerifySamplingWorkspace(
                min(config.speculative_max_batch_size, config.max_decoding_seqs),
                int(self.model.lm_head.num_embeddings), self.device, seed,
            )
            conf_sched.decision_stream = self._spec_copy_stream
            self.dflash_proposer = DFlashProposer(
                store=self.draft_kv_store,
                draft_model=self.dflash_draft_model,
                seed=seed,
                embed_tokens=self.model.model.embed_tokens,
                lm_head=self.model.lm_head,
                num_speculative_tokens=max_k,
                confidence_scheduler=conf_sched,
                device=self.device,
            )
        release_unused_device_memory(self.platform)
        self.startup_memory_profiler = StartupMemoryProfiler(
            self.platform,
            self.device,
        )
        self.profiling_kv_slots = profiling_kv_slots(config)
        profiling_config = copy.copy(config)
        profiling_config.startup_cache_phase = "profiling"
        # Only DFlash-family CUDA Graph profiling needs a temporary draft store.
        if self.dflash_proposer is None or not config.decode_graph:
            profiling_config.draft_kv_bytes_per_shared_slot = 0
        self.profiling_kv_budget_bytes = profiling_kv_budget_bytes(
            profiling_config, self.profiling_kv_slots,
        )
        if self.recurrent_state_manager is not None and config.resolved_prefix_cache_mode == "radix":
            profiling_config.prefix_cache_requested_max_blocks = 1
            self.profiling_kv_budget_bytes += self.recurrent_state_manager.bytes_per_row
            self.profiling_kv_budget_bytes = max(
                self.profiling_kv_budget_bytes,
                profiling_kv_budget_bytes(profiling_config, config.prefix_cache_block_size)
                + self.recurrent_state_manager.bytes_per_row,
            )
        self._build_cache_runtime(
            profiling_config,
            allocation_budget_bytes=self.profiling_kv_budget_bytes,
        )
        self.cache_runtime_phase = "profiling"

        # Uninstall the construction-only DeviceContext. Setting "cpu" keeps
        # a Python interception mode on every Torch call in eager prefill.
        torch.set_default_device(None)
        torch.set_default_dtype(default_dtype)

        # TP 场景下的多进程指令同步
        if self.parallel_context.attn_tp_size > 1:
            if not self.tp_shm_name:
                raise ValueError("tp_shm_name is required when attention TP > 1.")
            if self.parallel_context.attn_tp_rank == 0:
                # Rank 0 创建共享内存用于发送方法调用指令
                self.shm = SharedMemory(name=self.tp_shm_name, create=True, size=TP_SHM_SIZE)
                self.parallel_context.attn_tp.barrier(
                    device_ids=self.platform.barrier_device_ids(rank)
                )
            else:
                # 其他 Rank 监听共享内存中的方法调用指令
                self.parallel_context.attn_tp.barrier(
                    device_ids=self.platform.barrier_device_ids(rank)
                )
                self.shm = SharedMemory(name=self.tp_shm_name)
                self.loop()

    def _build_cache_runtime(
        self,
        runtime_config: Config,
        *,
        allocation_budget_bytes: int,
    ) -> None:
        before_manager = DeviceMemorySnapshot.capture(self.platform, self.device)
        self.cache_manager = CacheManager.create(
            runtime_config,
            self.parallel_context,
            allocation_budget_bytes=int(allocation_budget_bytes),
        )
        prefix_cache_mode = str(
            getattr(runtime_config, "resolved_prefix_cache_mode", "disabled")
        )
        self.prefix_cache_coordinator = (
            PrefixCacheCoordinator(
                runtime_config,
                self.cache_manager,
                self.recurrent_state_manager,
            )
            if self.recurrent_state_manager is not None and prefix_cache_mode == "radix"
            else None
        )
        release_unused_device_memory(self.platform)
        after_manager = DeviceMemorySnapshot.capture(self.platform, self.device)
        self.chain_cache_coordinator = (
            ChainCacheCoordinator(runtime_config, self.cache_manager)
            if prefix_cache_mode == "chain"
            else None
        )
        if self.prefix_cache_coordinator is not None:
            self.cache_manager.prefix_cache_coordinator = self.prefix_cache_coordinator
        self.runtime_state = RuntimeState(
            runtime_config,
            self.cache_manager,
            self.recurrent_state_manager,
            self.prefix_cache_coordinator,
            self.chain_cache_coordinator,
            decode_graph_participants=collect_decode_graph_participants(self.model),
        )

        self.sparse_controller = SparseController(runtime_config, self.cache_manager)
        self.sparse_controller.bind_auxiliary_prefill(self._run_auxiliary_prefill)
        self._restore_tokenizer_metadata()
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            self.model.model.sparse_controller = self.sparse_controller
            if self.recurrent_state_manager is not None:
                self.model.model.recurrent_state_manager = self.recurrent_state_manager
            self.sparse_controller.set_modules(self.model.model.layers)
            if hasattr(self.cache_manager, "set_model_layers"):
                self.cache_manager.set_model_layers(self.model.model.layers)

        self.load_deltakv_compressors()

        decode_static_capture_sizes = _resolve_decode_cuda_graph_capture_sizes(
            runtime_config.decode_graph_capture_sizes,
            int(runtime_config.max_decoding_seqs),
        )
        self.cuda_graph_pool = None
        self.cuda_graph_capture_stream = None
        if self.device.type == "cuda" and self.platform.supports_graph_capture():
            self.cuda_graph_pool = torch.cuda.graph_pool_handle()
            self.cuda_graph_capture_stream = torch.cuda.Stream(device=self.device)
        self.decode_graph_runner = DecodeCudaGraphRunner(
            runtime_state=self.runtime_state,
            cache_manager=self.cache_manager,
            recurrent_state_manager=self.recurrent_state_manager,
            sparse_controller=self.sparse_controller,
            run_model=self.run_model,
            method=runtime_config.sparse_method,
            capture_sizes=decode_static_capture_sizes,
            graph_pool=self.cuda_graph_pool,
            capture_stream=self.cuda_graph_capture_stream,
            collective_runtime=self.collective_runtime,
        )
        self.verify_graph_runner = None
        if getattr(runtime_config, "resolved_speculative_method", ""):
            from sparseengine.engine.speculative.verify_runner import (
                SpeculativeVerifyGraphRunner, verify_batch_buckets,
            )

            validate_speculative_verify_model(self.model)
            max_spec_batch = min(
                int(runtime_config.max_decoding_seqs),
                int(runtime_config.speculative_max_batch_size),
            )
            # Use compact power-of-two batch buckets for verify graphs so
            # multi-width DSpark capture (e.g. 4 widths) does not allocate
            # 60+ independent CUDA Graph pools at startup.
            verify_capture_sizes = verify_batch_buckets(max_spec_batch)
            verify_width = int(runtime_config.resolved_num_speculative_tokens) + 1
            capture_layers = (
                self.dflash_proposer.target_layer_ids
                if getattr(self, "dflash_proposer", None) is not None
                else None
            )
            self.verify_graph_runner = SpeculativeVerifyGraphRunner(
                runtime_state=self.runtime_state,
                sparse_controller=self.sparse_controller,
                run_verify_model=self.run_verify_model,
                capture_sizes=verify_capture_sizes,
                verify_width=verify_width,
                context_capacity=int(runtime_config.max_model_len),
                capture_hidden_layer_ids=capture_layers,
                graph_pool=self.cuda_graph_pool,
                capture_stream=self.cuda_graph_capture_stream,
            )
        draft_graph_enabled = (
            getattr(self, "dflash_proposer", None) is not None and runtime_config.decode_graph
            and self.cuda_graph_capture_stream is not None
        )
        profiling = getattr(runtime_config, "startup_cache_phase", None) == "profiling"
        if getattr(self, "draft_kv_store", None) is not None and (not profiling or draft_graph_enabled):
            self.draft_kv_store.bind_to_cache_manager(self.cache_manager)
            self.runtime_state.draft_kv_store = self.draft_kv_store
        self.draft_graph_runner = None
        self._speculative_kernels_warmed = False
        if draft_graph_enabled:
            from sparseengine.engine.speculative.draft_graph_runner import DraftCudaGraphRunner

            self.draft_graph_runner = DraftCudaGraphRunner(
                self.dflash_proposer, self.verify_graph_runner.capture_sizes,
                graph_pool=self.cuda_graph_pool, capture_stream=self.cuda_graph_capture_stream,
            )
            self.dflash_proposer.graph_runner = self.draft_graph_runner
        release_unused_device_memory(self.platform)
        after_runtime = DeviceMemorySnapshot.capture(self.platform, self.device)
        self.cache_runtime_build_measurement = (
            CacheRuntimeBuildMeasurement.from_snapshots(
                before_manager,
                after_manager,
                after_runtime,
                allocation_budget_bytes=int(allocation_budget_bytes),
            )
        )

    def _gather_startup_record(self, local_record):
        if self.world_size == 1:
            return [local_record]
        records = [None] * self.world_size
        dist.all_gather_object(
            records,
            local_record,
            group=self.parallel_context.world.process_group,
        )
        return records if self.parallel_context.attn_tp_rank == 0 else None

    def begin_startup_memory_profile(self, phase: str) -> None:
        self.startup_memory_profiler.begin(phase)

    def finish_startup_memory_profile(self, phase: str):
        result = self.startup_memory_profiler.finish(phase)
        return self._gather_startup_record(
            {
                "world_rank": int(self.rank),
                "before": result.before,
                "after": result.after,
                "measurement": result.measurement,
            }
        )

    def profile_startup_prefill(self):
        from sparseengine.engine.startup.prefill_history import profile_prefill_history

        result = profile_prefill_history(self)
        return self._gather_startup_record(
            {"world_rank": int(self.rank), "measurement": result.measurement}
        )

    def release_profiling_cache_runtime(self):
        if self.cache_runtime_phase != "profiling":
            raise RuntimeError(
                "Profiling cache runtime can be released only once, got "
                f"phase={self.cache_runtime_phase!r}."
            )
        self.platform.synchronize()
        self.reset_after_warmup()
        release_unused_device_memory(self.platform)
        pre_graph_release_snapshot = DeviceMemorySnapshot.capture(
            self.platform,
            self.device,
        )
        self.decode_graph_runner.clear_captured_graphs()
        if getattr(self, "verify_graph_runner", None) is not None:
            self.verify_graph_runner.clear()
        draft_graph_runner = getattr(self, "draft_graph_runner", None)
        if draft_graph_runner is not None:
            draft_graph_runner.clear()
        self.dp_idle_graphs.clear()
        if self.config.decode_graph:
            self.collective_runtime.reset_for_cuda_graph_recapture()
        release_unused_device_memory(self.platform)
        post_graph_release_snapshot = DeviceMemorySnapshot.capture(
            self.platform,
            self.device,
        )
        pre_runtime_release_snapshot = None
        if draft_graph_runner is not None:
            self.dflash_proposer.graph_runner = None
            self.draft_graph_runner = None
            self.draft_kv_store.release_cache_binding()
            # Draft KV is reserved separately by the production capacity planner.
            release_unused_device_memory(self.platform)
            pre_runtime_release_snapshot = DeviceMemorySnapshot.capture(self.platform, self.device)
        release_model_bindings = getattr(
            self.model,
            "release_cache_runtime_bindings",
            None,
        )
        if callable(release_model_bindings):
            release_model_bindings(self.cache_manager)
        model = getattr(self.model, "model", None)
        if model is not None and getattr(model, "sparse_controller", None) is self.sparse_controller:
            model.sparse_controller = None
        self.decode_graph_runner = None
        self.verify_graph_runner = None
        self.cuda_graph_pool = None
        self.cuda_graph_capture_stream = None
        self.sparse_controller = None
        self.runtime_state = None
        if self.recurrent_state_manager is not None:
            self.recurrent_state_manager.release_prefix_snapshot_pool()
        self.prefix_cache_coordinator = None
        self.chain_cache_coordinator = None
        self.cache_manager = None
        release_unused_device_memory(self.platform)
        self.cache_runtime_phase = "released"
        snapshot = DeviceMemorySnapshot.capture(self.platform, self.device)
        record = {
            "world_rank": int(self.rank),
            "snapshot": snapshot,
            "pre_graph_release_snapshot": pre_graph_release_snapshot,
            "post_graph_release_snapshot": post_graph_release_snapshot,
            "profiling_kv_budget_bytes": int(self.profiling_kv_budget_bytes),
            "runtime_build": self.cache_runtime_build_measurement,
        }
        if pre_runtime_release_snapshot is not None:
            record["pre_runtime_release_snapshot"] = pre_runtime_release_snapshot
        return self._gather_startup_record(record)

    def build_production_cache_runtime(self, allocation_budget_bytes: int):
        if self.cache_runtime_phase != "released":
            raise RuntimeError(
                "Production cache runtime requires a released profiling runtime, got "
                f"phase={self.cache_runtime_phase!r}."
            )
        release_unused_device_memory(self.platform)
        self._build_cache_runtime(
            self.config,
            allocation_budget_bytes=int(allocation_budget_bytes),
        )
        self._init_speculative_controller()
        self.platform.synchronize()
        self.cache_runtime_phase = "production"
        return self._gather_startup_record(
            {
                "world_rank": int(self.rank),
                "num_kvcache_slots": self.config.num_kvcache_slots,
            }
        )

    def _init_speculative_controller(self):
        method = str(getattr(self.config, "resolved_speculative_method", "") or "")
        if not method:
            return
        from sparseengine.engine.speculative.controller import SpeculativeController

        proposer = self.dflash_proposer
        if proposer is None:
            raise RuntimeError(f"Speculative proposer for {method!r} is not initialized.")
        self.speculative_controller = SpeculativeController(
            proposer=proposer,
            max_batch_size=int(self.config.speculative_max_batch_size),
            runtime_state=self.runtime_state,
            available_widths=self.verify_width_buckets,
        )
        if self.parallel_context.attn_tp_rank == 0:
            logger.info(
                "Speculative decoding enabled: method={} num_draft_tokens={} max_batch_size={} confidence_scheduling={}.",
                method, self.config.resolved_num_speculative_tokens, self.config.speculative_max_batch_size,
                self.config.speculative_confidence_scheduling,
            )

    def get_speculative_stats(self):
        controller = self.speculative_controller
        return None if controller is None else controller.stats.as_dict()

    def capture_startup_memory_snapshot(self):
        release_unused_device_memory(self.platform)
        snapshot = DeviceMemorySnapshot.capture(self.platform, self.device)
        return self._gather_startup_record(
            {
                "world_rank": int(self.rank),
                "snapshot": snapshot,
            }
        )

    def resolve_startup_decode_graph_plan(
        self,
        startup_plan: list[tuple[int, int]],
    ):
        feasible, skipped = feasible_startup_graph_plan(
            self.config,
            startup_plan,
            self.runtime_state,
        )
        return self._gather_startup_record(
            {
                "world_rank": int(self.rank),
                "feasible": feasible,
                "skipped": skipped,
            }
        )

    def startup_capture_prefill_fits(self, prompt_len: int):
        return self._gather_startup_record(
            {
                "world_rank": int(self.rank),
                "fits": self.runtime_state.startup_batch_fits(
                    (int(prompt_len),), max_tokens=2,
                ),
            }
        )

    def startup_capture_decode_fits(self, seqs: list[Sequence]):
        return self._gather_startup_record(
            {
                "world_rank": int(self.rank),
                "fits": self.runtime_state.startup_decode_batch_fits(seqs),
            }
        )

    def arm_runtime_compilation_guard(self):
        from sparseengine.utils.compilation_guard import RuntimeCompilationGuard

        if getattr(self, "_compilation_guard", None) is None:
            self._compilation_guard = RuntimeCompilationGuard(
                self.config.runtime_compilation_limit, self.rank,
            )
        self._compilation_guard.arm()

    def exit(self):
        """释放资源并注销分布式进程组"""
        self.prefix_cache_prune_batch_abort()
        guard = getattr(self, "_compilation_guard", None)
        if guard is not None:
            guard.close()
        self.platform.set_device(self.device)
        # Graph replay is asynchronous on every rank. Drain and release captured
        # NCCL work before entering the shutdown barrier or destroying its group.
        self.platform.synchronize()
        self.dp_idle_graphs.clear()
        if self.config.decode_graph and self.decode_graph_runner is not None:
            self.decode_graph_runner.clear_captured_graphs()
            self.platform.synchronize()
        if getattr(self, "draft_graph_runner", None) is not None:
            self.draft_graph_runner.clear()
        if getattr(self, "verify_graph_runner", None) is not None:
            self.verify_graph_runner.clear()
            self.platform.synchronize()
        if getattr(self, "recurrent_state_manager", None) is not None:
            self.recurrent_state_manager.release_prefix_snapshot_pool(force=True)
        close_runtime_operators = getattr(self.model, "close_runtime_operators", None)
        if callable(close_runtime_operators):
            close_runtime_operators()
            self.platform.synchronize()
        self.collective_runtime.close()
        self.platform.synchronize()
        close_workspace_manager()
        if self.parallel_context.attn_tp_size > 1:
            self.shm.close()
            self.parallel_context.attn_tp.barrier(
                device_ids=self.platform.barrier_device_ids(self.rank)
            )
            if self.parallel_context.attn_tp_rank == 0:
                self.shm.unlink()
        reset_parallel_context()
        dist.destroy_process_group()

    def loop(self):
        """子进程的主循环：监听共享内存，解析并执行来自 Rank 0 的方法指令"""
        while True:
            method_name, args = self.read_shm()
            try:
                self.call(method_name, *args)
            except Exception as exc:
                if method_name in RECOVERABLE_TP_CONTROL_RPC_METHODS:
                    logger.error(
                        "TP worker recoverable control RPC {} failed: {}: {}",
                        method_name,
                        type(exc).__name__,
                        exc,
                    )
                else:
                    raise
            if method_name == "exit":
                break

    def read_shm(self):
        """反序列化共享内存中的方法名和参数"""
        assert self.parallel_context.attn_tp_size > 1 and self.parallel_context.attn_tp_rank > 0
        command_event, _ = self.event
        command_event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        command_event.clear()
        return method_name, args

    @cpu_timing.timed
    def write_shm(self, method_name, *args, wait_for_read: bool = True):
        """序列化方法名 and 参数并写入共享内存"""
        assert self.parallel_context.attn_tp_size > 1 and self.parallel_context.attn_tp_rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        command_capacity = len(self.shm.buf) - self.parallel_context.attn_tp_size
        if n + 4 > command_capacity:
            raise _RPCPayloadTooLarge(
                f"Shared memory command is too large: {n + 4} > {command_capacity}"
            )
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for rank, (command_event, completion_event) in enumerate(self.event, start=1):
            completion_event.clear()
            self.shm.buf[self._run_status_offset(rank)] = TP_RUN_STATUS_PENDING
            command_event.set()
        if not wait_for_read:
            return
        timeout_s = tp_rpc_ack_timeout_s()
        deadline = time.monotonic() + timeout_s
        for command_event, _ in self.event:
            while command_event.is_set():
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Timed out waiting for TP worker to read shared-memory RPC "
                        f"{method_name!r} after {timeout_s:.1f}s."
                    )
                time.sleep(0.0001)

    def call(self, method_name, *args):
        """RPC 风格的调用：如果是 Rank 0 则先广播指令，然后所有进程执行本地逻辑"""
        synchronizes_status = method_name in TP_RPC_STATUS_SYNC_METHODS
        if self.parallel_context.attn_tp_size > 1 and self.parallel_context.attn_tp_rank == 0:
            # A status-synchronized RPC already waits for every worker before
            # the shared command buffer can be reused.  Let rank 0 begin its
            # local work immediately instead of polling for a separate read ACK.
            try:
                self.write_shm(
                    method_name,
                    *args,
                    wait_for_read=not synchronizes_status,
                )
            except _RPCPayloadTooLarge:
                # Split only an unpublished read-only lookup batch. Never retry
                # a command that may have already run on any rank.
                if method_name != "refresh_prefix_cache_hits":
                    raise
                seqs = args[0]
                first, last = args[1] if len(args) > 1 else (True, True)
                if len(seqs) == 1:
                    return [self.call("refresh_prefix_cache_hit", seqs[0], (first, last))]
                if not seqs:
                    raise
                midpoint = len(seqs) // 2
                return (
                    self.call(method_name, seqs[:midpoint], (first, False))
                    + self.call(method_name, seqs[midpoint:], (False, last))
                )
        method = getattr(self, method_name, None)
        # Ensure *all* runner-side ops (including sparse post-processing like DeltaKV eviction)
        # run without autograd bookkeeping to avoid large activation graphs / OOM.
        if synchronizes_status:
            local_error: BaseException | None = None
            result = None
            try:
                with torch.inference_mode():
                    result = method(*args)
            except BaseException as exc:
                local_error = exc
            if method_name in {"submit_async", "collect_async", "retire_async",
                               "submit_speculative", "collect_speculative"}:
                self._sync_tp_host_status(method_name, local_error, synchronize=False)
                if local_error is not None:
                    raise local_error
                if (
                    method_name == "retire_async"
                    and self.parallel_context.attn_tp_rank == 0
                ):
                    # Host-status workers only know their local outcome. Commit
                    # release idempotency state after rank 0 observes all ranks.
                    self.call("commit_slot_releases", args[0])
                return result
            if method_name == "refresh_prefix_cache_hits":
                self._sync_prefix_cache_batch_result(result, local_error)
                return result
            if method_name == "run" and self.config.decode_graph:
                self._sync_tp_run_status(local_error)
            elif method_name in (
                DECODE_GRAPH_HOST_STATUS_SYNC_METHODS
                | STARTUP_HOST_STATUS_SYNC_METHODS
            ):
                self._sync_tp_host_status(method_name, local_error)
            else:
                self._sync_tp_rpc_status(method_name, local_error)
            if local_error is not None:
                raise local_error
            if method_name == "refresh_prefix_cache_hit":
                self._sync_prefix_cache_lookup_result(result)
            elif method_name.startswith("chain_"):
                self._sync_chain_cache_result(method_name, result)
            if method_name in {"free_slots", "free_slots_batch", "finish_slots_batch"}:
                seq_ids = [int(args[0])] if method_name == "free_slots" else [int(v) for v in args[0]]
                self.commit_slot_releases(seq_ids)
            return result
        with torch.inference_mode():
            return method(*args)

    def _run_status_offset(self, rank: int) -> int:
        if not 0 < rank < self.parallel_context.attn_tp_size:
            raise ValueError(f"Invalid TP worker rank {rank} for attention TP={self.parallel_context.attn_tp_size}.")
        return len(self.shm.buf) - self.parallel_context.attn_tp_size + rank

    def _synchronize_tp_run_stream(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        else:
            self.platform.synchronize()

    def _sync_tp_run_status(self, local_error: BaseException | None) -> None:
        self._sync_tp_host_status("run", local_error)

    @cpu_timing.timed
    def _sync_tp_host_status(
        self,
        method_name: str,
        local_error: BaseException | None,
        *, synchronize: bool = True,
    ) -> None:
        if self.parallel_context.attn_tp_size <= 1:
            return

        sync_error: BaseException | None = None
        if local_error is None and synchronize:
            try:
                # Preserve the old all-reduce + item error boundary without
                # launching a per-token NCCL collective.
                self._synchronize_tp_run_stream()
            except BaseException as exc:
                sync_error = exc

        if self.parallel_context.attn_tp_rank > 0:
            _, completion_event = self.event
            status = (
                TP_RUN_STATUS_FAILED
                if local_error is not None or sync_error is not None
                else TP_RUN_STATUS_SUCCESS
            )
            self.shm.buf[self._run_status_offset(self.parallel_context.attn_tp_rank)] = status
            completion_event.set()
            if sync_error is not None:
                raise sync_error
            return

        timeout_s = tp_rpc_status_timeout_s()
        deadline = time.monotonic() + timeout_s
        failed_ranks: list[int] = []
        for rank, (_, completion_event) in enumerate(self.event, start=1):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not completion_event.wait(timeout=remaining):
                raise TimeoutError(
                    f"Timed out waiting for TP worker {rank} to complete {method_name!r} "
                    f"after {timeout_s:.1f}s."
                )
            status = int(self.shm.buf[self._run_status_offset(rank)])
            completion_event.clear()
            if status == TP_RUN_STATUS_FAILED:
                failed_ranks.append(rank)
            elif status != TP_RUN_STATUS_SUCCESS:
                raise RuntimeError(
                    f"TP worker {rank} returned invalid run status {status}."
                )

        if sync_error is not None:
            raise sync_error
        if failed_ranks and local_error is None:
            ranks = ", ".join(str(rank) for rank in failed_ranks)
            raise RuntimeError(
                f"TP worker rank(s) {ranks} failed during {method_name}."
            )

    @cpu_timing.timed
    def _sync_tp_rpc_status(
        self,
        method_name: str,
        local_error: BaseException | None,
    ) -> None:
        if self.parallel_context.attn_tp_size <= 1 or not dist.is_initialized():
            return
        failed = torch.tensor(
            [1 if local_error is not None else 0],
            dtype=torch.int32,
            device=self.device,
        )
        self.parallel_context.attn_tp.all_reduce(failed, op=dist.ReduceOp.MAX)
        if int(failed.item()) != 0 and local_error is None:
            raise RuntimeError(f"At least one attention TP worker failed during {method_name}.")

    def _sync_prefix_cache_control_rpc_status(
        self,
        method_name: str,
        local_error: BaseException | None,
    ) -> None:
        self._sync_tp_rpc_status(method_name, local_error)

    def _sync_prefix_cache_lookup_result(self, local_result: dict[str, object]) -> None:
        if self.parallel_context.attn_tp_size <= 1:
            return
        results = [None] * self.parallel_context.attn_tp_size
        dist.all_gather_object(
            results,
            local_result,
            group=self.parallel_context.attn_tp.process_group,
        )
        if any(result != results[0] for result in results[1:]):
            raise RuntimeError(
                "Prefix-cache lookup diverged across attention TP ranks: "
                f"results={results!r}."
            )

    def _sync_prefix_cache_batch_result(
        self,
        result: list[dict[str, object]] | None,
        local_error: BaseException | None,
    ) -> None:
        # Gather error status and ordered lookup results together. All ranks
        # enter the same collective even if one failed partway through a batch.
        if self.parallel_context.attn_tp_size > 1:
            payload = (
                None if local_error is None else f"{type(local_error).__name__}: {local_error}",
                result,
            )
            results = [None] * self.parallel_context.attn_tp_size
            dist.all_gather_object(
                results, payload, group=self.tp_control_group,
            )
            failures = [
                (rank, value[0]) for rank, value in enumerate(results)
                if value[0] is not None
            ]
            if failures:
                if local_error is not None:
                    raise local_error
                raise RuntimeError(f"Attention TP prefix-cache batch lookup failed: {failures!r}.")
            if any(value[1] != results[0][1] for value in results[1:]):
                raise RuntimeError(
                    f"Prefix-cache lookup diverged across attention TP ranks: results={results!r}."
                )
        if local_error is not None:
            raise local_error

    def _sync_chain_cache_result(self, method_name: str, local_result) -> None:
        if self.parallel_context.attn_tp_size <= 1:
            return
        results = [None] * self.parallel_context.attn_tp_size
        dist.all_gather_object(
            results,
            local_result,
            group=self.parallel_context.attn_tp.process_group,
        )
        if any(result != results[0] for result in results[1:]):
            raise RuntimeError(
                f"Chain-cache {method_name} diverged across attention TP ranks: "
                f"results={results!r}."
            )

    def load_deltakv_compressors(self):
        self.cache_manager.load_external_assets()

    def set_startup_warmup_active(self, active: bool) -> None:
        self._startup_warmup_active = bool(active)

    def reset_after_warmup(self) -> None:
        reset_after_warmup = getattr(self.runtime_state, "reset_after_warmup", None)
        if callable(reset_after_warmup):
            reset_after_warmup()
        else:
            reset_cache = getattr(self.cache_manager, "reset_after_warmup", None)
            if callable(reset_cache):
                reset_cache()
            else:
                reset_prefix_cache = getattr(self.cache_manager, "reset_prefix_cache", None)
                if callable(reset_prefix_cache):
                    reset_prefix_cache()

        if env_is_one("SPARSEENGINE_DELTAKV_CLEAR_GRAPHS_AFTER_WARMUP"):
            self.decode_graph_runner.clear_captured_graphs()
        if env_is_one("SPARSEENGINE_DELTAKV_CLEAR_ATTN_SCORE_BUFFERS_AFTER_WARMUP"):
            self.sparse_controller.clear_decode_attn_score_buffers()

    def log_operator_implementations(self) -> None:
        if self.parallel_context.world_rank == 0:
            operator_registry.log_operator_implementations()

    def operator_runtime_stats(self) -> list[dict[str, object]] | None:
        local_error: BaseException | None = None
        local_stats = None
        try:
            local_stats = {
                "world_rank": int(self.parallel_context.world_rank),
                "bindings": operator_registry.operator_binding_reports(),
                "operators": operator_registry.operator_runtime_stats(),
                "moe_communication": self.collective_runtime.moe_transport_stats(),
                "async_execution": self._async_execution.stats() if hasattr(self, "_async_execution") else None,
            }
        except BaseException as exc:
            local_error = exc
        self._sync_tp_rpc_status("operator_runtime_stats", local_error)
        if local_error is not None:
            raise local_error
        if self.parallel_context.attn_tp_size == 1:
            return [local_stats]
        stats = [None] * self.parallel_context.attn_tp_size
        dist.all_gather_object(
            stats,
            local_stats,
            group=self.parallel_context.attn_tp.process_group,
        )
        return stats if self.parallel_context.attn_tp_rank == 0 else None

    def warmup_moe_workspace(self, num_tokens: int) -> None:
        warmup_moe = getattr(self.model, "warmup_moe", None)
        if not callable(warmup_moe):
            raise RuntimeError(
                f"Model {type(self.model).__name__} does not provide warmup_moe()."
            )
        warmup_moe(num_tokens=int(num_tokens))

    def _assert_cache_release(self, seq_ids) -> None:
        # Terminal/control path only; never add a synchronization to decode.

        if device_runtime.is_stream_capturing():
            raise RuntimeError("Cache ownership cannot change during graph capture.")
        asynchronous = getattr(self, "_async_execution", None)
        if asynchronous is not None:
            asynchronous.assert_releasable(seq_ids)
        self._join_speculative_write(release=True)

    def free_slots(self, seq_id: int):
        """通知 CacheManager 释放该序列占用的物理显存位子"""
        self._assert_cache_release((seq_id,))
        with profiler.record("model_free_slots"):
            if debug_slots_enabled():
                before = self.cache_manager.free_slot_stats()
                logger.info("model_runner.free_slots seq_id={} before={}", seq_id, before)
            self._release_runtime_slots_once(seq_id)
            if hasattr(self, "_async_execution"):
                self._async_execution.forget([seq_id])
            self.multimodal_runtime.free(seq_id)
            if debug_slots_enabled():
                after = self.cache_manager.free_slot_stats()
                logger.info("model_runner.free_slots seq_id={} after={}", seq_id, after)

    def free_slots_batch(self, seq_ids: list[int]):
        """Release cache slots for a batch of finished/preempted sequences."""
        with profiler.record("model_free_slots_batch"):
            seq_ids = [int(seq_id) for seq_id in seq_ids]
            if not seq_ids:
                return
            self._assert_cache_release(seq_ids)
            if debug_slots_enabled():
                before = self.cache_manager.free_slot_stats()
                logger.info("model_runner.free_slots_batch seq_ids={} before={}", seq_ids, before)
            for seq_id in seq_ids:
                self._release_runtime_slots_once(seq_id)
            if hasattr(self, "_async_execution"):
                self._async_execution.forget(seq_ids)
            if debug_slots_enabled():
                after = self.cache_manager.free_slot_stats()
                logger.info("model_runner.free_slots_batch seq_ids={} after={}", seq_ids, after)

    def finish_slots_batch(self, seq_ids: list[int]):
        self.free_slots_batch(seq_ids)
        self.multimodal_runtime.free_batch(seq_ids)

    def _release_runtime_slots_once(self, seq_id: int) -> None:
        states = getattr(self, "_slot_release_states", None)
        if states is None:
            states = {}
            self._slot_release_states = states
        state = states.get(int(seq_id))
        if state == "released":
            return
        if state == "failed":
            raise RuntimeError(
                "Cache release previously failed on this worker after its mutation "
                f"boundary became unknown; restart the worker before reusing seq_id={seq_id}."
            )
        try:
            self.runtime_state.free_seq(int(seq_id))
        except BaseException:
            states[int(seq_id)] = "failed"
            raise
        states[int(seq_id)] = "released"
        controller = getattr(self, "speculative_controller", None)
        if controller is not None:
            controller.on_sequence_finished(seq_id)

    def commit_slot_releases(self, seq_ids: list[int]) -> None:
        states = getattr(self, "_slot_release_states", None)
        if states is None:
            return
        for seq_id in seq_ids:
            states.pop(int(seq_id), None)

    def free_multimodal(self, seq_id: int):
        self.multimodal_runtime.free(seq_id)

    def register_multimodal_shared(
        self,
        seq_id: int,
        input_ids: list[int],
        shared_name: str,
        payload_size: int,
    ) -> int:
        payload_shm = SharedMemory(name=shared_name)
        try:
            tensors = pickle.loads(bytes(payload_shm.buf[: int(payload_size)]))
        finally:
            payload_shm.close()
        return self.multimodal_runtime.register(seq_id, input_ids, tensors)

    def chain_admission_plan(
        self,
        chain_id: str,
        seq_id: int,
        token_ids: list[int],
    ) -> ChainAdmissionPlan:
        return self.runtime_state.chain_admission_plan(
            chain_id,
            seq_id,
            token_ids,
        )

    def chain_apply_admission(
        self,
        plan: ChainAdmissionPlan,
    ) -> dict[str, object]:
        coordinator = self.runtime_state.chain_cache_coordinator
        seq_ids = [plan.seq_id]
        if coordinator is not None:
            seq_ids.extend(coordinator.index.lookup(cid).seq_id
                           for cid in (*plan.victim_chain_ids, *plan.demote_chain_ids))
        self._assert_cache_release(seq_ids)
        return self.runtime_state.chain_apply_admission(plan)

    def chain_validate_admission_plan(
        self,
        plan: ChainAdmissionPlan,
        input_token_count: int,
        input_prefix_digest: bytes,
    ) -> ChainAdmissionPlan:
        return self.runtime_state.chain_validate_admission_plan(
            plan,
            input_token_count,
            input_prefix_digest,
        )

    def chain_reclaim_idle(
        self, chain_id: str, expected_seq_id: int, demote: bool,
    ) -> dict[str, object]:
        self._assert_cache_release((expected_seq_id,))
        return self.runtime_state.chain_reclaim_idle(chain_id, expected_seq_id, demote)

    def chain_finish(
        self,
        chain_id: str,
        seq_id: int,
        processed_token_digest: bytes,
        processed_token_count: int,
    ) -> dict[str, object]:
        self._assert_cache_release((seq_id,))
        return self.runtime_state.chain_finish(
            chain_id,
            seq_id,
            processed_token_digest,
            processed_token_count,
        )

    def chain_invalidate(
        self,
        chain_id: str,
        expected_seq_id: int | None = None,
    ) -> dict[str, object]:
        coordinator = self.runtime_state.chain_cache_coordinator
        if coordinator is not None:
            self._assert_cache_release((coordinator.index.lookup(str(chain_id)).seq_id,))
        return self.runtime_state.chain_invalidate(
            chain_id,
            expected_seq_id=expected_seq_id,
        )

    def set_tokenizer_metadata(
        self,
        delimiter_token_ids: list[int],
        non_execution_token_ids: list[int] | None = None,
        auxiliary_prefill_token_ids: dict[str, list[int]] | None = None,
    ):
        self._auxiliary_prefill_token_ids = dict(auxiliary_prefill_token_ids or {})
        self._tokenizer_metadata = (
            tuple(int(x) for x in delimiter_token_ids),
            (
                None
                if non_execution_token_ids is None
                else tuple(int(x) for x in non_execution_token_ids)
            ),
        )
        self._restore_tokenizer_metadata()

    def _restore_tokenizer_metadata(self) -> None:
        metadata = getattr(self, "_tokenizer_metadata", None)
        if metadata is None:
            return
        setter = getattr(self.sparse_controller, "set_tokenizer_metadata", None)
        if setter is not None:
            delimiter_token_ids, non_execution_token_ids = metadata
            setter(
                auxiliary_prefill_token_ids=getattr(self, "_auxiliary_prefill_token_ids", {}),
                delimiter_token_ids=list(delimiter_token_ids),
                non_execution_token_ids=(
                    None
                    if non_execution_token_ids is None
                    else list(non_execution_token_ids)
                ),
            )

    def _run_auxiliary_prefill(self, request: AuxiliaryPrefillRequest) -> None:
        # Keep business sampling, token history and completion state untouched.
        seq = copy.copy(request.seq)
        seq.token_ids = list(request.token_ids)
        seq.num_tokens = seq.num_prompt_tokens = request.prefix_len + len(seq.token_ids)
        seq.num_prefilled_tokens = int(request.prefix_len)
        seq.current_chunk_size = len(request.token_ids)
        context = get_context()
        saved_context = vars(context).copy()
        try:
            input_ids, positions = self.prepare_step([seq], True)
            context.sparse_controller = self.sparse_controller
            self.sparse_controller.prepare_forward([seq], True)
            self.model(input_ids, positions)
        finally:
            vars(context).clear()
            vars(context).update(saved_context)

    def prefix_cache_inspect(
        self,
        token_ids: list[int],
        include_subtree: bool = False,
    ) -> dict[str, object]:
        return self.runtime_state.prefix_cache_inspect(
            [int(token_id) for token_id in token_ids],
            include_subtree=bool(include_subtree),
        )

    def refresh_prefix_cache_hit(
        self, seq: Sequence, lookup_batch: tuple[bool, bool] | None = None,
    ) -> dict[str, object]:
        if lookup_batch is not None:
            first, last = lookup_batch
            with self.runtime_state.prefix_cache_lookup_batch(first=first, last=last):
                return self.refresh_prefix_cache_hit(seq)
        self.runtime_state.refresh_prefix_cache_hit(seq)
        return {
            "enabled": bool(seq.prefix_cache_enabled),
            "hit_len": int(seq.prefix_cache_hit_len),
            "hit_block_count": int(seq.prefix_cache_hit_block_count),
            "hit_last_block_id": seq.prefix_cache_hit_last_block_id,
            "block_size": int(seq.prefix_cache_block_size),
            "method": str(seq.prefix_cache_method),
        }

    def refresh_prefix_cache_hits(
        self, seqs: list[Sequence], lookup_batch: tuple[bool, bool] = (True, True),
    ) -> list[dict[str, object]]:
        first, last = lookup_batch
        with self.runtime_state.prefix_cache_lookup_batch(first=first, last=last):
            return [self.refresh_prefix_cache_hit(seq) for seq in seqs]

    def prefix_cache_match(self, token_ids: list[int]) -> dict[str, object]:
        return self.runtime_state.prefix_cache_match(
            [int(token_id) for token_id in token_ids],
        )

    def prefix_cache_delete_subtree(self, token_ids: list[int]) -> dict[str, object]:
        return self.runtime_state.prefix_cache_delete_subtree(
            [int(token_id) for token_id in token_ids],
        )

    def prefix_cache_set_eviction_priority(
        self,
        token_ids: list[int],
        priority: int,
    ) -> dict[str, object]:
        return self.runtime_state.prefix_cache_set_eviction_priority(
            [int(token_id) for token_id in token_ids],
            priority=int(priority),
        )

    @cpu_timing.timed
    def _prefix_prune_score_forward(
        self,
        *,
        token_ids: list[int],
        prefix_hit_len: int,
        protected_prefix_len: int,
        candidate_start: int,
        temp_seq_id: int,
        protected_token_ids: list[int] | None = None,
    ) -> torch.Tensor:
        return prefix_prune_executor._prefix_prune_score_forward(
            self, token_ids=token_ids, prefix_hit_len=prefix_hit_len,
            protected_prefix_len=protected_prefix_len, candidate_start=candidate_start,
            temp_seq_id=temp_seq_id, protected_token_ids=protected_token_ids,
        )

    @cpu_timing.timed
    def _prefix_prune_score_forward_batch(self, requests) -> list[torch.Tensor]:
        return prefix_prune_executor._prefix_prune_score_forward_batch(self, requests)

    @torch.no_grad()
    @cpu_timing.timed
    def prefix_cache_prune(
        self,
        token_ids: list[int],
        range_start: int | None = None,
        range_end: int | None = None,
        keep_tokens: int | None = None,
        policy: str | None = None,
        prune_id: str = "",
        allow_recompress: bool = False,
        observation_tokens: int = 64,
        score_chunk_size: int = 2048,
        prev_postfix_size: int = 64,
        kvzip_replay_prefix_ids: list[int] | None = None,
        temp_seq_id: int = -1,
        ranges: list[tuple[int, int]] | None = None,
    ) -> dict[str, object]:
        return prefix_prune_executor.prefix_cache_prune(
            self, token_ids, range_start, range_end, keep_tokens, policy, prune_id,
            allow_recompress, observation_tokens, score_chunk_size, prev_postfix_size,
            kvzip_replay_prefix_ids, temp_seq_id, ranges, prune_batch=ModelRunner.prefix_cache_prune_batch,
        )

    @torch.no_grad()
    @cpu_timing.timed
    def prefix_cache_prune_batch(self, jobs, replay_prefix):
        return prefix_prune_executor.prefix_cache_prune_batch(self, jobs, replay_prefix)

    def prefix_cache_prune_batch_start(self, jobs, replay_prefix):
        return prefix_prune_executor.prefix_cache_prune_batch_start(self, jobs, replay_prefix)

    @torch.no_grad()
    def prefix_cache_prune_batch_step(self):
        return prefix_prune_executor.prefix_cache_prune_batch_step(self)

    def prefix_cache_prune_batch_abort(self):
        return prefix_prune_executor.prefix_cache_prune_batch_abort(self)

    def _prefix_cache_prune_batch_iter(self, jobs, replay_prefix):
        return prefix_prune_executor._prefix_cache_prune_batch_iter(self, jobs, replay_prefix)

    def debug_sparse_state_summary(self) -> dict[str, object]:
        return runner_diagnostics.debug_sparse_state_summary(self)

    def debug_last_logits_cpu(self) -> torch.Tensor | None:
        return runner_diagnostics.debug_last_logits_cpu(self)

    def debug_hidden_states_cpu(self) -> dict[int, torch.Tensor] | None:
        return runner_diagnostics.debug_hidden_states_cpu(self)

    def debug_moe_states_cpu(self) -> dict[int, dict[str, torch.Tensor]] | None:
        return runner_diagnostics.debug_moe_states_cpu(self)

    def _debug_float_error_from_tp_leader(
        self,
        tensor: torch.Tensor,
        *,
        atol: float,
        rtol: float,
    ) -> tuple[float, float]:
        return runner_diagnostics._debug_float_error_from_tp_leader(self, tensor, atol=atol, rtol=rtol)

    def _debug_any_mismatch_from_tp_leader(self, tensor: torch.Tensor) -> bool:
        return runner_diagnostics._debug_any_mismatch_from_tp_leader(self, tensor)

    def debug_replica_consistency(self) -> dict[str, object] | None:
        return runner_diagnostics.debug_replica_consistency(self)

    def debug_sparse_state_summaries(self, synchronize: bool = False) -> list[dict[str, object]] | None:
        return runner_diagnostics.debug_sparse_state_summaries(self, synchronize)

    @cpu_timing.timed
    def prepare_step(
        self, seqs: list[Sequence], is_prefill: bool, *, moe_token_metadata=(None, None)
    ):
        """准备前向上下文并设置 Context"""
        input_ids, positions, cu_seqlens_q = self.runtime_state.prepare_step(seqs, is_prefill)
        set_context(
            is_prefill,
            cu_seqlens_q=cu_seqlens_q,
            cache_manager=self.cache_manager,
            seqs=seqs,
            recurrent_state_manager=self.recurrent_state_manager,
            moe_token_metadata=moe_token_metadata,
        )
        (
            self._prefill_inputs_embeds,
            positions,
            self._prefill_multimodal_mask,
        ) = self.multimodal_runtime.prepare(seqs, input_ids, positions, is_prefill)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        """准备采样超参数"""
        size = len(seqs)
        buffers = getattr(self, "_sampling_buffers", None)
        upload_done = getattr(self, "_sampling_upload_done", None)
        if getattr(self, "_async_submitting", False):
            buffers = None
            upload_done = None
        if upload_done is not None:
            upload_done.synchronize()
        if buffers is None or buffers[0].shape[1] < size:
            capacity = max(1, 1 << (size - 1).bit_length())
            pin_memory = torch.device(self.device).type == "cuda" and self.platform.supports_pin_memory()
            host_float = torch.zeros((2, capacity), dtype=torch.float32, pin_memory=pin_memory)
            host_int = torch.empty(capacity, dtype=torch.int64, pin_memory=pin_memory)
            buffers = (
                host_float, host_int,
                torch.empty_like(host_float, device=self.device),
                torch.empty_like(host_int, device=self.device),
            )
            self._sampling_buffers = buffers
        host_float, host_int, device_float, device_int = buffers
        host_float.numpy()[0, :size] = [seq.temperature for seq in seqs]
        host_float.numpy()[1, :size] = [seq.top_p for seq in seqs]
        host_int.numpy()[:size] = [seq.top_k for seq in seqs]
        non_blocking = host_float.is_pinned()
        device_float.copy_(host_float, non_blocking=non_blocking)
        device_int[:size].copy_(host_int[:size], non_blocking=non_blocking)
        if non_blocking:
            # The next call may overwrite host storage only after DMA completes.
            if upload_done is None:
                upload_done = torch.cuda.Event()
                self._sampling_upload_done = upload_done
            upload_done.record(torch.cuda.current_stream(self.device))
        if getattr(self, "_async_submitting", False):
            self._async_execution.keepalive.extend(buffers)
        return device_float[0, :size], device_float[1, :size], device_int[:size]

    def _auto_capture_greedy_sampling(self, seqs: list[Sequence]) -> bool:
        if any(self._has_sampling_penalty(seq) for seq in seqs):
            return False
        if not self.config.decode_graph_capture_sampling:
            return False
        if self.config.tensor_parallel_size != 1:
            return False
        if self.config.enable_prefix_caching:
            return False
        return all(
            bool(getattr(seq, "should_publish_sample", True))
            and getattr(seq, "benchmark_forced_token_ids", None) is None
            and seq.temperature <= 1e-10
            for seq in seqs
        )

    @staticmethod
    def _has_sampling_penalty(seq: Sequence) -> bool:
        return (
            float(getattr(seq, "presence_penalty", 0.0)) != 0.0
            or float(getattr(seq, "repetition_penalty", 1.0)) != 1.0
        )

    @cpu_timing.timed
    def _apply_sampling_penalties(
        self,
        logits: torch.Tensor,
        seqs: list[Sequence],
    ) -> torch.Tensor:
        if getattr(self, "_async_submitting", False):
            return self._async_execution.apply_penalties(logits, seqs)
        if not any(self._has_sampling_penalty(seq) for seq in seqs):
            return logits

        vocab_size = int(logits.shape[-1])
        presence_penalties = [
            float(getattr(seq, "presence_penalty", 0.0)) for seq in seqs
        ]
        repetition_penalties = [
            float(getattr(seq, "repetition_penalty", 1.0)) for seq in seqs
        ]
        presence_token_ids = [
            seq.presence_penalty_token_ids_tensor(
                device=logits.device,
                vocab_size=vocab_size,
            )
            if presence_penalty != 0.0
            else None
            for seq, presence_penalty in zip(seqs, presence_penalties)
        ]
        repetition_token_ids = [
            seq.repetition_penalty_token_ids_tensor(
                device=logits.device,
                vocab_size=vocab_size,
            )
            if repetition_penalty != 1.0
            else None
            for seq, repetition_penalty in zip(seqs, repetition_penalties)
        ]
        return self.sampler.apply_penalties(
            logits,
            presence_penalties=presence_penalties,
            repetition_penalties=repetition_penalties,
            presence_token_ids=presence_token_ids,
            repetition_token_ids=repetition_token_ids,
        )

    @cpu_timing.timed
    def _sample_model_outputs(
        self,
        logits: torch.Tensor,
        seqs: list[Sequence],
        graph_token_ids: torch.Tensor | None = None,
        *,
        return_device_tokens: bool = False,
    ) -> list[int] | torch.Tensor:
        """Sample only outputs that belong to live generation.

        Recompute replay forwards rebuild KV for already accepted tokens. Their
        logits must neither advance the sampling RNG nor escape to serving.
        """
        publish_indices = [
            idx
            for idx, seq in enumerate(seqs)
            if bool(getattr(seq, "should_publish_sample", True))
        ]
        token_ids = [0] * len(seqs)
        if not publish_indices:
            return torch.zeros(len(seqs), dtype=torch.long, device=logits.device) if return_device_tokens else token_ids
        if graph_token_ids is not None:
            if any(getattr(seq, "benchmark_forced_token_ids", None) is not None for seq in seqs):
                raise RuntimeError("Benchmark forced tokens require sampling outside the CUDA Graph")
            if len(publish_indices) != len(seqs):
                raise RuntimeError(
                    "CUDA graph sampling cannot mix recompute replay and live outputs."
                )
            return graph_token_ids if return_device_tokens else [int(token_id) for token_id in graph_token_ids.tolist()]

        # Most batches publish every row. Advanced indexing would still copy
        # the entire vocabulary matrix and upload an index tensor each step.
        if len(publish_indices) == len(seqs):
            publish_seqs = seqs
            publish_logits = logits
        else:
            publish_seqs = [seqs[idx] for idx in publish_indices]
            publish_logits = logits[publish_indices]
        all_greedy = all(seq.temperature <= 1e-10 for seq in publish_seqs)
        temperatures = None
        top_ps = None
        top_ks = None
        if not all_greedy:
            temperatures, top_ps, top_ks = self.prepare_sample(publish_seqs)
        stochastic_seqs = [seq for seq in publish_seqs if seq.temperature > 1e-10]
        max_top_k = None
        if stochastic_seqs and all(
            seq.top_p == 1.0 and 0 < seq.top_k < publish_logits.shape[-1]
            for seq in stochastic_seqs
        ):
            max_top_k = max(seq.top_k for seq in stochastic_seqs)
        sampled = self.sampler(
            publish_logits,
            temperatures,
            top_ps,
            top_ks,
            all_greedy=all_greedy,
            max_top_k=max_top_k,
            all_unfiltered=not all_greedy and all(
                seq.top_p == 1.0 and (seq.top_k == 0 or seq.top_k >= publish_logits.shape[-1])
                for seq in stochastic_seqs
            ),
        )
        forced_indices = []
        forced_values = []
        from sparseengine.sampling_params import resolve_forced_completion_token

        for idx, seq in enumerate(publish_seqs):
            value = resolve_forced_completion_token(seq, logits.size(-1))
            if value is not None:
                forced_indices.append(idx)
                forced_values.append(value)
        if forced_indices:
            sampled[forced_indices] = torch.tensor(
                forced_values, dtype=sampled.dtype, device=sampled.device
            )
        if return_device_tokens:
            if len(publish_indices) == len(seqs):
                return sampled
            result = torch.zeros(len(seqs), dtype=sampled.dtype, device=sampled.device)
            result[publish_indices] = sampled
            return result
        for idx, token_id in zip(publish_indices, sampled.tolist()):
            token_ids[idx] = int(token_id)
        return token_ids

    @staticmethod
    def _mask_recompute_logprobs(
        seqs: list[Sequence],
        outputs: tuple[list[float | None], list[dict[int, float] | None]] | None,
    ):
        if outputs is None:
            return None
        if isinstance(outputs, DeviceLogprobs):
            return outputs
        token_logprobs, top_logprobs = outputs
        if token_logprobs is None or top_logprobs is None:
            return outputs
        for idx, seq in enumerate(seqs):
            if not bool(getattr(seq, "should_publish_sample", True)):
                token_logprobs[idx] = None
                top_logprobs[idx] = None
        return token_logprobs, top_logprobs

    def seal_decode_cuda_graph_startup_plan(self):
        self.collective_runtime.mark_cuda_graph_replayable()
        self.decode_graph_runner.seal_startup_plan()

    def begin_decode_cuda_graph_capture(self) -> None:
        self.collective_runtime.begin_cuda_graph_capture()

    def collect_decode_cuda_graph_metadata(self) -> None:
        self.collective_runtime.collect_local_cuda_graph_metadata()

    def exchange_decode_cuda_graph_metadata(self) -> None:
        self.collective_runtime.exchange_cuda_graph_metadata()

    def register_decode_cuda_graph_buffers(self) -> None:
        self.collective_runtime.register_cuda_graph_buffers()

    def capture_decode_cuda_graph_warmup(self, seqs: list[Sequence]) -> None:
        """Capture one planned graph without advancing scheduler sequence state."""
        try:
            if self.parallel_context.attn_dp_size > 1:
                self.decode_graph_runner.dp_batch_capacity = None
            self.decode_graph_runner.run(
                seqs,
                capture_sampling=False,
                replay_after_capture=False,
            )
            if self.parallel_context.attn_dp_size > 1:
                capacity = self.decode_graph_runner.last_state_key.batch_size
                self.capture_dp_idle_graph(capacity)
        finally:
            reset_context()

    def capture_speculative_verify_warmup(self, seqs: list[Sequence]) -> None:
        """Capture planned speculative verify CUDA Graphs and roll back dummy slots."""
        if getattr(self, "verify_graph_runner", None) is None:
            return
        from sparseengine.engine.speculative.protocol import SpeculativeProposal

        widths = self.verify_width_buckets or (
            int(self.config.resolved_num_speculative_tokens) + 1,
        )
        for width in sorted(widths, reverse=True):
            k = int(width) - 1
            dummy_proposal = SpeculativeProposal(
                draft_tokens=[[0] * k for _ in seqs],
                max_draft_tokens=k,
            )
            try:
                self.verify_graph_runner.run(
                    seqs,
                    dummy_proposal,
                    use_cuda_graph=bool(self.config.decode_graph),
                    return_hidden_states=False,
                    replay_after_capture=False,
                )
            finally:
                self.runtime_state.rollback_verify_step()
                reset_context()
        if self.draft_graph_runner is not None:
            for batch in reversed(self.draft_graph_runner.capture_sizes):
                self.draft_graph_runner.capture(batch)
        self._warmup_speculative_triton_kernels(widths)

    @torch.inference_mode()
    def _warmup_speculative_triton_kernels(self, widths) -> None:
        """Compile speculative commit/ingest/pack Triton kernels before compilation guard."""
        if self._speculative_kernels_warmed or self.device.type != "cuda":
            return
        self._speculative_kernels_warmed = True
        sorted_widths = tuple(sorted(set(int(w) for w in widths if int(w) > 1)))
        if not sorted_widths:
            return
        if self.draft_graph_runner is not None:
            from sparseengine.engine.speculative.protocol import GpuSpeculativeProposal
            from sparseengine.kernels.triton.speculative.verify_inputs import pack_verify_inputs_from_gpu

            max_w = sorted_widths[-1]
            scratch_anchors = torch.zeros((1,), dtype=torch.long, device=self.device)
            scratch_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
            scratch_drafts = torch.zeros((1, max_w - 1), dtype=torch.long, device=self.device)
            scratch_counts = torch.zeros((1,), dtype=torch.int32, device=self.device)
            for width in sorted_widths:
                in_buf = torch.empty((width,), dtype=torch.long, device=self.device)
                pos_buf = torch.empty((width,), dtype=torch.long, device=self.device)
                pack_verify_inputs_from_gpu(
                    GpuSpeculativeProposal(scratch_drafts, scratch_counts, scratch_anchors, scratch_pos, width),
                    in_buf, pos_buf,
                )
        from sparseengine.engine.speculative.gpu_rejection_sampling import warm_verify_sampling
        warm_verify_sampling(self.verify_sampling_workspace, self.dflash_draft_model,
                             self.model.lm_head, self.speculative_tp_sync, sorted_widths)
        if self.parallel_context.attn_tp_size > 1:
            from sparseengine.engine.speculative.sharded_verify import sharded_argmax

            head = self.model.lm_head
            local = head.weight.new_zeros((1, head.weight.size(0)))
            sharded_argmax(local, head.vocab_start_idx, self.parallel_context.attn_tp)
        recurrent = self.recurrent_state_manager
        if recurrent is not None and hasattr(recurrent, "verify_rows"):
            from sparseengine.kernels.triton.qwen3_5.gdn_verify_commit import (
                commit_gdn_conv_window,
                reconstruct_gdn_ssm_from_tuples,
            )

            scratch_row = torch.tensor([recurrent.scratch_row], dtype=torch.int32, device=self.device)
            zero_counts = torch.zeros((1,), dtype=torch.int32, device=self.device)
            neg_steps = torch.full((1,), -1, dtype=torch.int32, device=self.device)
            dummy_ptrs = torch.zeros((1,), dtype=torch.long, device=self.device)
            for width in sorted_widths:
                commit_gdn_conv_window(
                    recurrent.all_layer_buffers["conv_state"], recurrent.verify_raw_conv,
                    scratch_row, scratch_row, zero_counts, width=width,
                )
                reconstruct_gdn_ssm_from_tuples(
                    recurrent.all_layer_buffers["recurrent_state"], scratch_row, scratch_row, zero_counts,
                    recurrent.verify_u, recurrent.verify_k, recurrent.verify_g, width=width, steps_are_counts=True,
                )
                if getattr(self.runtime_state, "prefix_cache_coordinator", None) is not None:
                    commit_gdn_conv_window(
                        recurrent.all_layer_buffers["conv_state"], recurrent.verify_raw_conv,
                        scratch_row, scratch_row, neg_steps, width=width,
                        dst_bases=dummy_ptrs, steps_are_counts=False,
                    )
                    reconstruct_gdn_ssm_from_tuples(
                        recurrent.all_layer_buffers["recurrent_state"], scratch_row, scratch_row, neg_steps,
                        recurrent.verify_u, recurrent.verify_k, recurrent.verify_g, width=width,
                        dst_bases=dummy_ptrs,
                    )
        proposer = getattr(self, "dflash_proposer", None)
        model = getattr(self, "dflash_draft_model", None)
        store = getattr(self, "draft_kv_store", None)
        if (
            proposer is not None and model is not None and store is not None
            and getattr(model, "_all_layers_kv_weight", None) is not None
            and getattr(store, "k_cache", None) is not None
        ):
            from sparseengine.kernels.triton.speculative.draft_kv_write import (
                fused_draft_kv_write,
                prepare_draft_commit_slots,
            )

            scratch_meta = torch.tensor([[-1, 0, 0, 0]], dtype=torch.int32, device=self.device)
            kv_dim = int(model._all_layers_kv_weight.size(0))
            kv_dtype = model._all_layers_kv_weight.dtype
            for width in sorted_widths:
                positions, slots, counts = prepare_draft_commit_slots(
                    scratch_meta, store._draft_target_table(), width,
                    ring_capacity=store._draft_ring_capacity(), window=store.window_size or 0,
                )
                dummy_kv = torch.empty((width, kv_dim), dtype=kv_dtype, device=self.device)
                fused_draft_kv_write(
                    dummy_kv, model._all_layers_k_norm_weight, model.rotary_emb.inv_freq,
                    positions, slots, counts, store.k_cache, store.v_cache,
                    eps=model.rms_norm_eps, rope_scale=model.rotary_emb.attention_factor,
                )

    @torch.inference_mode()
    @cpu_timing.timed
    def run_verify_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        return_hidden_states: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        with profiler.record("model_run_verify"):
            ctx = get_context()
            hidden_states = self.model(input_ids, positions)
            logits = (self.model.lm_head.forward_local_logits(hidden_states)
                      if self.parallel_context.attn_tp_size > 1 else self.model.compute_logits(hidden_states))
            captured = (
                torch.cat(ctx.captured_hidden_states, dim=-1)
                if ctx.captured_hidden_states
                else None
            )
        return logits, (hidden_states if return_hidden_states else None), captured

    def _join_speculative_write(self, *, release=False):
        if getattr(self, "_spec_aux_pending", False):
            if release:
                self._spec_aux_done.synchronize()
            else:
                device_runtime.wait_event(self._spec_aux_done, self.device)
            self._spec_aux_pending = False

    def _publish_and_write_draft(self, seqs, proposal, hidden, packed, counts):
        allocator = getattr(self.cache_manager, "_step_host_allocator", None)
        if allocator is not None:
            host = allocator.acquire_pinned_host(tuple(packed.shape), packed.dtype)
        else:
            buf = self._spec_publish_host_buf
            if buf is None or buf.dtype != packed.dtype or buf.numel() < packed.numel():
                buf = self._spec_publish_host_buf = torch.empty(
                    packed.numel(), dtype=packed.dtype, device="cpu", pin_memory=True,
                )
            host = buf[:packed.numel()].view_as(packed)

        # All three streams consume immutable inputs until the next forward or release.
        main = device_runtime.current_stream(self.device)
        positions = proposal.positions_gpu.int()[:, None] + torch.arange(proposal.verify_width, dtype=torch.int32, device=self.device)
        counts = counts.to(torch.int32).contiguous()
        slots = self.draft_kv_store.device_verify_slots(seqs, positions, counts).int().contiguous()
        # Retirement recycles pinned staging, so the copy fence must cover
        # the upload of this ticket's draft-slot metadata too.
        verify_done = main.record_event()
        self._spec_copy_stream.wait_event(verify_done)
        with device_runtime.stream_context(self._spec_copy_stream):
            host.copy_(packed, non_blocking=True)
            copied = self._spec_copy_stream.record_event()
        self._spec_aux_stream.wait_event(verify_done)
        with device_runtime.stream_context(self._spec_aux_stream):
            try:
                for tensor in (hidden, positions, slots, counts):
                    tensor.record_stream(self._spec_aux_stream)
                self.dflash_proposer.write_verify_features(hidden, positions, slots, counts)
            finally:
                self._spec_aux_done.record(self._spec_aux_stream)
                self._spec_aux_pending = True
        packed.record_stream(self._spec_copy_stream)
        return host, copied

    @cpu_timing.timed
    def run_speculative_step(self, seqs, forced_rows=()):
        from sparseengine.engine.speculative.protocol import GpuSpeculativeProposal, VerificationOutcome

        controller = self.speculative_controller
        if controller is None:
            return None
        verify_seqs = seqs
        excluded = []
        if len(seqs) <= controller.max_batch_size:
            row_capacities = [self.runtime_state.verify_row_capacity(seq) for seq in seqs]
            if 1 in row_capacities:
                # A row with one remaining slot can consume its anchor through
                # ordinary decode while the other rows verify in parallel.
                excluded = [seq for seq, capacity in zip(seqs, row_capacities) if capacity == 1]
                verify_seqs = [seq for seq, capacity in zip(seqs, row_capacities) if capacity != 1]
        tp_sync = self.speculative_tp_sync
        self._join_speculative_write()
        proposal = controller.propose_for_batch(
            verify_seqs, reserved_decode_slots=len(excluded), forced_rows=forced_rows,
        )
        if proposal is None:
            return None
        if isinstance(proposal, GpuSpeculativeProposal):
            tp_sync.broadcast_proposal(proposal.draft_tokens_gpu, proposal.draft_counts_gpu)
        outcomes = self.run_speculative_verify(verify_seqs, proposal)
        if excluded:
            tokens, logprobs = self.run(excluded, False)
        if outcomes is not None:
            controller.record_outcomes(verify_seqs, outcomes)
            if excluded:
                by_id = {seq.seq_id: outcome for seq, outcome in zip(verify_seqs, outcomes, strict=True)}
                lps, tops = logprobs if logprobs is not None else (None, None)
                for row, seq in enumerate(excluded):
                    by_id[seq.seq_id] = VerificationOutcome(
                        [tokens[row]] if seq.should_publish_sample else [], 0, 0, 1,
                        [] if lps is None else [lps[row]], [] if tops is None else [tops[row]],
                    )
                outcomes = [by_id[seq.seq_id] for seq in seqs]
        return outcomes

    @cpu_timing.timed
    def run_speculative_verify(
        self,
        seqs: list[Sequence],
        proposal,
        *,
        return_hidden_states: bool = False,
    ):
        """Execute multi-token speculative verification, rejection sampling, and KV commit."""
        if getattr(self, "verify_graph_runner", None) is None:
            raise RuntimeError("Speculative verify runner is not initialized.")
        from sparseengine.engine.speculative.rejection_sampler import (
            verify_speculative_batch,
        )
        from sparseengine.engine.speculative.protocol import GpuSpeculativeProposal

        with profiler.record("model_run_speculative_verify"):
            committed = False
            try:
                verify_logits, verify_hidden, verify_features = self.verify_graph_runner.run(
                    seqs,
                    proposal,
                    use_cuda_graph=bool(self.config.decode_graph),
                    return_hidden_states=return_hidden_states,
                )
                early_write = (
                    isinstance(proposal, GpuSpeculativeProposal) and verify_features is not None
                    and getattr(self, "_spec_aux_stream", None) is not None
                    and all(seq.should_publish_sample for seq in seqs)
                )
                def on_publish(packed, counts, tokens):
                    return self._publish_and_write_draft(seqs, proposal, verify_features, packed, counts)

                outcomes = verify_speculative_batch(
                    seqs,
                    verify_logits,
                    proposal,
                    default_eos_token_ids=self.config.eos_token_ids,
                    workspace=self.verify_sampling_workspace, on_publish=on_publish if early_write else None,
                    tp_sync=self.speculative_tp_sync if isinstance(proposal, GpuSpeculativeProposal) else None,
                )
                if early_write:
                    outcomes = outcomes.outcomes()
                    confidence = self.dflash_proposer.confidence_scheduler
                    if confidence is not None:
                        confidence.retire_device_decision(confidence.published_width)
                retained_counts = [int(o.retained_kv_slots) for o in outcomes]
                accepted_inputs = [
                    [int(seq.decode_input_token)]
                    + [int(t) for t in o.emitted_tokens[: int(o.retained_kv_slots) - 1]]
                    for seq, o in zip(seqs, outcomes)
                ]

                def write_accepted_draft(committed_slots):
                    if early_write:
                        self.draft_kv_store.finish_verify_write(seqs, retained_counts)
                        return
                    if (
                        getattr(self, "dflash_proposer", None) is not None
                        and verify_features is not None
                    ):
                        self.dflash_proposer.ingest_verify_features(
                            seqs,
                            verify_features,
                            proposal.verify_width,
                            retained_counts,
                            committed_slots,
                        )

                self.runtime_state.commit_verify_step(
                    seqs, retained_counts, accepted_inputs,
                    write_draft=write_accepted_draft,
                )
                committed = True
                self.sparse_controller.post_forward(seqs, False)
                if return_hidden_states and verify_hidden is not None:
                    self._last_verify_hidden_states = (verify_hidden, retained_counts)
                return outcomes if self.parallel_context.attn_tp_rank == 0 else None
            finally:
                if not committed:
                    self._join_speculative_write()
                    self.runtime_state.rollback_verify_step()
                reset_context()

    def _forward_dp_idle(self) -> None:
        # No fabricated request or KV row: idle replicas execute only the
        # expert transport/compute schedule, with zero owner-local tokens.
        hidden = torch.empty(
            (0, int(self.config.hf_config.hidden_size)),
            dtype=self.config.hf_config.dtype, device=self.device,
        )
        self.model.forward_idle_experts(hidden)

    def capture_dp_idle_graph(self, capacity: int) -> None:
        if capacity in self.dp_idle_graphs:
            return
        get_context().moe_token_capacity = capacity
        self.dp_idle_graphs[capacity] = self.decode_graph_runner.capture_idle_experts(
            self._forward_dp_idle, self.device
        )

    def submit_speculative(self, ticket, seqs):
        if not hasattr(self, "_async_execution"):
            self._async_execution = AsyncExecution(self)
        return self._async_execution.submit_speculative(ticket, seqs)

    def collect_speculative(self, ticket, discarded=()):
        return self._async_execution.collect_speculative(ticket, discarded)

    def submit_async(self, ticket: int, seqs: list[Sequence], is_prefill: bool):
        if not hasattr(self, "_async_execution"):
            self._async_execution = AsyncExecution(self)
        with profiler.record("async_submit"):
            self._async_execution.submit(ticket, seqs, is_prefill)

    def collect_async(self, ticket: int, discarded=()):
        with profiler.record("async_collect"):
            return self._async_execution.collect(ticket, discarded)

    def retire_async(self, seq_ids):
        self.finish_slots_batch(seq_ids)
        self._async_execution.forget(seq_ids)

    def run_dp_idle(self, *, use_graph: bool) -> None:
        capacity = get_context().moe_token_capacity
        if not capacity:
            return
        if use_graph:
            graph = self.dp_idle_graphs.get(capacity)
            if graph is None:
                raise RuntimeError(f"No startup-captured idle DP graph for capacity {capacity}.")
            graph.replay()
            self.dp_idle_replay_count += 1
        else:
            self._forward_dp_idle()
            self.dp_idle_eager_count += 1

    @torch.inference_mode()
    @cpu_timing.timed
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        """物理执行逻辑：统一使用 Eager 模式"""
        _stage = 'prefill' if is_prefill else 'decode'
        with profiler.record(f"model_run_model_{_stage}"):
            if is_prefill and self._prefill_inputs_embeds is not None:
                hidden_states = self.multimodal_runtime.forward(
                    input_ids,
                    positions,
                    self._prefill_inputs_embeds,
                    self._prefill_multimodal_mask,
                )
            else:
                hidden_states = self.model(input_ids, positions)
            logits = self.model.compute_logits(hidden_states)
        self._record_debug_logits(logits)
        return logits

    def _record_debug_logits(self, logits: torch.Tensor | None) -> None:
        if debug_runtime_enabled() and isinstance(logits, torch.Tensor):
            # A clone captured inside run_model keeps the capture-time value on
            # CUDA Graph replay.  Refresh outside replay so debug/validation
            # observes the business step that actually completed.
            self.debug_last_logits = logits.detach().clone()

    def run_logits_for_compare(self, seqs: list[Sequence], is_prefill: bool) -> torch.Tensor | None:
        """Debug logits-alignment path: execute one step and return rank-0 logits without sampling."""
        try:
            if is_prefill:
                ctx = get_context()
                input_ids, positions = self.prepare_step(seqs, is_prefill)
                with profiler.record("model_sparse_prepare"):
                    ctx.sparse_controller = self.sparse_controller
                    self.sparse_controller.prepare_forward(seqs, is_prefill)
                logits = self.run_model(input_ids, positions, is_prefill)
            else:
                logits = self.decode_graph_runner.run_eager_static(seqs)
            with profiler.record("model_sparse_post"):
                self.sparse_controller.post_forward(seqs, is_prefill)
            return logits if self.parallel_context.attn_tp_rank == 0 else None
        finally:
            reset_context()

    @cpu_timing.timed
    def _post_sparse_forward(self, seqs: list[Sequence], is_prefill: bool) -> None:
        # State transitions belong to this submission, before another step can
        # overwrite scores or prepare inputs from its KV allocation metadata.
        with profiler.record("model_sparse_post"):
            with profiler.record("sparse_post_forward"):
                self.sparse_controller.post_forward(seqs, is_prefill)
            with profiler.record("cache_on_forward_end"):
                self.runtime_state.on_forward_end(seqs, is_prefill)

    def _collect_logprobs(
        self,
        logits: torch.Tensor,
        token_ids: list[int] | torch.Tensor,
        seqs: list[Sequence],
    ) -> tuple[list[float | None], list[dict[int, float] | None]] | tuple[None, None]:
        if not any(seq.logprobs is not None for seq in seqs):
            return None if getattr(self, "_async_submitting", False) else (None, None)

        log_probs = torch.log_softmax(logits.float(), dim=-1)
        token_tensor = torch.as_tensor(token_ids, device=log_probs.device, dtype=torch.long)
        sampled = log_probs.gather(1, token_tensor.unsqueeze(1)).squeeze(1)
        if getattr(self, "_async_submitting", False):
            count = max(int(seq.logprobs or 0) for seq in seqs)
            if count:
                values, indices = torch.topk(log_probs, min(count, log_probs.shape[-1]), dim=-1)
                return DeviceLogprobs(sampled, values, indices)
            return DeviceLogprobs(sampled)
        sampled_logprobs: list[float | None] = sampled.detach().cpu().tolist()

        max_top_logprobs = max(int(seq.logprobs or 0) for seq in seqs)
        top_logprobs: list[dict[int, float] | None]
        if max_top_logprobs <= 0:
            top_logprobs = [None] * len(seqs)
        else:
            top_values, top_indices = torch.topk(
                log_probs,
                k=min(max_top_logprobs, log_probs.shape[-1]),
                dim=-1,
            )
            values_cpu = top_values.detach().cpu().tolist()
            indices_cpu = top_indices.detach().cpu().tolist()
            top_logprobs = []
            for row, seq in enumerate(seqs):
                requested = int(seq.logprobs or 0)
                if requested <= 0:
                    top_logprobs.append(None)
                    continue
                values = values_cpu[row][:requested]
                indices = indices_cpu[row][:requested]
                top_logprobs.append({int(token_id): float(value) for token_id, value in zip(indices, values)})
        return sampled_logprobs, top_logprobs

    @cpu_timing.timed
    def run(
        self,
        seqs: list[Sequence],
        is_prefill: bool,
    ) -> tuple[list[int], tuple[list[float | None], list[dict[int, float] | None]] | None]:
        """单步执行主逻辑"""
        asynchronous = getattr(self, "_async_execution", None)
        if asynchronous is not None and not getattr(self, "_async_submitting", False):
            asynchronous.prepare_synchronous_execution()
        dp_eager = False
        step_kwargs = {}
        if self.parallel_context.attn_dp_size > 1:
            from sparseengine.engine.dp_step import coordinate_dp_step
            dp_eager = coordinate_dp_step(self, seqs, is_prefill)
            if not seqs:
                try:
                    self.run_dp_idle(use_graph=self.config.decode_graph and not dp_eager)
                    return [], None
                finally:
                    reset_context()
            context = get_context()
            # Carry this step's DP coordination across context initialization.
            step_kwargs["moe_token_metadata"] = (
                context.moe_token_capacity, context.moe_token_sizes,
            )
        name = "model_run_prefill" if is_prefill else "model_run_decode"
        with profiler.record(name):
            in_production = (
                getattr(self, "cache_runtime_phase", "production") == "production"
                and not getattr(self, "_startup_warmup_active", False)
            )
            profile_spec_capture = bool(getattr(self, "_profile_speculative_capture", False))
            dflash_capture = getattr(self, "dflash_proposer", None) is not None and (
                in_production or profile_spec_capture
            )
            if dflash_capture:
                self._join_speculative_write()
            if not is_prefill and not dflash_capture:
                try:
                    if self.config.decode_graph and not dp_eager:
                        logits, graph_token_ids = self.decode_graph_runner.run(
                            seqs,
                            capture_sampling=self._auto_capture_greedy_sampling(seqs),
                            **step_kwargs,
                        )
                    else:
                        logits = self.decode_graph_runner.run_eager_static(seqs, **step_kwargs)
                        graph_token_ids = None
                    self._record_debug_logits(logits)
                    if self.parallel_context.attn_tp_rank != 0:
                        self._post_sparse_forward(seqs, is_prefill)
                        return None, None
                    self._post_sparse_forward(seqs, is_prefill)
                    with profiler.record("model_sampler"):
                        sampling_logits = self._apply_sampling_penalties(logits, seqs)
                        token_ids = self._sample_model_outputs(
                            sampling_logits,
                            seqs,
                            graph_token_ids=graph_token_ids,
                            return_device_tokens=True,
                        )
                    logprob_outputs = self._mask_recompute_logprobs(
                        seqs,
                        self._collect_logprobs(sampling_logits, token_ids, seqs),
                    )
                    return (token_ids if getattr(self, "_async_submitting", False) else token_ids.tolist()), logprob_outputs
                finally:
                    reset_context()

            # 1. 准备前向上下文
            ctx = get_context()
            input_ids, positions = self.prepare_step(seqs, is_prefill, **step_kwargs)
            if not is_prefill and self.recurrent_state_manager is not None:
                self.recurrent_state_manager.prepare_decode_static(
                    seqs, token_batch=len(seqs), device=self.device
                )
            if dflash_capture:
                ctx.capture_hidden_layer_ids = self.dflash_proposer.target_layer_ids
                ctx.captured_hidden_states = []
            
            # 2. 准备稀疏化状态
            with profiler.record("model_sparse_prepare"):
                ctx.sparse_controller = self.sparse_controller
                self.sparse_controller.prepare_forward(seqs, is_prefill)
            
            # 3. 前向计算
            logits = self.run_model(input_ids, positions, is_prefill)
            if dflash_capture:
                if profile_spec_capture:
                    if ctx.captured_hidden_states:
                        chunk = min(4096, int(ctx.captured_hidden_states[0].shape[0]))
                        if chunk > 0:
                            sample_pos = torch.arange(chunk, device=self.device)
                            sample_feat = torch.cat(
                                [layer[:chunk] for layer in ctx.captured_hidden_states], dim=-1
                            )
                            self.dflash_proposer.draft_model.project_context_features(
                                sample_feat, sample_pos
                            )
                            del sample_feat, sample_pos
                        ctx.captured_hidden_states.clear()
                else:
                    offsets = ctx.cu_seqlens_q.tolist() if is_prefill else list(range(len(seqs) + 1))
                    starts = [s.num_prefilled_tokens if is_prefill else s.decode_input_position for s in seqs]
                    slots = (self.cache_manager.layer_batch_state.slot_mapping
                             if self.draft_kv_store.extra_bytes_per_target_slot() else None)
                    self.dflash_proposer.ingest_features(
                        seqs, ctx.captured_hidden_states, offsets, starts, slots
                    )
                    ctx.captured_hidden_states.clear()

            # 4. Token 采样 (仅 Rank 0)
            with profiler.record("model_sampler"):
                if self.parallel_context.attn_tp_rank == 0:
                    sampling_logits = self._apply_sampling_penalties(logits, seqs)
                    token_ids = self._sample_model_outputs(sampling_logits, seqs, return_device_tokens=True)
                else:
                    sampling_logits = None
                    token_ids = None
            logprob_outputs = (
                self._mask_recompute_logprobs(
                    seqs,
                    self._collect_logprobs(sampling_logits, token_ids, seqs),
                )
                if self.parallel_context.attn_tp_rank == 0
                else None
            )

            if token_ids is not None and not getattr(self, "_async_submitting", False):
                token_ids = token_ids.tolist()

            # 5. 后置稀疏处理 (如 SnapKV 驱逐)
            self._post_sparse_forward(seqs, is_prefill)

            reset_context()
            return token_ids, logprob_outputs
