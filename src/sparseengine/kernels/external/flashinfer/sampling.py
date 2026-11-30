from functools import cache
from importlib import import_module

import torch

from sparseengine.kernels.external.flashinfer.support import flashinfer_kernel_metadata_health
from sparseengine.kernels.external.support import (
    ExternalKernelContractError,
    KernelFamilyState,
    RequiredExternalKernelFamilyError,
)


@cache
def sampling_compute_capability(device: torch.device) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device)


@cache
def resolve_flashinfer_sampling():
    health = flashinfer_kernel_metadata_health()
    if health.state is KernelFamilyState.ABSENT:
        return None
    if not health.ready:
        raise RequiredExternalKernelFamilyError(health, feature="sampling")

    top_k = import_module("flashinfer.topk").top_k
    sample = import_module("flashinfer.sampling").sampling_from_logits
    if not callable(top_k) or not callable(sample):
        raise ExternalKernelContractError(
            "flashinfer-python", "sampling", "top_k and sampling_from_logits must be callable"
        )
    return top_k, sample
