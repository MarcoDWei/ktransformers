"""
KleidiAI INT4 MoE wrapper implementation.

Uses KleidiAI micro-kernels directly with kt-kernel's work-stealing thread pool,
bypassing ATen's OpenMP-based parallelism. This gives Llamafile-style fine-grained
parallelism for INT4 quantized MoE inference.

Key difference from TorchInt4MoEWrapper:
- Uses FULL kt-kernel thread pool (not 1-thread dispatch-only mode)
- Does NOT set torch.set_num_threads (KleidiAI kernels don't use ATen threading)
- All parallelism happens via do_work_stealing_job inside C++
"""

import os
import torch
from typing import List, Optional

from ..experts_base import BaseMoEWrapper
from .loader import Int4SafeTensorLoader
from kt_kernel_ext.moe import MOEConfig

try:
    from kt_kernel_ext.moe import KleidiInt4_MOE

    _HAS_KLEIDI_INT4_SUPPORT = True
except (ImportError, AttributeError):
    _HAS_KLEIDI_INT4_SUPPORT = False
    KleidiInt4_MOE = None

class KleidiInt4MoEWrapper(BaseMoEWrapper):
    """
    KleidiAI INT4-based MoE wrapper.
    Uses raw KleidiAI NEON DOTPROD/I8MM micro-kernels with kt-kernel's
    work-stealing thread pool for zero-overhead parallelism.
    """

    _int4_loader_instance = None

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        num_experts_per_tok: int,
        hidden_size: int,
        moe_intermediate_size: int,
        gpu_experts_mask: Optional[torch.Tensor] = None,
        cpuinfer_threads: int = 32,
        threadpool_count: int = 2,
        weight_path: str = "",
        chunked_prefill_size: int = 512,
        cpu_save: bool = False,
        max_deferred_experts_per_token: Optional[int] = None,
        method: str = "KLEIDIINT4",
        group_size: int = 128,
        numa_nodes: Optional[List[int]] = None,
    ):
        if not _HAS_KLEIDI_INT4_SUPPORT:
            raise RuntimeError(
                "KleidiAI INT4 backend not available. kt_kernel_ext was not compiled with USE_TORCH_INT4.\n"
                "Please recompile with -DKTRANSFORMERS_USE_TORCH_INT4=ON."
            )

        # For KleidiInt4, we use the FULL kt-kernel thread pool.
        # All parallelism is done via do_work_stealing_job inside C++,
        # not ATen's at::parallel_for. No need to minimize the pool.

        super().__init__(
            layer_idx=layer_idx,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            gpu_experts_mask=gpu_experts_mask,
            cpuinfer_threads=cpuinfer_threads,
            threadpool_count=threadpool_count,
            weight_path=weight_path,
            chunked_prefill_size=chunked_prefill_size,
            cpu_save=cpu_save,
            max_deferred_experts_per_token=max_deferred_experts_per_token,
            method=method,
            numa_nodes=numa_nodes,
        )

        self.group_size = group_size

        if KleidiInt4MoEWrapper._int4_loader_instance is None:
            KleidiInt4MoEWrapper._int4_loader_instance = Int4SafeTensorLoader(weight_path)
        self.int4_loader = KleidiInt4MoEWrapper._int4_loader_instance

        self.gate_weights = None
        self.up_weights = None
        self.down_weights = None
        self.gate_scales = None
        self.up_scales = None
        self.down_scales = None

    def load_weights_from_tensors(
        self,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        physical_to_logical_map_cpu: torch.Tensor,
    ):
        """Load and quantize weights from BF16/FP16 tensors (online quantization)."""
        self.gate_proj_bf16 = gate_proj.contiguous()
        self.up_proj_bf16 = up_proj.contiguous()
        self.down_proj_bf16 = down_proj.contiguous()

        moe_config = MOEConfig(
            self.num_experts,
            self.num_experts_per_tok,
            self.hidden_size,
            self.moe_intermediate_size,
            self.num_gpu_experts,
        )
        moe_config.layer_idx = self.layer_idx
        moe_config.pool = self.cpu_infer.backend_
        moe_config.max_len = self.chunked_prefill_size
        moe_config.group_max_len = max(1, int(self.chunked_prefill_size))

        moe_config.gate_proj = self.gate_proj_bf16.data_ptr()
        moe_config.up_proj = self.up_proj_bf16.data_ptr()
        moe_config.down_proj = self.down_proj_bf16.data_ptr()

        moe_config.quant_config.bits = 4
        moe_config.quant_config.group_size = self.group_size
        moe_config.quant_config.zero_point = False

        moe_config.save = True
        moe_config.load = False

        self.moe = KleidiInt4_MOE(moe_config)

        self.cpu_infer.submit(self.moe.load_weights_task(physical_to_logical_map_cpu.data_ptr()))
        self.cpu_infer.sync()

    def load_weights(self, physical_to_logical_map_cpu: torch.Tensor):
        """Load pre-quantized int4 weights from safetensor files."""

        base_key = f"model.layers.{self.layer_idx}"
        weights = self.int4_loader.load_experts(base_key)

        self.gate_weights = weights["gate"]
        self.up_weights = weights["up"]
        self.down_weights = weights["down"]
        self.gate_scales = weights["gate_scale"]
        self.up_scales = weights["up_scale"]
        self.down_scales = weights["down_scale"]

        gate_ptrs = [[t.data_ptr() for t in self.gate_weights]]
        up_ptrs = [[t.data_ptr() for t in self.up_weights]]
        down_ptrs = [[t.data_ptr() for t in self.down_weights]]
        gate_scale_ptrs = [[t.data_ptr() for t in self.gate_scales]]
        up_scale_ptrs = [[t.data_ptr() for t in self.up_scales]]
        down_scale_ptrs = [[t.data_ptr() for t in self.down_scales]]

        moe_config = MOEConfig(
            self.num_experts,
            self.num_experts_per_tok,
            self.hidden_size,
            self.moe_intermediate_size,
            self.num_gpu_experts,
        )
        moe_config.layer_idx = self.layer_idx
        moe_config.pool = self.cpu_infer.backend_
        moe_config.max_len = self.chunked_prefill_size
        moe_config.group_max_len = max(1, int(self.chunked_prefill_size))

        moe_config.gate_projs = gate_ptrs
        moe_config.up_projs = up_ptrs
        moe_config.down_projs = down_ptrs
        moe_config.gate_scales = gate_scale_ptrs
        moe_config.up_scales = up_scale_ptrs
        moe_config.down_scales = down_scale_ptrs

        moe_config.quant_config.bits = 4
        moe_config.quant_config.group_size = self.group_size
        moe_config.quant_config.zero_point = False

        self.moe = KleidiInt4_MOE(moe_config)

        self.cpu_infer.submit(self.moe.load_weights_task(physical_to_logical_map_cpu.data_ptr()))
        self.cpu_infer.sync()

        del self.gate_weights
        del self.up_weights
        del self.down_weights
        del self.gate_scales
        del self.up_scales
        del self.down_scales

