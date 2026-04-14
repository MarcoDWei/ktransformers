"""
Torch INT4 MoE wrapper implementation.

This module provides a MoE wrapper that uses torch int4 quantized weights
for CPU inference, designed for CPU+GPU hybrid inference with sglang.

Weight format: safetensors with packed int4 weights and per-group scales.
Similar to the w4a8 dynamic quantization approach in vllm.
"""

import os
import torch
from typing import List, Optional

from ..experts_base import BaseMoEWrapper
from .loader import Int4SafeTensorLoader
from kt_kernel_ext.moe import MOEConfig

try:
    from kt_kernel_ext.moe import TorchInt4_MOE

    _HAS_TORCH_INT4_SUPPORT = True
except (ImportError, AttributeError):
    _HAS_TORCH_INT4_SUPPORT = False
    TorchInt4_MOE = None

class TorchInt4MoEWrapper(BaseMoEWrapper):
    """
    Torch INT4-based MoE wrapper implementation.
    Uses libtorch int4 packed quantized weights for CPU MoE inference.

    Supports loading pre-quantized int4 weights from SafeTensor format,
    or online quantization from BF16 weights.
    """

    _int4_loader_instance = None  # Singleton Int4SafeTensorLoader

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
        method: str = "TORCHINT4",
        group_size: int = 128,
        numa_nodes: Optional[List[int]] = None,
    ):
        """
        Initialize Torch INT4 MoE Wrapper.

        Args:
            layer_idx: Layer index
            num_experts: Total number of experts
            num_experts_per_tok: Number of experts per token (top-k)
            hidden_size: Hidden dimension size
            moe_intermediate_size: MoE intermediate size
            num_gpu_experts: Number of experts to run on GPU
            cpuinfer_threads: Number of CPU inference threads
            threadpool_count: Number of NUMA subpools
            weight_path: Path to int4 quantized weights (SafeTensor format)
            chunked_prefill_size: Maximum prefill chunk size
            cpu_save: Whether to perform online quantization from BF16
            max_deferred_experts_per_token: Number of experts per token to defer.
            method: Should be "TORCHINT4"
            group_size: Quantization group size (default: 128)
        """
        if not _HAS_TORCH_INT4_SUPPORT:
            raise RuntimeError(
                "Torch INT4 backend not available. kt_kernel_ext was not compiled with USE_TORCH_INT4.\n"
                "Please recompile with -DKTRANSFORMERS_USE_TORCH_INT4=ON."
            )

        # Initialize base class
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

        # Initialize Int4 loader (singleton)
        if TorchInt4MoEWrapper._int4_loader_instance is None:
            TorchInt4MoEWrapper._int4_loader_instance = Int4SafeTensorLoader(weight_path)
        self.int4_loader = TorchInt4MoEWrapper._int4_loader_instance

        # Weight storage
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
        """
        Load and quantize weights from BF16/FP16 tensors (online quantization).

        Args:
            gate_proj: Gate projection weights [num_experts, intermediate_size, hidden_size]
            up_proj: Up projection weights [num_experts, intermediate_size, hidden_size]
            down_proj: Down projection weights [num_experts, hidden_size, intermediate_size]
            physical_to_logical_map_cpu: Mapping from physical to logical expert IDs
        """
        # Store tensors to keep them alive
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

        # Set BF16 weight pointers
        moe_config.gate_proj = self.gate_proj_bf16.data_ptr()
        moe_config.up_proj = self.up_proj_bf16.data_ptr()
        moe_config.down_proj = self.down_proj_bf16.data_ptr()

        moe_config.quant_config.bits = 4
        moe_config.quant_config.group_size = self.group_size
        moe_config.quant_config.zero_point = False

        # Enable save (online quantization) mode
        moe_config.save = True
        moe_config.load = False

        self.moe = TorchInt4_MOE(moe_config)

        # Submit quantization task
        self.cpu_infer.submit(self.moe.load_weights_task(physical_to_logical_map_cpu.data_ptr()))
        self.cpu_infer.sync()

    def load_weights(self, physical_to_logical_map_cpu: torch.Tensor):
        """
        Load pre-quantized int4 weights from safetensor files.

        Expected SafeTensor keys:
            model.layers.{layer_idx}.mlp.experts.{expert_id}.{gate,up,down}_proj.weight_packed
            model.layers.{layer_idx}.mlp.experts.{expert_id}.{gate,up,down}_proj.weight_scale

        Args:
            physical_to_logical_map_cpu: Mapping from physical to logical expert IDs
        """

        base_key = f"model.layers.{self.layer_idx}"
        weights = self.int4_loader.load_experts(base_key)

        self.gate_weights = weights["gate"]
        self.up_weights = weights["up"]
        self.down_weights = weights["down"]
        self.gate_scales = weights["gate_scale"]
        self.up_scales = weights["up_scale"]
        self.down_scales = weights["down_scale"]

        # Build pointer lists: [numa_id=0][expert_id] -> pointer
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

        # Set per-expert pointers
        moe_config.gate_projs = gate_ptrs
        moe_config.up_projs = up_ptrs
        moe_config.down_projs = down_ptrs
        moe_config.gate_scales = gate_scale_ptrs
        moe_config.up_scales = up_scale_ptrs
        moe_config.down_scales = down_scale_ptrs

        moe_config.quant_config.bits = 4
        moe_config.quant_config.group_size = self.group_size
        moe_config.quant_config.zero_point = False

        self.moe = TorchInt4_MOE(moe_config)

        self.cpu_infer.submit(self.moe.load_weights_task(physical_to_logical_map_cpu.data_ptr()))
        self.cpu_infer.sync()

        # Clean up weight storage (weights are now owned by C++ side)
        del self.gate_weights
        del self.up_weights
        del self.down_weights
        del self.gate_scales
        del self.up_scales
        del self.down_scales

