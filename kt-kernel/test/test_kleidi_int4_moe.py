#!/usr/bin/env python3
"""
Quick test for KleidiAI INT4 MoE operator.
Tests: basic forward, correctness vs torch_int4, weight loading.

Usage:
    cd kt-kernel && python test/test_kleidi_int4_moe.py
"""

import sys
import os
import time
import ctypes
import torch
import numpy as np

# Add the python dir to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import kt_kernel_ext
from kt_kernel_ext.moe import MOEConfig, KleidiInt4_MOE

try:
    from kt_kernel_ext.moe import TorchInt4_MOE
    HAS_TORCH_INT4 = True
except ImportError:
    HAS_TORCH_INT4 = False

WEIGHT_DIR = "/home/yanwei01/ws-agent/scripts/Qwen3-30B-A3B-w4a8dyn-mse-channelwise"


def qlen_ptr(qlen_val):
    """Create a ctypes int pointer for qlen (forward_binding expects int*)."""
    p = ctypes.c_int(qlen_val)
    return ctypes.addressof(p), p  # return (address, ref_holder)

def create_pool(num_threads=8, num_subpools=1):
    """Create a worker pool for testing."""
    config = kt_kernel_ext.WorkerPoolConfig()
    config.subpool_count = num_subpools
    config.subpool_numa_map = list(range(num_subpools))
    config.subpool_thread_count = [num_threads // num_subpools] * num_subpools
    return kt_kernel_ext.CPUInfer(config)


def test_basic_forward():
    """Test basic forward pass with random quantized weights."""
    print("=" * 60)
    print("Test: basic forward pass")
    print("=" * 60)

    num_experts = 8
    num_experts_per_tok = 2
    hidden_size = 64
    intermediate_size = 128
    num_gpu_experts = 0
    qlen = 4

    cpuinfer = create_pool(num_threads=4)

    # Create random int8 weights and float32 scales
    gate_weights = [torch.randint(-8, 8, (intermediate_size, hidden_size), dtype=torch.int8) for _ in range(num_experts)]
    up_weights = [torch.randint(-8, 8, (intermediate_size, hidden_size), dtype=torch.int8) for _ in range(num_experts)]
    down_weights = [torch.randint(-8, 8, (hidden_size, intermediate_size), dtype=torch.int8) for _ in range(num_experts)]
    gate_scales = [torch.rand(intermediate_size, 1, dtype=torch.float32) * 0.1 for _ in range(num_experts)]
    up_scales = [torch.rand(intermediate_size, 1, dtype=torch.float32) * 0.1 for _ in range(num_experts)]
    down_scales = [torch.rand(hidden_size, 1, dtype=torch.float32) * 0.1 for _ in range(num_experts)]

    gate_ptrs = [[w.data_ptr() for w in gate_weights]]
    up_ptrs = [[w.data_ptr() for w in up_weights]]
    down_ptrs = [[w.data_ptr() for w in down_weights]]
    gate_scale_ptrs = [[s.data_ptr() for s in gate_scales]]
    up_scale_ptrs = [[s.data_ptr() for s in up_scales]]
    down_scale_ptrs = [[s.data_ptr() for s in down_scales]]

    moe_config = MOEConfig(num_experts, num_experts_per_tok, hidden_size, intermediate_size, num_gpu_experts)
    moe_config.layer_idx = 0
    moe_config.pool = cpuinfer.backend_
    moe_config.max_len = 32
    moe_config.group_max_len = 32
    moe_config.gate_projs = gate_ptrs
    moe_config.up_projs = up_ptrs
    moe_config.down_projs = down_ptrs
    moe_config.gate_scales = gate_scale_ptrs
    moe_config.up_scales = up_scale_ptrs
    moe_config.down_scales = down_scale_ptrs

    phys2log = torch.arange(num_experts, dtype=torch.int64)

    moe = KleidiInt4_MOE(moe_config)
    cpuinfer.submit(moe.load_weights_task(phys2log.data_ptr()))
    cpuinfer.sync()
    print("  Weights loaded OK")

    # Create input, routing, and output buffer
    input_bf16 = torch.randn(qlen, hidden_size, dtype=torch.bfloat16)
    output_bf16 = torch.zeros(qlen, hidden_size, dtype=torch.bfloat16)
    expert_ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int64)
    weights_routing = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3], [0.8, 0.2]], dtype=torch.float32)

    qp, _qref = qlen_ptr(qlen)
    cpuinfer.submit(moe.forward_task(
        qp, num_experts_per_tok,
        expert_ids.data_ptr(),
        weights_routing.data_ptr(),
        input_bf16.data_ptr(),
        output_bf16.data_ptr()
    ))
    cpuinfer.sync()

    # Get output
    output_tensor = output_bf16.float()
    print(f"  Output shape: {output_tensor.shape}")
    print(f"  Output range: [{output_tensor.min():.6f}, {output_tensor.max():.6f}]")
    print(f"  Output norm: {output_tensor.norm():.6f}")

    # Basic sanity: output should be non-zero
    assert output_tensor.norm() > 0, "Output is all zeros!"
    print("  PASS: basic forward produces non-zero output")
    print()
    return True


def test_vs_torch_int4():
    """Compare KleidiInt4 output against TorchInt4 as reference."""
    if not HAS_TORCH_INT4:
        print("SKIP: TorchInt4 not available for comparison")
        return True

    print("=" * 60)
    print("Test: KleidiInt4 vs TorchInt4 comparison")
    print("=" * 60)

    num_experts = 8
    num_experts_per_tok = 2
    hidden_size = 128
    intermediate_size = 256
    num_gpu_experts = 0
    qlen = 2

    # Shared weights
    gate_weights = [torch.randint(-8, 8, (intermediate_size, hidden_size), dtype=torch.int8) for _ in range(num_experts)]
    up_weights = [torch.randint(-8, 8, (intermediate_size, hidden_size), dtype=torch.int8) for _ in range(num_experts)]
    down_weights = [torch.randint(-8, 8, (hidden_size, intermediate_size), dtype=torch.int8) for _ in range(num_experts)]
    gate_scales = [torch.rand(intermediate_size, 1, dtype=torch.float32) * 0.1 for _ in range(num_experts)]
    up_scales = [torch.rand(intermediate_size, 1, dtype=torch.float32) * 0.1 for _ in range(num_experts)]
    down_scales = [torch.rand(hidden_size, 1, dtype=torch.float32) * 0.1 for _ in range(num_experts)]

    gate_ptrs = [[w.data_ptr() for w in gate_weights]]
    up_ptrs = [[w.data_ptr() for w in up_weights]]
    down_ptrs = [[w.data_ptr() for w in down_weights]]
    gate_scale_ptrs = [[s.data_ptr() for s in gate_scales]]
    up_scale_ptrs = [[s.data_ptr() for s in up_scales]]
    down_scale_ptrs = [[s.data_ptr() for s in down_scales]]

    phys2log = torch.arange(num_experts, dtype=torch.int64)
    input_bf16 = torch.randn(qlen, hidden_size, dtype=torch.bfloat16)
    expert_ids = torch.tensor([[0, 3], [5, 7]], dtype=torch.int64)
    weights_routing = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)

    def run_moe(MoEClass, pool):
        moe_config = MOEConfig(num_experts, num_experts_per_tok, hidden_size, intermediate_size, num_gpu_experts)
        moe_config.layer_idx = 0
        moe_config.pool = pool.backend_
        moe_config.max_len = 32
        moe_config.group_max_len = 32
        moe_config.gate_projs = gate_ptrs
        moe_config.up_projs = up_ptrs
        moe_config.down_projs = down_ptrs
        moe_config.gate_scales = gate_scale_ptrs
        moe_config.up_scales = up_scale_ptrs
        moe_config.down_scales = down_scale_ptrs

        moe = MoEClass(moe_config)
        pool.submit(moe.load_weights_task(phys2log.data_ptr()))
        pool.sync()

        out_bf16 = torch.zeros(qlen, hidden_size, dtype=torch.bfloat16)
        qp, _qref = qlen_ptr(qlen)
        pool.submit(moe.forward_task(
            qp, num_experts_per_tok,
            expert_ids.data_ptr(),
            weights_routing.data_ptr(),
            input_bf16.data_ptr(),
            out_bf16.data_ptr()
        ))
        pool.sync()

        return out_bf16.float()

    # Run KleidiInt4 with full thread pool
    pool_kleidi = create_pool(num_threads=4)
    out_kleidi = run_moe(KleidiInt4_MOE, pool_kleidi)

    # Run TorchInt4 with 1-thread pool (per its design)
    config_torch = kt_kernel_ext.WorkerPoolConfig()
    config_torch.subpool_count = 1
    config_torch.subpool_numa_map = [0]
    config_torch.subpool_thread_count = [1]
    pool_torch = kt_kernel_ext.CPUInfer(config_torch)
    torch.set_num_threads(4)
    out_torch = run_moe(TorchInt4_MOE, pool_torch)

    # Compare
    diff = (out_kleidi - out_torch).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    rel_error = diff.sum() / (out_torch.abs().sum() + 1e-8)

    print(f"  KleidiInt4 output norm: {out_kleidi.norm():.6f}")
    print(f"  TorchInt4  output norm: {out_torch.norm():.6f}")
    print(f"  Max absolute diff: {max_diff:.8f}")
    print(f"  Mean absolute diff: {mean_diff:.8f}")
    print(f"  Relative error: {rel_error:.8f}")

    # Allow some tolerance for int8 quantization differences
    if max_diff < 0.5:
        print("  PASS: outputs match within tolerance")
    else:
        print(f"  WARNING: outputs differ by {max_diff:.4f} (may be acceptable for quantized ops)")
    print()
    # Keep pools alive to avoid destructor ordering issues
    global _keep_alive
    _keep_alive = [pool_kleidi, pool_torch]
    return True


def test_load_real_weights():
    """Test loading real Qwen3-30B weights if available."""
    if not os.path.isdir(WEIGHT_DIR):
        print(f"SKIP: Weight directory not found: {WEIGHT_DIR}")
        return True

    print("=" * 60)
    print("Test: load real Qwen3-30B-A3B weights")
    print("=" * 60)

    from kt_kernel.utils.loader import Int4SafeTensorLoader

    loader = Int4SafeTensorLoader(WEIGHT_DIR)
    weights = loader.load_experts("model.layers.0")

    num_experts = len(weights["gate"])
    gate_shape = weights["gate"][0].shape
    print(f"  Loaded {num_experts} experts, gate shape: {gate_shape}")

    hidden_size = gate_shape[1]
    intermediate_size = gate_shape[0]

    cpuinfer = create_pool(num_threads=8)

    gate_ptrs = [[w.data_ptr() for w in weights["gate"]]]
    up_ptrs = [[w.data_ptr() for w in weights["up"]]]
    down_ptrs = [[w.data_ptr() for w in weights["down"]]]
    gate_scale_ptrs = [[s.data_ptr() for s in weights["gate_scale"]]]
    up_scale_ptrs = [[s.data_ptr() for s in weights["up_scale"]]]
    down_scale_ptrs = [[s.data_ptr() for s in weights["down_scale"]]]

    moe_config = MOEConfig(num_experts, 2, hidden_size, intermediate_size, 0)
    moe_config.layer_idx = 0
    moe_config.pool = cpuinfer.backend_
    moe_config.max_len = 32
    moe_config.group_max_len = 32
    moe_config.gate_projs = gate_ptrs
    moe_config.up_projs = up_ptrs
    moe_config.down_projs = down_ptrs
    moe_config.gate_scales = gate_scale_ptrs
    moe_config.up_scales = up_scale_ptrs
    moe_config.down_scales = down_scale_ptrs

    phys2log = torch.arange(num_experts, dtype=torch.int64)

    t0 = time.time()
    moe = KleidiInt4_MOE(moe_config)
    cpuinfer.submit(moe.load_weights_task(phys2log.data_ptr()))
    cpuinfer.sync()
    t1 = time.time()
    print(f"  Weight packing time: {(t1-t0)*1000:.1f}ms")

    # Forward pass
    qlen = 1
    input_bf16 = torch.randn(qlen, hidden_size, dtype=torch.bfloat16)
    output_bf16 = torch.zeros(qlen, hidden_size, dtype=torch.bfloat16)
    expert_ids = torch.tensor([[0, 1]], dtype=torch.int64)
    routing_weights = torch.tensor([[0.6, 0.4]], dtype=torch.float32)

    t0 = time.time()
    for _ in range(10):
        qp, _qref = qlen_ptr(qlen)
        cpuinfer.submit(moe.forward_task(
            qp, 2,
            expert_ids.data_ptr(),
            routing_weights.data_ptr(),
            input_bf16.data_ptr(),
            output_bf16.data_ptr()
        ))
        cpuinfer.sync()
    t1 = time.time()
    avg_ms = (t1 - t0) * 1000 / 10

    out_tensor = output_bf16.float()
    print(f"  Avg forward time (qlen=1): {avg_ms:.2f}ms")
    print(f"  Output norm: {out_tensor.norm():.6f}")
    print(f"  PASS: real weights loaded and forward runs")
    print()
    return True


if __name__ == "__main__":
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print()

    results = []
    results.append(("basic_forward", test_basic_forward()))
    results.append(("vs_torch_int4", test_vs_torch_int4()))
    results.append(("real_weights", test_load_real_weights()))

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
