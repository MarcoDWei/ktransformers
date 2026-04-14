/**
 * @Description  : Torch INT4 MoE operator for CPU offloading.
 *                 Uses ATen's _dyn_quant_matmul_4bit for optimized int4 matmul.
 *                 Designed for CPU+GPU hybrid inference with sglang.
 *
 *                 Follows vllm's dynamic_4bit_int_moe_cpu pattern:
 *                 - Token bucketing by expert with offset table
 *                 - at::parallel_for across token-expert pairs
 *                 - ATen tensor ops for gather/scatter (index_select/index_add_)
 *
 *                 Weight storage: int8 (1 value per byte, values in [-8,7])
 *                 with channel-wise float32 scales [N, 1].
 *                 Weights are pre-packed at load time via _dyn_quant_pack_4bit_weight
 *                 for optimal inference throughput (leverages KleidiAI on AArch64).
 *
 * @Date         : 2026-03-28
 * @Version      : 0.4.0
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#ifndef CPUINFER_OPERATOR_TORCH_INT4_MOE_HPP
#define CPUINFER_OPERATOR_TORCH_INT4_MOE_HPP

#include <torch/torch.h>
#include <ATen/Parallel.h>
#include <ATen/ops/_dyn_quant_matmul_4bit.h>
#include <ATen/ops/_dyn_quant_pack_4bit_weight.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

#include "../../cpu_backend/shared_mem_buffer.h"
#include "../../cpu_backend/worker_pool.h"
#include "../common.hpp"
#include "../llamafile/conversion.h"
#include "../moe-tp.hpp"
#include "llama.cpp/ggml.h"

// Wrapper matching vllm's mm() pattern — dispatches to _dyn_quant_matmul_4bit
inline torch::Tensor dyn_quant_mm(const torch::Tensor& a,
                                   const torch::Tensor& packed_w,
                                   int64_t group_size_eff,
                                   int64_t in_features,
                                   int64_t out_features) {
  return at::_dyn_quant_matmul_4bit(a, packed_w, group_size_eff,
                                     in_features, out_features);
}

/**
 * TORCH_INT4_MOE_TP: Per-NUMA-node MoE operator using int4-quantized weights.
 *
 * Weight loading pipeline:
 *   1. Load int8 weights [N, K] and float32 scales [N, 1] from SafeTensors
 *   2. Convert int8 → unsigned int4 → nibble-pack to uint8 [N, K/2]
 *   3. Call at::_dyn_quant_pack_4bit_weight() to create optimized packed format
 *   4. Store packed weights for fast inference
 *
 * Forward uses vllm-style parallel token processing:
 *   1. Bucket tokens by expert (offset table)
 *   2. Gather all tokens via index_select
 *   3. at::parallel_for across token-expert pairs
 *   4. Scatter results via index_add_ with routing weights
 */
class TORCH_INT4_MOE_TP {
 public:
  GeneralMOEConfig config_;
  int tp_part_idx;

 private:
  // Per-expert pre-packed weights (opaque format from _dyn_quant_pack_4bit_weight)
  std::vector<torch::Tensor> gate_packed_;
  std::vector<torch::Tensor> up_packed_;
  std::vector<torch::Tensor> down_packed_;

  // Dimensions for each projection (needed by _dyn_quant_matmul_4bit)
  int gate_up_in_features_;
  int gate_up_out_features_;
  int down_in_features_;
  int down_out_features_;

 public:
  using input_t = ggml_bf16_t;
  using output_t = float;

  TORCH_INT4_MOE_TP(GeneralMOEConfig config, int tp_part_idx)
      : config_(config), tp_part_idx(tp_part_idx) {
    gate_packed_.resize(config_.expert_num);
    up_packed_.resize(config_.expert_num);
    down_packed_.resize(config_.expert_num);

    gate_up_in_features_ = config_.hidden_size;
    gate_up_out_features_ = config_.intermediate_size;
    down_in_features_ = config_.intermediate_size;
    down_out_features_ = config_.hidden_size;

  }

  /**
   * Load pre-quantized int8 weights, pack for _dyn_quant_matmul_4bit.
   */
  void load_weights(int complete_intermediate_size, int offset) {
    auto& config = config_;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config.physical_to_logical_map;
    int tp_intermediate = config.intermediate_size;

    if (config.gate_projs.empty() || config.gate_projs[0].empty()) {
      return;
    }

    int num_cpu_experts = config.expert_num - config.num_gpu_experts;

    // Parallel packing across experts — each expert is independent
    at::parallel_for(0, num_cpu_experts, /*grain_size=*/1,
        [&](int64_t begin, int64_t end) {
      for (int64_t idx = begin; idx < end; idx++) {
        int phys_id = config.num_gpu_experts + (int)idx;
        int expert_id = expert_map(physical_to_logical_map, phys_id);

        void* gate_ptr = config.gate_projs[0][phys_id];
        void* up_ptr = config.up_projs[0][phys_id];
        void* down_ptr = config.down_projs[0][phys_id];
        void* gate_scale_ptr = config.gate_scales[0][phys_id];
        void* up_scale_ptr = config.up_scales[0][phys_id];
        void* down_scale_ptr = config.down_scales[0][phys_id];

        auto gate_int8 = torch::from_blob(
            gate_ptr, {complete_intermediate_size, config.hidden_size}, torch::kInt8)
            .slice(0, offset, offset + tp_intermediate).contiguous();
        auto up_int8 = torch::from_blob(
            up_ptr, {complete_intermediate_size, config.hidden_size}, torch::kInt8)
            .slice(0, offset, offset + tp_intermediate).contiguous();
        auto down_int8 = torch::from_blob(
            down_ptr, {config.hidden_size, complete_intermediate_size}, torch::kInt8)
            .slice(1, offset, offset + tp_intermediate).contiguous();

        auto gate_scale = torch::from_blob(
            gate_scale_ptr, {complete_intermediate_size, 1}, torch::kFloat32)
            .slice(0, offset, offset + tp_intermediate).contiguous();
        auto up_scale = torch::from_blob(
            up_scale_ptr, {complete_intermediate_size, 1}, torch::kFloat32)
            .slice(0, offset, offset + tp_intermediate).contiguous();
        auto down_scale = torch::from_blob(
            down_scale_ptr, {config.hidden_size, 1}, torch::kFloat32).contiguous();

        gate_packed_[expert_id] = pack_int8_to_dyn_quant(
            gate_int8, gate_scale, tp_intermediate, config.hidden_size);
        up_packed_[expert_id] = pack_int8_to_dyn_quant(
            up_int8, up_scale, tp_intermediate, config.hidden_size);
        down_packed_[expert_id] = pack_int8_to_dyn_quant(
            down_int8, down_scale, config.hidden_size, tp_intermediate);
      }
    });

  }

  /**
   * Load and quantize BF16 weights to int4, then pack.
   */
  void load_weights_from_bf16(int complete_intermediate_size, int offset) {
    auto& config = config_;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config.physical_to_logical_map;
    int tp_intermediate = config.intermediate_size;

    auto bf16_ptr_gate = (ggml_bf16_t*)config.gate_proj;
    auto bf16_ptr_up = (ggml_bf16_t*)config.up_proj;
    auto bf16_ptr_down = (ggml_bf16_t*)config.down_proj;

    for (int phys_id = config.num_gpu_experts; phys_id < config.expert_num; phys_id++) {
      int expert_id = expert_map(physical_to_logical_map, phys_id);

      size_t gate_up_elements = (size_t)complete_intermediate_size * config.hidden_size;
      size_t down_elements = (size_t)config.hidden_size * complete_intermediate_size;

      std::vector<float> gate_fp32(gate_up_elements);
      ggml_bf16_to_fp32_row(bf16_ptr_gate + expert_id * gate_up_elements,
                            gate_fp32.data(), gate_up_elements);
      auto [gate_q, gate_s] = quantize_channelwise_int4(
          gate_fp32.data(), complete_intermediate_size, config.hidden_size);
      gate_packed_[expert_id] = pack_int8_to_dyn_quant(
          gate_q.slice(0, offset, offset + tp_intermediate).contiguous(),
          gate_s.slice(0, offset, offset + tp_intermediate).contiguous(),
          tp_intermediate, config.hidden_size);

      std::vector<float> up_fp32(gate_up_elements);
      ggml_bf16_to_fp32_row(bf16_ptr_up + expert_id * gate_up_elements,
                            up_fp32.data(), gate_up_elements);
      auto [up_q, up_s] = quantize_channelwise_int4(
          up_fp32.data(), complete_intermediate_size, config.hidden_size);
      up_packed_[expert_id] = pack_int8_to_dyn_quant(
          up_q.slice(0, offset, offset + tp_intermediate).contiguous(),
          up_s.slice(0, offset, offset + tp_intermediate).contiguous(),
          tp_intermediate, config.hidden_size);

      std::vector<float> down_fp32(down_elements);
      ggml_bf16_to_fp32_row(bf16_ptr_down + expert_id * down_elements,
                            down_fp32.data(), down_elements);
      auto [down_q, down_s] = quantize_channelwise_int4(
          down_fp32.data(), config.hidden_size, complete_intermediate_size);
      down_packed_[expert_id] = pack_int8_to_dyn_quant(
          down_q.slice(1, offset, offset + tp_intermediate).contiguous(),
          down_s.contiguous(),
          config.hidden_size, tp_intermediate);
    }
  }

  /**
   * Forward pass — expert-parallel processing.
   *
   * 1. Convert BF16 input → FP32 via ATen
   * 2. Bucket tokens by expert
   * 3. at::parallel_for across active experts (1 expert per thread)
   *    Each thread runs gate/up/down matmul single-threaded.
   *    For decode (small qlen): expert count == thread count, each GEMV
   *    runs on a dedicated core with full L1/L2 locality.
   *    Avoids nested OpenMP overhead (64-thread barriers per matmul call).
   * 4. Merge thread-local outputs into global output
   *
   * NOTE: _dyn_quant_matmul_4bit internally uses at::parallel_for,
   *       but OpenMP serializes nested parallel regions, so inner matmul
   *       runs single-threaded. This is optimal for decode (GEMV) where
   *       per-expert data fits in per-core cache.
   */
  void forward(int qlen, int k, const int64_t* expert_ids, const float* weights,
               const void* input, void* output) {
    // One-time: reset CPU affinity so that this kt-kernel worker thread
    // (and any OpenMP threads it spawns) can use all available cores.
    // kt-kernel's hwloc-based pool pins workers to specific NUMA nodes,
    // which would otherwise restrict thread scheduling.
    static std::once_flag affinity_flag;
    std::call_once(affinity_flag, []() {
#ifdef __linux__
      int nprocs = sysconf(_SC_NPROCESSORS_ONLN);
      cpu_set_t mask;
      CPU_ZERO(&mask);
      for (int i = 0; i < nprocs; i++) CPU_SET(i, &mask);
      sched_setaffinity(0, sizeof(mask), &mask);
      // Also reset affinity for existing OpenMP threads
      at::parallel_for(0, nprocs, 1, [&](int64_t, int64_t) {
        sched_setaffinity(0, sizeof(mask), &mask);
      });
#endif
    });

    auto& config = config_;
    const int64_t H = config.hidden_size;
    const int64_t I = config.intermediate_size;
    const int64_t E = config.expert_num;
    const int64_t gpu_start = config.num_gpu_experts;
    const int64_t N = (int64_t)qlen * k;
    float* out = (float*)output;

    // 1. BF16 input → FP32 tensor [qlen, H]
    auto x = torch::from_blob(const_cast<void*>(input), {(int64_t)qlen, H},
                               torch::kBFloat16).to(torch::kFloat32);

    // 2. Bucket tokens by expert
    c10::SmallVector<int64_t, 64> counts(E, 0);
    for (int64_t i = 0; i < N; i++) {
      int64_t eid = expert_ids[i];
      if (eid >= gpu_start && eid < E) counts[eid]++;
    }

    // Build per-expert token indices and routing weights
    c10::SmallVector<std::vector<int64_t>, 64> expert_token_ids(E);
    c10::SmallVector<std::vector<float>, 64> expert_routing_weights(E);
    for (int64_t e = 0; e < E; e++) {
      expert_token_ids[e].reserve(counts[e]);
      expert_routing_weights[e].reserve(counts[e]);
    }
    for (int64_t t = 0; t < qlen; t++) {
      for (int64_t j = 0; j < k; j++) {
        int64_t eid = expert_ids[t * k + j];
        if (eid >= gpu_start && eid < E) {
          expert_token_ids[eid].push_back(t);
          expert_routing_weights[eid].push_back(weights[t * k + j]);
        }
      }
    }

    // 3. Collect active experts
    std::vector<int64_t> active_experts;
    active_experts.reserve(E);
    for (int64_t e = gpu_start; e < E; e++) {
      if (!expert_token_ids[e].empty()) active_experts.push_back(e);
    }
    int64_t num_active = (int64_t)active_experts.size();

    if (num_active == 0) {
      memset(out, 0, sizeof(float) * qlen * H);
      return;
    }

    // 4. Thread-local output tensors (one per active expert → merged later)
    //    Each thread writes to its own tensor to avoid contention on index_add_.
    std::vector<torch::Tensor> local_outputs(num_active);
    std::vector<torch::Tensor> local_indices(num_active);

    // 5. Parallel expert computation: 1 expert per thread.
    //    Inner dyn_quant_mm runs single-threaded (nested OpenMP serialized)
    //    which is optimal for GEMV (decode) — full L1/L2 locality per core.
    at::parallel_for(0, num_active, /*grain_size=*/1, [&](int64_t begin, int64_t end) {
      c10::InferenceMode guard;
      for (int64_t i = begin; i < end; i++) {
        int64_t e = active_experts[i];
        int64_t te = (int64_t)expert_token_ids[e].size();

        // Gather tokens for this expert
        auto idx = torch::from_blob(expert_token_ids[e].data(), {te}, torch::kLong);
        auto x_e = x.index_select(0, idx);  // [te, H]

        // Gate: [te, I]
        auto gate_out = dyn_quant_mm(x_e, gate_packed_[e],
            gate_up_in_features_, gate_up_in_features_, gate_up_out_features_);

        // Up: [te, I]
        auto up_out = dyn_quant_mm(x_e, up_packed_[e],
            gate_up_in_features_, gate_up_in_features_, gate_up_out_features_);

        // Activation: silu(gate) * up
        gate_out = at::silu(gate_out).mul_(up_out);

        // Down: [te, H]
        auto y = dyn_quant_mm(gate_out, down_packed_[e],
            down_in_features_, down_in_features_, down_out_features_);

        // Apply routing weights
        auto rw = torch::from_blob(expert_routing_weights[e].data(), {te, 1}, torch::kFloat32);
        y.mul_(rw);

        local_outputs[i] = std::move(y);
        local_indices[i] = idx;
      }
    });

    // 6. Merge: scatter thread-local outputs → global output tensor
    auto out_tensor = torch::zeros({(int64_t)qlen, H}, torch::kFloat32);
    for (int64_t i = 0; i < num_active; i++) {
      out_tensor.index_add_(0, local_indices[i], local_outputs[i]);
    }

    memcpy(out, out_tensor.data_ptr<float>(), sizeof(float) * qlen * H);
  }

 private:
  /**
   * Convert int8 weights to nibble-packed uint8 and call _dyn_quant_pack_4bit_weight.
   *
   * @param weight_int8: [out_features, in_features] int8 (values in [-8, 7])
   * @param scale:       [out_features, 1] float32 (channel-wise)
   * @param out_features: output dimension
   * @param in_features:  input dimension
   * @return packed weights (opaque format for _dyn_quant_matmul_4bit)
   */
  static torch::Tensor pack_int8_to_dyn_quant(
      const torch::Tensor& weight_int8,
      const torch::Tensor& scale,
      int out_features,
      int in_features) {
    // Convert signed int8 [-8,7] → unsigned uint4 [0,15] → nibble-pack to uint8
    // Step 1: int8 + 8 → uint8 with values in [0, 15]
    auto weight_u8 = (weight_int8.to(torch::kInt16) + 8).to(torch::kUInt8);

    // Step 2: Nibble-pack: byte = (u8[2i+1] << 4) | u8[2i]
    // Reshape to [..., in_features/2, 2], then pack
    auto reshaped = weight_u8.reshape({out_features, in_features / 2, 2});
    auto low = reshaped.select(2, 0);   // even indices
    auto high = reshaped.select(2, 1);  // odd indices
    auto packed = (high * 16).bitwise_or_(low);  // uint8 [out_features, in_features/2]

    // Step 3: Pack with ATen for optimized layout (KleidiAI on AArch64)
    // block_size = in_features for channel-wise quantization
    return at::_dyn_quant_pack_4bit_weight(
        packed.contiguous(), scale.contiguous(),
        /*bias=*/c10::nullopt,
        /*block_size=*/in_features,
        /*in_features=*/in_features,
        /*out_features=*/out_features);
  }

  /**
   * Symmetric channel-wise INT4 quantization (for online quantization from BF16).
   *
   * @return (weights [rows, cols] int8, scales [rows, 1] float32)
   */
  static std::pair<torch::Tensor, torch::Tensor> quantize_channelwise_int4(
      const float* data, int rows, int cols) {
    torch::Tensor scales = torch::empty({rows, 1}, torch::kFloat32);
    torch::Tensor quantized = torch::empty({rows, cols}, torch::kInt8);

    float* scale_ptr = scales.data_ptr<float>();
    int8_t* q_ptr = quantized.data_ptr<int8_t>();

    for (int r = 0; r < rows; r++) {
      float amax = 0.0f;
      for (int c = 0; c < cols; c++) {
        float v = std::abs(data[r * cols + c]);
        if (v > amax) amax = v;
      }
      float s = amax / 7.0f;
      if (s == 0.0f) s = 1.0f;
      scale_ptr[r] = s;

      for (int c = 0; c < cols; c++) {
        int q = (int)std::round(data[r * cols + c] / s);
        q_ptr[r * cols + c] = (int8_t)std::max(-8, std::min(7, q));
      }
    }
    return {quantized, scales};
  }
};

// ============================================================================
// TP_MOE specialization for TORCH_INT4_MOE_TP
// ============================================================================
template <>
class TP_MOE<TORCH_INT4_MOE_TP> : public TP_MOE_Common<TORCH_INT4_MOE_TP> {
 public:
  using TP_MOE_Common<TORCH_INT4_MOE_TP>::TP_MOE_Common;

  void load_weights() {
    auto pool = this->config.pool;

    std::vector<int> tp_offsets(this->tp_count);
    int accumulated_offset = 0;
    for (int i = 0; i < this->tp_count; i++) {
      tp_offsets[i] = accumulated_offset;
      accumulated_offset += this->tp_configs[i].intermediate_size;
    }

    pool->dispense_backend()->do_numa_job([this, pool, tp_offsets](int tp_id) {
      this->tps[tp_id]->config_.physical_to_logical_map = this->config.physical_to_logical_map;
      this->tps[tp_id]->load_weights(this->config.intermediate_size, tp_offsets[tp_id]);
    });
    this->weights_loaded = true;
  }

  void load_weights_from_bf16() {
    auto pool = this->config.pool;

    std::vector<int> tp_offsets(this->tp_count);
    int accumulated_offset = 0;
    for (int i = 0; i < this->tp_count; i++) {
      tp_offsets[i] = accumulated_offset;
      accumulated_offset += this->tp_configs[i].intermediate_size;
    }

    pool->dispense_backend()->do_numa_job([this, pool, tp_offsets](int tp_id) {
      this->tps[tp_id]->config_.physical_to_logical_map = this->config.physical_to_logical_map;
      this->tps[tp_id]->load_weights_from_bf16(this->config.intermediate_size, tp_offsets[tp_id]);
    });
    this->weights_loaded = true;
  }

  void merge_results(int qlen, void* output) { merge_results(qlen, output, false); }

  void merge_results(int qlen, void* output, bool incremental) {
    auto pool = this->config.pool;
    pool->do_work_stealing_job(
        qlen, nullptr,
        [this, output, incremental](int token_nth) {
          if (incremental) {
            to_float((uint8_t*)output + token_nth * config.hidden_size *
                         ggml_type_size(GGML_TYPE_BF16) / ggml_blck_size(GGML_TYPE_BF16),
                     local_output + token_nth * config.hidden_size,
                     config.hidden_size, GGML_TYPE_BF16);
            for (int e = 0; e < config.hidden_size; e++) {
              local_output_numa[0][token_nth * config.hidden_size + e] +=
                  local_output[token_nth * config.hidden_size + e];
            }
          }
          for (int i = 1; i < tp_count; i++) {
            for (int e = 0; e < config.hidden_size; e++) {
              local_output_numa[0][token_nth * config.hidden_size + e] +=
                  local_output_numa[i][token_nth * config.hidden_size + e];
            }
          }
          from_float(local_output_numa[0] + token_nth * config.hidden_size,
                     (uint8_t*)output + token_nth * config.hidden_size *
                         ggml_type_size(GGML_TYPE_BF16) / ggml_blck_size(GGML_TYPE_BF16),
                     config.hidden_size, GGML_TYPE_BF16);
        },
        nullptr);
  }
};

#endif  // CPUINFER_OPERATOR_TORCH_INT4_MOE_HPP
