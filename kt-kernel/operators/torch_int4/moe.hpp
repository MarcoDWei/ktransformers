/**
 * @Description  : Torch INT4 MoE operator for CPU offloading.
 *                 Uses ATen's _dyn_quant_matmul_4bit for optimized int4 matmul.
 *                 Designed for CPU+GPU hybrid inference with sglang.
 *
 *                 Weight storage: int8 (1 value per byte, values in [-8,7])
 *                 with channel-wise float32 scales [N, 1].
 *                 Weights are pre-packed at load time via _dyn_quant_pack_4bit_weight
 *                 for optimal inference throughput (leverages KleidiAI on AArch64).
 *
 * @Date         : 2026-03-28
 * @Version      : 0.3.0
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#ifndef CPUINFER_OPERATOR_TORCH_INT4_MOE_HPP
#define CPUINFER_OPERATOR_TORCH_INT4_MOE_HPP

#include <torch/torch.h>
#include <ATen/ops/_dyn_quant_matmul_4bit.h>
#include <ATen/ops/_dyn_quant_pack_4bit_weight.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../../cpu_backend/shared_mem_buffer.h"
#include "../../cpu_backend/worker_pool.h"
#include "../common.hpp"
#include "../llamafile/conversion.h"
#include "../moe-tp.hpp"
#include "llama.cpp/ggml.h"

/**
 * TORCH_INT4_MOE_TP: Per-NUMA-node MoE operator using int4-quantized weights.
 *
 * Weight loading pipeline:
 *   1. Load int8 weights [N, K] and float32 scales [N, 1] from SafeTensors
 *   2. Convert int8 → unsigned int4 → nibble-pack to uint8 [N, K/2]
 *   3. Call at::_dyn_quant_pack_4bit_weight() to create optimized packed format
 *   4. Store packed weights for fast inference
 *
 * Forward computation uses at::_dyn_quant_matmul_4bit() which:
 *   - Dynamically quantizes FP32 input activations to INT8
 *   - Performs INT8×INT4 matmul with hardware acceleration (KleidiAI/AMX/VNNI)
 *   - Dequantizes and returns FP32 output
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
  // gate/up: in=hidden_size, out=intermediate_size
  // down:    in=intermediate_size, out=hidden_size
  int gate_up_in_features_;
  int gate_up_out_features_;
  int down_in_features_;
  int down_out_features_;

  // Working buffers
  std::vector<int> m_local_num_;
  std::vector<std::vector<int>> m_local_pos_;

 public:
  using input_t = ggml_bf16_t;
  using output_t = float;

  TORCH_INT4_MOE_TP(GeneralMOEConfig config, int tp_part_idx)
      : config_(config), tp_part_idx(tp_part_idx) {
    m_local_pos_.resize(config_.max_possible_qlen());
    for (int i = 0; i < config_.max_possible_qlen(); i++) {
      m_local_pos_[i].resize(config_.num_experts_per_tok);
    }
    m_local_num_.resize(config_.expert_num, 0);

    gate_packed_.resize(config_.expert_num);
    up_packed_.resize(config_.expert_num);
    down_packed_.resize(config_.expert_num);

    // These will be set during load_weights based on TP partition
    gate_up_in_features_ = config_.hidden_size;
    gate_up_out_features_ = config_.intermediate_size;
    down_in_features_ = config_.intermediate_size;
    down_out_features_ = config_.hidden_size;

  }

  /**
   * Load pre-quantized int8 weights, pack for _dyn_quant_matmul_4bit.
   *
   * Pipeline per expert:
   *   1. from_blob int8 [N, K] → TP slice → int8 [N_tp, K] or [N, K_tp]
   *   2. int8_to_packed_uint8: (int8 + 8) → uint4 → nibble-pack → uint8 [N, K/2]
   *   3. at::_dyn_quant_pack_4bit_weight(packed, scales, nullopt, block_size, K, N)
   */
  void load_weights(int complete_intermediate_size, int offset) {
    auto& config = config_;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config.physical_to_logical_map;
    int tp_intermediate = config.intermediate_size;

    for (int phys_id = config.num_gpu_experts; phys_id < config.expert_num; phys_id++) {
      int expert_id = expert_map(physical_to_logical_map, phys_id);

      if (!config.gate_projs.empty() && !config.gate_projs[0].empty()) {
        void* gate_ptr = config.gate_projs[0][phys_id];
        void* up_ptr = config.up_projs[0][phys_id];
        void* down_ptr = config.down_projs[0][phys_id];
        void* gate_scale_ptr = config.gate_scales[0][phys_id];
        void* up_scale_ptr = config.up_scales[0][phys_id];
        void* down_scale_ptr = config.down_scales[0][phys_id];

        // gate/up: [complete_intermediate_size, hidden_size] int8 → slice rows
        auto gate_int8 = torch::from_blob(
            gate_ptr, {complete_intermediate_size, config.hidden_size}, torch::kInt8)
            .slice(0, offset, offset + tp_intermediate)
            .contiguous();
        auto up_int8 = torch::from_blob(
            up_ptr, {complete_intermediate_size, config.hidden_size}, torch::kInt8)
            .slice(0, offset, offset + tp_intermediate)
            .contiguous();

        // down: [hidden_size, complete_intermediate_size] int8 → slice cols
        auto down_int8 = torch::from_blob(
            down_ptr, {config.hidden_size, complete_intermediate_size}, torch::kInt8)
            .slice(1, offset, offset + tp_intermediate)
            .contiguous();

        // gate/up scales: [complete_intermediate_size, 1] float32 → slice rows
        auto gate_scale = torch::from_blob(
            gate_scale_ptr, {complete_intermediate_size, 1}, torch::kFloat32)
            .slice(0, offset, offset + tp_intermediate)
            .contiguous();
        auto up_scale = torch::from_blob(
            up_scale_ptr, {complete_intermediate_size, 1}, torch::kFloat32)
            .slice(0, offset, offset + tp_intermediate)
            .contiguous();

        // down scales: [hidden_size, 1] float32, no TP slice
        auto down_scale = torch::from_blob(
            down_scale_ptr, {config.hidden_size, 1}, torch::kFloat32)
            .contiguous();

        // Pack weights for _dyn_quant_matmul_4bit
        // gate/up: out=tp_intermediate, in=hidden_size, block_size=hidden_size (channel-wise)
        gate_packed_[expert_id] = pack_int8_to_dyn_quant(
            gate_int8, gate_scale, tp_intermediate, config.hidden_size);
        up_packed_[expert_id] = pack_int8_to_dyn_quant(
            up_int8, up_scale, tp_intermediate, config.hidden_size);

        // down: out=hidden_size, in=tp_intermediate, block_size=tp_intermediate (channel-wise)
        down_packed_[expert_id] = pack_int8_to_dyn_quant(
            down_int8, down_scale, config.hidden_size, tp_intermediate);
      }
    }
  }

  /**
   * Load and quantize BF16 weights to int4, then pack for _dyn_quant_matmul_4bit.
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

      // Gate: bf16 → fp32 → quantize → pack
      std::vector<float> gate_fp32(gate_up_elements);
      ggml_bf16_to_fp32_row(bf16_ptr_gate + expert_id * gate_up_elements,
                            gate_fp32.data(), gate_up_elements);
      auto [gate_q, gate_s] = quantize_channelwise_int4(
          gate_fp32.data(), complete_intermediate_size, config.hidden_size);
      auto gate_q_tp = gate_q.slice(0, offset, offset + tp_intermediate).contiguous();
      auto gate_s_tp = gate_s.slice(0, offset, offset + tp_intermediate).contiguous();
      gate_packed_[expert_id] = pack_int8_to_dyn_quant(
          gate_q_tp, gate_s_tp, tp_intermediate, config.hidden_size);

      // Up: bf16 → fp32 → quantize → pack
      std::vector<float> up_fp32(gate_up_elements);
      ggml_bf16_to_fp32_row(bf16_ptr_up + expert_id * gate_up_elements,
                            up_fp32.data(), gate_up_elements);
      auto [up_q, up_s] = quantize_channelwise_int4(
          up_fp32.data(), complete_intermediate_size, config.hidden_size);
      auto up_q_tp = up_q.slice(0, offset, offset + tp_intermediate).contiguous();
      auto up_s_tp = up_s.slice(0, offset, offset + tp_intermediate).contiguous();
      up_packed_[expert_id] = pack_int8_to_dyn_quant(
          up_q_tp, up_s_tp, tp_intermediate, config.hidden_size);

      // Down: bf16 → fp32 → quantize → pack
      std::vector<float> down_fp32(down_elements);
      ggml_bf16_to_fp32_row(bf16_ptr_down + expert_id * down_elements,
                            down_fp32.data(), down_elements);
      auto [down_q, down_s] = quantize_channelwise_int4(
          down_fp32.data(), config.hidden_size, complete_intermediate_size);
      auto down_q_tp = down_q.slice(1, offset, offset + tp_intermediate).contiguous();
      auto down_s_tp = down_s.contiguous();  // [hidden_size, 1], no TP slice
      down_packed_[expert_id] = pack_int8_to_dyn_quant(
          down_q_tp, down_s_tp, config.hidden_size, tp_intermediate);
    }
  }

  /**
   * Forward pass using at::_dyn_quant_matmul_4bit.
   */
  void forward(int qlen, int k, const int64_t* expert_ids, const float* weights,
               const void* input, void* output) {
    auto& config = config_;
    float* out = (float*)output;
    const ggml_bf16_t* in_bf16 = (const ggml_bf16_t*)input;

    memset(out, 0, sizeof(float) * qlen * config.hidden_size);

    // Group tokens by expert
    std::fill(m_local_num_.begin(), m_local_num_.end(), 0);
    for (int i = 0; i < qlen; i++) {
      for (int j = 0; j < k; j++) {
        int64_t eid = expert_ids[i * k + j];
        if (eid < config.num_gpu_experts || eid >= config.expert_num || eid < 0) {
          continue;
        }
        m_local_pos_[i][j] = m_local_num_[eid];
        m_local_num_[eid]++;
      }
    }

    // Process each active expert
    for (int eid = config.num_gpu_experts; eid < config.expert_num; eid++) {
      if (m_local_num_[eid] == 0) continue;

      int m = m_local_num_[eid];

      // Gather input tokens → [m, hidden_size] fp32
      torch::Tensor expert_input = torch::empty({m, config.hidden_size}, torch::kFloat32);
      float* expert_input_ptr = expert_input.data_ptr<float>();

      int idx = 0;
      for (int i = 0; i < qlen && idx < m; i++) {
        for (int j = 0; j < k; j++) {
          if (expert_ids[i * k + j] == eid) {
            ggml_bf16_to_fp32_row(in_bf16 + i * config.hidden_size,
                                  expert_input_ptr + idx * config.hidden_size,
                                  config.hidden_size);
            idx++;
          }
        }
      }

      // Gate: [m, intermediate_size] via _dyn_quant_matmul_4bit
      torch::Tensor gate_out = at::_dyn_quant_matmul_4bit(
          expert_input, gate_packed_[eid],
          gate_up_in_features_,  // block_size = in_features for channel-wise
          gate_up_in_features_, gate_up_out_features_);

      // Up: [m, intermediate_size]
      torch::Tensor up_out = at::_dyn_quant_matmul_4bit(
          expert_input, up_packed_[eid],
          gate_up_in_features_,
          gate_up_in_features_, gate_up_out_features_);

      // Activation: silu(gate) * up
      torch::Tensor act = torch::silu(gate_out) * up_out;

      // Down: [m, hidden_size]
      torch::Tensor down_out = at::_dyn_quant_matmul_4bit(
          act, down_packed_[eid],
          down_in_features_,  // block_size = in_features for channel-wise
          down_in_features_, down_out_features_);

      // Scatter results back with routing weights
      float* down_ptr = down_out.data_ptr<float>();
      idx = 0;
      for (int i = 0; i < qlen && idx < m; i++) {
        for (int j = 0; j < k; j++) {
          if (expert_ids[i * k + j] == eid) {
            float w = weights[i * k + j];
            for (int d = 0; d < config.hidden_size; d++) {
              out[i * config.hidden_size + d] += w * down_ptr[idx * config.hidden_size + d];
            }
            idx++;
          }
        }
      }
    }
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
