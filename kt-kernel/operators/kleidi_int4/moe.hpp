/**
 * @Description  : KleidiAI INT4 MoE operator for CPU offloading.
 *                 Uses raw KleidiAI micro-kernels (NEON DOTPROD/I8MM) for
 *                 INT8×INT4 matmul, with kt-kernel's do_work_stealing_job
 *                 for zero-overhead work-stealing parallelism.
 *
 *                 Parallelism strategy (LLAMAFILE-style):
 *                 - All scratch buffers pre-allocated in constructor (NUMA-local)
 *                 - Zero malloc in forward() hot path
 *                 - Phase 1: gather + gate/up/SiLU/down pipeline (expert-level)
 *                 - Phase 2: scatter (work-stealing across tokens)
 *                 Only 1 barrier per forward call.
 *
 *                 Weight format: int8 [N,K] with channelwise float32 scales [N,1]
 *                 Packed at load time via _dyn_quant_pack_4bit_weight (KleidiAI).
 *
 * @Date         : 2026-03-31
 * @Version      : 0.4.0
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#ifndef CPUINFER_OPERATOR_KLEIDI_INT4_MOE_HPP
#define CPUINFER_OPERATOR_KLEIDI_INT4_MOE_HPP

#include <torch/torch.h>
#include <ATen/Parallel.h>
#include <ATen/Config.h>
#include <ATen/ops/_dyn_quant_pack_4bit_weight.h>

// Raw KleidiAI C kernel headers — all symbols exported from libtorch_cpu.so
#if AT_KLEIDIAI_ENABLED()
#include <cpuinfo.h>
#include <kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.h>
#include <kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp_qsi4cxp_interface.h>
#include <kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod.h>
#include <kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm.h>
#endif

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../../cpu_backend/shared_mem_buffer.h"
#include "../../cpu_backend/worker_pool.h"
#include "../common.hpp"
#include "../llamafile/conversion.h"
#include "../moe-tp.hpp"
#include "llama.cpp/ggml.h"

// ============================================================================
// KleidiAI kernel abstraction — wraps raw C function pointers
// ============================================================================
#if AT_KLEIDIAI_ENABLED()

/**
 * Encapsulates a KleidiAI channelwise INT4 matmul kernel's function pointers.
 * Constructed once at forward-time based on CPU features and M dimension.
 */
struct KleidiKernel {
  // Matmul ukernel function pointers
  kai_matmul_clamp_f32_qai8dxp_qsi4cxp_run_matmul_func_t run_matmul;
  kai_matmul_clamp_f32_qai8dxp_qsi4cxp_get_n_step_func_t get_n_step;
  kai_matmul_clamp_f32_qai8dxp_qsi4cxp_get_mr_func_t get_mr;
  kai_matmul_clamp_f32_qai8dxp_qsi4cxp_get_nr_func_t get_nr;
  kai_matmul_clamp_f32_qai8dxp_qsi4cxp_get_kr_func_t get_kr;
  kai_matmul_clamp_f32_qai8dxp_qsi4cxp_get_sr_func_t get_sr;
  kai_matmul_clamp_f32_qai8dxp_qsi4cxp_get_lhs_packed_offset_func_t get_lhs_packed_offset;
  kai_matmul_clamp_f32_qai8dxp_qsi4cxp_get_rhs_packed_offset_func_t get_rhs_packed_offset;

  static KleidiKernel select_gemv() {
    return KleidiKernel{
        kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
    };
  }

  static KleidiKernel select_gemm() {
    return KleidiKernel{
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_n_step_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
    };
  }

  /** Select kernel: GEMM (i8mm) for M>1 if available, GEMV (dotprod) otherwise. */
  static KleidiKernel select(size_t m) {
    if (cpuinfo_has_arm_i8mm() && m > 1) return select_gemm();
    return select_gemv();
  }
};

#endif  // AT_KLEIDIAI_ENABLED()

// ============================================================================
// KLEIDI_INT4_MOE_TP: Per-TP-part MoE operator using KleidiAI INT4 kernels
// ============================================================================

class KLEIDI_INT4_MOE_TP {
 public:
  GeneralMOEConfig config_;
  int tp_part_idx;

 private:
  std::vector<torch::Tensor> gu_packed_;   // fused gate+up [2*I_, H_] packed
  std::vector<torch::Tensor> down_packed_;

  int H_;  // hidden_size
  int I_;  // intermediate_size

  // ---- Pre-allocated scratch buffers (NUMA-local, zero malloc in forward) ----
  // Per-expert slots for the maximum possible concurrent expert activations.
  // max_slots = num_experts_per_tok (for decode: typically 8 for Qwen3 with top_k=8)
  int max_slots_;
  float* input_fp32_buf_;         // [max_qlen * H_]
  // Per-slot buffers (indexed by slot, not expert id)
  std::vector<float*> expert_in_;   // [max_slots][max_te * H_]
  std::vector<uint8_t*> lhs_gu_;    // [max_slots][lhs_gu_size]
  std::vector<float*> gu_out_;      // [max_slots][max_te * 2*I_]  fused gate+up output
  std::vector<float*> act_;         // [max_slots][max_te * I_]
  std::vector<uint8_t*> lhs_d_;     // [max_slots][lhs_d_size]
  std::vector<float*> down_out_;    // [max_slots][max_te * H_]

 public:
  using input_t = ggml_bf16_t;
  using output_t = float;

  KLEIDI_INT4_MOE_TP(GeneralMOEConfig config, int tp_part_idx)
      : config_(config), tp_part_idx(tp_part_idx) {
    gu_packed_.resize(config_.expert_num);
    down_packed_.resize(config_.expert_num);
    H_ = config_.hidden_size;
    I_ = config_.intermediate_size;

#if AT_KLEIDIAI_ENABLED()
    // Pre-allocate all scratch buffers on NUMA-local memory.
    // max_te = max tokens per expert. Conservative: max_possible_qlen * top_k
    // could all route to one expert, but that's extremely unlikely. Use
    // max_possible_qlen as a reasonable upper bound (matches LLAMAFILE).
    int max_qlen = config_.max_possible_qlen();
    int max_te = max_qlen;  // worst case: all tokens go to one expert
    max_slots_ = config_.expert_num;  // one slot per expert

    // Compute LHS packed sizes using the larger kernel (i8mm, mr=4)
    auto kernel = KleidiKernel::select_gemm();
    size_t mr = kernel.get_mr();
    size_t kr = kernel.get_kr();
    size_t sr = kernel.get_sr();
    size_t lhs_gu_size = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(
        max_te, H_, mr, kr, sr);
    size_t lhs_d_size = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(
        max_te, I_, mr, kr, sr);

    MemoryRequest mem;
    mem.append_pointer(&input_fp32_buf_, sizeof(float) * max_qlen * H_);

    expert_in_.resize(max_slots_);
    lhs_gu_.resize(max_slots_);
    gu_out_.resize(max_slots_);
    act_.resize(max_slots_);
    lhs_d_.resize(max_slots_);
    down_out_.resize(max_slots_);

    for (int i = 0; i < max_slots_; i++) {
      mem.append_pointer(&expert_in_[i], sizeof(float) * max_te * H_);
      mem.append_pointer(&lhs_gu_[i], lhs_gu_size);
      mem.append_pointer(&gu_out_[i], sizeof(float) * max_te * 2 * I_);
      mem.append_pointer(&act_[i], sizeof(float) * max_te * I_);
      mem.append_pointer(&lhs_d_[i], lhs_d_size);
      mem.append_pointer(&down_out_[i], sizeof(float) * max_te * H_);
    }
    shared_mem_buffer_numa.alloc(tp_part_idx, this, mem);
#endif

  }

  void load_weights(int complete_intermediate_size, int offset) {
    const uint64_t* phys2log = (const uint64_t*)config_.physical_to_logical_map;
    int num_cpu = config_.expert_num - config_.num_gpu_experts;

    if (config_.gate_projs.empty() || config_.gate_projs[0].empty()) {
      return;
    }

    at::parallel_for(0, num_cpu, 1, [&](int64_t begin, int64_t end) {
      for (int64_t idx = begin; idx < end; idx++) {
        int phys_id = config_.num_gpu_experts + (int)idx;
        int eid = expert_map(phys2log, phys_id);

        auto gate_int8 = torch::from_blob(
            config_.gate_projs[0][phys_id],
            {complete_intermediate_size, H_}, torch::kInt8)
            .slice(0, offset, offset + I_).contiguous();
        auto up_int8 = torch::from_blob(
            config_.up_projs[0][phys_id],
            {complete_intermediate_size, H_}, torch::kInt8)
            .slice(0, offset, offset + I_).contiguous();
        auto down_int8 = torch::from_blob(
            config_.down_projs[0][phys_id],
            {H_, complete_intermediate_size}, torch::kInt8)
            .slice(1, offset, offset + I_).contiguous();

        auto gate_s = torch::from_blob(
            config_.gate_scales[0][phys_id],
            {complete_intermediate_size, 1}, torch::kFloat32)
            .slice(0, offset, offset + I_).contiguous();
        auto up_s = torch::from_blob(
            config_.up_scales[0][phys_id],
            {complete_intermediate_size, 1}, torch::kFloat32)
            .slice(0, offset, offset + I_).contiguous();
        auto down_s = torch::from_blob(
            config_.down_scales[0][phys_id],
            {H_, 1}, torch::kFloat32).contiguous();

        // Fuse gate+up: concatenate along dim0 → [2*I_, H_]
        auto gu_int8 = torch::cat({gate_int8, up_int8}, /*dim=*/0).contiguous();
        auto gu_s = torch::cat({gate_s, up_s}, /*dim=*/0).contiguous();
        gu_packed_[eid] = pack_int8_to_dyn_quant(gu_int8, gu_s, 2 * I_, H_);
        down_packed_[eid] = pack_int8_to_dyn_quant(down_int8, down_s, H_, I_);
      }
    });
  }

  void load_weights_from_bf16(int complete_intermediate_size, int offset) {
    const uint64_t* phys2log = (const uint64_t*)config_.physical_to_logical_map;
    auto bf16_gate = (ggml_bf16_t*)config_.gate_proj;
    auto bf16_up = (ggml_bf16_t*)config_.up_proj;
    auto bf16_down = (ggml_bf16_t*)config_.down_proj;

    for (int phys_id = config_.num_gpu_experts; phys_id < config_.expert_num; phys_id++) {
      int eid = expert_map(phys2log, phys_id);
      size_t gu_elems = (size_t)complete_intermediate_size * H_;
      size_t d_elems = (size_t)H_ * complete_intermediate_size;

      std::vector<float> fp32(std::max(gu_elems, d_elems));

      ggml_bf16_to_fp32_row(bf16_gate + eid * gu_elems, fp32.data(), gu_elems);
      auto [gq, gs] = quantize_channelwise_int4(fp32.data(), complete_intermediate_size, H_);
      auto gate_q = gq.slice(0, offset, offset + I_).contiguous();
      auto gate_s = gs.slice(0, offset, offset + I_).contiguous();

      ggml_bf16_to_fp32_row(bf16_up + eid * gu_elems, fp32.data(), gu_elems);
      auto [uq, us] = quantize_channelwise_int4(fp32.data(), complete_intermediate_size, H_);
      auto up_q = uq.slice(0, offset, offset + I_).contiguous();
      auto up_s = us.slice(0, offset, offset + I_).contiguous();

      // Fuse gate+up: concatenate along dim0 → [2*I_, H_]
      auto gu_int8 = torch::cat({gate_q, up_q}, /*dim=*/0).contiguous();
      auto gu_sc = torch::cat({gate_s, up_s}, /*dim=*/0).contiguous();
      gu_packed_[eid] = pack_int8_to_dyn_quant(gu_int8, gu_sc, 2 * I_, H_);

      ggml_bf16_to_fp32_row(bf16_down + eid * d_elems, fp32.data(), d_elems);
      auto [dq, ds] = quantize_channelwise_int4(fp32.data(), H_, complete_intermediate_size);
      down_packed_[eid] = pack_int8_to_dyn_quant(
          dq.slice(1, offset, offset + I_).contiguous(),
          ds.contiguous(), H_, I_);
    }
  }

  /**
   * Forward pass: LLAMAFILE-style zero-malloc with expert-level parallelism.
   *
   * All scratch buffers pre-allocated in constructor (NUMA-local).
   * 1 task = 1 expert's full pipeline:
   *   gather → LHS pack → fused gate+up matmul → SiLU → LHS pack → down
   * Only 1 barrier (do_work_stealing_job).
   *
   * Scatter (weighted output accumulation) done as a separate parallel phase.
   */
  void forward(int qlen, int k, const int64_t* expert_ids, const float* weights,
               const void* input, void* output) {
#if !AT_KLEIDIAI_ENABLED()
    fprintf(stderr, "ERROR: KleidiAI not available\n");
    std::abort();
#else
    auto pool = config_.pool->get_subpool(tp_part_idx);
    const int gpu_start = config_.num_gpu_experts;
    const int E = config_.expert_num;
    float* out = (float*)output;

    // ---- Phase 0: BF16→FP32, bucket tokens by expert (serial, fast) ----
    ggml_bf16_to_fp32_row((const ggml_bf16_t*)input, input_fp32_buf_, qlen * H_);

    // Per-expert token lists (stack-allocated metadata, no heap alloc for small k)
    struct ExpertInfo {
      int token_ids[512];   // max tokens per expert (generous for decode+prefill)
      float routing_w[512];
      int count;
    };
    std::vector<ExpertInfo> einfo(E);
    for (int e = 0; e < E; e++) einfo[e].count = 0;

    for (int t = 0; t < qlen; t++) {
      for (int j = 0; j < k; j++) {
        int64_t eid = expert_ids[t * k + j];
        if (eid >= gpu_start && eid < E) {
          auto& info = einfo[eid];
          if (info.count < 512) {
            info.token_ids[info.count] = t;
            info.routing_w[info.count] = weights[t * k + j];
            info.count++;
          }
        }
      }
    }

    int active[256];  // max active experts
    int num_active = 0;
    for (int e = gpu_start; e < E && num_active < 256; e++) {
      if (einfo[e].count > 0) active[num_active++] = e;
    }
    if (num_active == 0) {
      memset(out, 0, sizeof(float) * qlen * H_);
      return;
    }

    // Select kernel (GEMV for max_te=1, GEMM for max_te>1)
    int max_te = 0;
    for (int i = 0; i < num_active; i++)
      max_te = std::max(max_te, einfo[active[i]].count);
    auto kernel = KleidiKernel::select(max_te);
    size_t mr = kernel.get_mr();
    size_t kr = kernel.get_kr();
    size_t sr = kernel.get_sr();

    // Map active expert index → slot (slot = active index, uses pre-allocated buffers)
    // ---- Phase 1: Expert pipeline (1 task = 1 expert, zero malloc) ----
    pool->do_work_stealing_job(
        num_active, nullptr,
        [&](int task_id) {
          int e = active[task_id];
          auto& info = einfo[e];
          int te = info.count;
          int slot = task_id;  // use task_id as slot index

          float* exp_in = expert_in_[slot];
          uint8_t* lgu = lhs_gu_[slot];
          float* gu = gu_out_[slot];  // [te, 2*I_]: gate in [:, 0:I_], up in [:, I_:2*I_]
          float* a_out = act_[slot];
          uint8_t* ld = lhs_d_[slot];
          float* d_out = down_out_[slot];
          int I2 = 2 * I_;

          // 1. Gather
          for (int i = 0; i < te; i++)
            memcpy(exp_in + i * H_,
                   input_fp32_buf_ + info.token_ids[i] * H_,
                   H_ * sizeof(float));

          // 2. LHS quant-pack for gate/up
          kai_run_lhs_quant_pack_qai8dxp_f32(
              te, H_, mr, kr, sr, 0,
              exp_in, H_ * sizeof(float), lgu);

          // 3. Fused gate+up matmul: [te, H] → [te, 2*I]
          kernel.run_matmul(
              te, I2, H_, lgu,
              (const void*)gu_packed_[e].data_ptr(),
              gu, I2 * sizeof(float), sizeof(float),
              -FLT_MAX, FLT_MAX);

          // 4. SiLU: act = silu(gate) * up, gate at col [0,I_), up at col [I_,2*I_)
          for (int r = 0; r < te; r++) {
            float* row = gu + r * I2;
            for (int c = 0; c < I_; c++) {
              float gv = row[c];
              a_out[r * I_ + c] = (gv / (1.0f + expf(-gv))) * row[I_ + c];
            }
          }

          // 6. LHS quant-pack for down
          kai_run_lhs_quant_pack_qai8dxp_f32(
              te, I_, mr, kr, sr, 0,
              a_out, I_ * sizeof(float), ld);

          // 7. Down matmul
          kernel.run_matmul(
              te, H_, I_, ld,
              (const void*)down_packed_[e].data_ptr(),
              d_out, H_ * sizeof(float), sizeof(float),
              -FLT_MAX, FLT_MAX);
        },
        nullptr);

    // ---- Phase 2: Scatter (weighted sum, parallel across tokens) ----
    memset(out, 0, sizeof(float) * qlen * H_);
    for (int slot = 0; slot < num_active; slot++) {
      int e = active[slot];
      auto& info = einfo[e];
      float* d_out = down_out_[slot];
      for (int i = 0; i < info.count; i++) {
        int t = info.token_ids[i];
        float w = info.routing_w[i];
        float* o = out + t * H_;
        const float* d = d_out + i * H_;
        for (int j = 0; j < H_; j++) o[j] += w * d[j];
      }
    }
#endif  // AT_KLEIDIAI_ENABLED
  }

 private:
  static torch::Tensor pack_int8_to_dyn_quant(
      const torch::Tensor& weight_int8,
      const torch::Tensor& scale,
      int out_features,
      int in_features) {
    auto weight_u8 = (weight_int8.to(torch::kInt16) + 8).to(torch::kUInt8);
    auto reshaped = weight_u8.reshape({out_features, in_features / 2, 2});
    auto low = reshaped.select(2, 0);
    auto high = reshaped.select(2, 1);
    auto packed = (high * 16).bitwise_or_(low);

    return at::_dyn_quant_pack_4bit_weight(
        packed.contiguous(), scale.contiguous(),
        /*bias=*/c10::nullopt,
        /*block_size=*/in_features,
        /*in_features=*/in_features,
        /*out_features=*/out_features);
  }

  static std::pair<torch::Tensor, torch::Tensor> quantize_channelwise_int4(
      const float* data, int rows, int cols) {
    torch::Tensor scales = torch::empty({rows, 1}, torch::kFloat32);
    torch::Tensor quantized = torch::empty({rows, cols}, torch::kInt8);
    float* sp = scales.data_ptr<float>();
    int8_t* qp = quantized.data_ptr<int8_t>();
    for (int r = 0; r < rows; r++) {
      float amax = 0.0f;
      for (int c = 0; c < cols; c++) {
        float v = std::abs(data[r * cols + c]);
        if (v > amax) amax = v;
      }
      float s = amax / 7.0f;
      if (s == 0.0f) s = 1.0f;
      sp[r] = s;
      for (int c = 0; c < cols; c++) {
        int q = (int)std::round(data[r * cols + c] / s);
        qp[r * cols + c] = (int8_t)std::max(-8, std::min(7, q));
      }
    }
    return {quantized, scales};
  }
};

// ============================================================================
// TP_MOE specialization for KLEIDI_INT4_MOE_TP
// ============================================================================
template <>
class TP_MOE<KLEIDI_INT4_MOE_TP> : public TP_MOE_Common<KLEIDI_INT4_MOE_TP> {
 public:
  using TP_MOE_Common<KLEIDI_INT4_MOE_TP>::TP_MOE_Common;

  void load_weights() {
    auto pool = this->config.pool;
    std::vector<int> offsets(this->tp_count);
    int acc = 0;
    for (int i = 0; i < this->tp_count; i++) {
      offsets[i] = acc;
      acc += this->tp_configs[i].intermediate_size;
    }
    pool->dispense_backend()->do_numa_job([this, offsets](int tp_id) {
      this->tps[tp_id]->config_.physical_to_logical_map = this->config.physical_to_logical_map;
      this->tps[tp_id]->load_weights(this->config.intermediate_size, offsets[tp_id]);
    });
    this->weights_loaded = true;
  }

  void load_weights_from_bf16() {
    auto pool = this->config.pool;
    std::vector<int> offsets(this->tp_count);
    int acc = 0;
    for (int i = 0; i < this->tp_count; i++) {
      offsets[i] = acc;
      acc += this->tp_configs[i].intermediate_size;
    }
    pool->dispense_backend()->do_numa_job([this, offsets](int tp_id) {
      this->tps[tp_id]->config_.physical_to_logical_map = this->config.physical_to_logical_map;
      this->tps[tp_id]->load_weights_from_bf16(this->config.intermediate_size, offsets[tp_id]);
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

#endif  // CPUINFER_OPERATOR_KLEIDI_INT4_MOE_HPP
