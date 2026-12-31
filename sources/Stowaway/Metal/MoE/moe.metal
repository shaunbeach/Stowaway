#include <metal_stdlib>
using namespace metal;

constant constexpr uint kMoEGroupSize = 64;
// Upper bound on routed experts per token, sizing the argument buffer's blob
// pointer array. Metal array extents must be compile-time, so this cannot be a
// function constant -- it is one bound for every family. 16 covers top-8
// (Qwen 3.6, Ornith) and top-10 (Qwen3.8-Flash-Next) at a cost of eight unused
// pointers, 64 bytes per argument buffer. Kernels read only [0, top_k), so a
// family using fewer slots is unaffected byte-for-byte.
constant constexpr uint kMaxStreamedExperts = 16;
constant constexpr float kGeluSqrt2OverPi = 0.7978845608028654f;
constant constexpr float kGeluCubicCoeff = 0.044715f;
// Max hidden size for the phase-1 threadgroup-staged activation (covers
// qwen36_35B_A3B's 2048; the cooperative load is guarded for smaller D).
constant constexpr uint kMoEXMaxD = 2816;

constant uint FC_ROUTER_NUM_EXPERTS [[function_constant(40)]];
constant uint FC_ROUTER_D [[function_constant(41)]];
constant uint FC_ROUTER_TOP_K [[function_constant(42)]];
constant bool FC_ROUTER_USE_FC [[function_constant(43)]];

constant uint FC_MOE_D [[function_constant(0)]];
constant uint FC_MOE_F [[function_constant(1)]];
constant uint FC_MOE_TOP_K [[function_constant(2)]];
constant bool FC_MOE_USE_FC [[function_constant(3)]];
// Hidden activation for expert FFNs: unset/false = gelu_pytorch_tanh,
// true = silu (Qwen 3.6 SwiGLU). Applies to routed decode, routed prefill,
// and the fused INT8 shared-expert kernel.
constant bool FC_MOE_ACT_SILU [[function_constant(4)]];
constant uint FC_MOE_WEIGHT_BITS [[function_constant(5)]];
constant bool FC_MOE_EVENT_GATED [[function_constant(6)]];
constant bool FC_MOE_ACT_SITU [[function_constant(7)]];

/// Whether an event-gated dispatch may dereference its expert slots.
///
/// Ordering is already guaranteed by `encodeWaitForEvent` on this command
/// buffer: the coordinator writes the status word and only then advances the
/// shared event, so a kernel that runs has necessarily observed a published
/// token. The gate therefore exists for exactly one case -- a read that
/// *failed* (status 2), whose slots hold incomplete bytes that must not be
/// dereferenced.
///
/// Requiring status == 1 instead made "not yet observed" indistinguishable
/// from "failed" and silently skipped the whole dispatch, so every expert
/// contributed zero and the model emitted fluent nonsense at full speed. The
/// 3 arm was dead: nothing has ever written that value.
static inline bool moe_io_ready(device const uint* io_status) {
    return !(is_function_constant_defined(FC_MOE_EVENT_GATED) && FC_MOE_EVENT_GATED)
        || io_status[0] != 2u;
}

static inline uint moe_weight_bits() {
    return is_function_constant_defined(FC_MOE_WEIGHT_BITS)
        ? FC_MOE_WEIGHT_BITS : 4u;
}

static inline uint moe_affine_value(device const uint8_t* packed,
                                    uint element, uint bits) {
    const uint bit = element * bits;
    const uint byte = bit >> 3;
    const uint shift = bit & 7u;
    uint word = uint(packed[byte]);
    if (shift + bits > 8u) word |= uint(packed[byte + 1u]) << 8;
    return (word >> shift) & ((1u << bits) - 1u);
}

static inline uint router_fc_num_experts(constant uint& num_experts) {
    return (is_function_constant_defined(FC_ROUTER_USE_FC) &&
            FC_ROUTER_USE_FC &&
            is_function_constant_defined(FC_ROUTER_NUM_EXPERTS))
        ? FC_ROUTER_NUM_EXPERTS
        : num_experts;
}

static inline uint router_fc_d(constant uint& D) {
    return (is_function_constant_defined(FC_ROUTER_USE_FC) &&
            FC_ROUTER_USE_FC &&
            is_function_constant_defined(FC_ROUTER_D))
        ? FC_ROUTER_D
        : D;
}

static inline uint moe_fc_d(constant uint& D) {
    return (is_function_constant_defined(FC_MOE_USE_FC) &&
            FC_MOE_USE_FC &&
            is_function_constant_defined(FC_MOE_D)) ? FC_MOE_D : D;
}

static inline uint moe_fc_f(constant uint& F) {
    return (is_function_constant_defined(FC_MOE_USE_FC) &&
            FC_MOE_USE_FC &&
            is_function_constant_defined(FC_MOE_F)) ? FC_MOE_F : F;
}

static inline uint moe_fc_top_k(constant uint& top_k) {
    return (is_function_constant_defined(FC_MOE_USE_FC) &&
            FC_MOE_USE_FC &&
            is_function_constant_defined(FC_MOE_TOP_K)) ? FC_MOE_TOP_K : top_k;
}

static inline float gelu_pytorch_tanh(float x) {
    const float x3 = x * x * x;
    float inner = kGeluSqrt2OverPi * (x + kGeluCubicCoeff * x3);
    // Clamping avoids Metal tanh producing NaN at large magnitudes while being
    // equivalent to the saturated result at FP32 precision.
    inner = clamp(inner, -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

struct ExpertResidencyGPU {
    uint slot;
    uint state;
    ulong generation;
};

/// Classifies the router's exact top-k result against the CPU-published cache
/// map. Only eight positions are touched; one lane avoids atomics and preserves
/// router order in both compact lists.
kernel void moe_classify_expert_residency(
    device const uint* topk_indices [[buffer(0)]],
    device const ExpertResidencyGPU* residency [[buffer(1)]],
    device uint* hit_count [[buffer(2)]],
    device uint* hit_positions [[buffer(3)]],
    device uint* miss_count [[buffer(4)]],
    device uint* miss_positions [[buffer(5)]],
    device uint* miss_experts [[buffer(6)]],
    device uint* resolved_slots [[buffer(7)]],
    device ulong* resolved_generations [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    constant uint& num_experts [[buffer(10)]],
    uint lane [[thread_index_in_threadgroup]]) {
    if (lane != 0) return;
    uint hits = 0, misses = 0;
    for (uint position = 0; position < top_k; ++position) {
        const uint expert = min(topk_indices[position], num_experts - 1u);
        const ExpertResidencyGPU entry = residency[expert];
        if (entry.state == 2u && entry.slot != 0xffffffffu) {
            hit_positions[hits++] = position;
            resolved_slots[position] = entry.slot;
            resolved_generations[position] = entry.generation;
        } else {
            miss_positions[misses] = position;
            miss_experts[misses] = expert;
            ++misses;
            resolved_slots[position] = 0xffffffffu;
            resolved_generations[position] = entry.generation;
        }
    }
    hit_count[0] = hits;
    miss_count[0] = misses;
}

struct GPUSelectParams {
    uint num_experts;
    uint top_k;
    uint slot_count;
    uint min_rank;
    uint tempo_enabled;
    uint sigmoid_bias_mode;    // 0 = off, 1 = rank only, 2 = rank + 4*delta cost
    uint knapsack_enabled;
    uint regret_promote;
    float budget;
    float cliff_multiplier;
    float layer_cap_multiplier;
    float hard_regret_mult;
    float regret_decay;
};

/// GPU-side expert slot resolution and Tempo zero-miss cliff stand-in planner.
///
/// Mirrors `TempoPlan.tryClearZeroMissCliff` (exact hit resolution when
/// `tempo_enabled == 0`). When every pick resolves to a resident cache slot,
/// writes the 64-bit slot pointers directly into `routed_arg_out`, updates
/// `ghost_regret` in place, and sets `io_status_out[0] = 1u` so the chained
/// phase-1 / phase-2 / tail kernels run with zero CPU round-trip. When any
/// pick requires SSD I/O or prefetch adoption, leaves `ghost_regret` untouched
/// and sets `io_status_out[0] = 2u` so the chained kernels skip cleanly and
/// the CPU runs the authoritative fallback path.
/// Dispatch: 1 threadgroup of 32 threads (one simdgroup), `num_experts <= 512`.
kernel void moe_gpu_select_experts(
    device const uint* topk_indices [[buffer(0)]],
    device const half* topk_weights [[buffer(1)]],
    device const float* router_logits [[buffer(2)]],
    device const float* selection_bias [[buffer(3)]],
    device const ExpertResidencyGPU* residency [[buffer(4)]],
    device const ulong* slot_addrs [[buffer(5)]],
    device float* ghost_regret [[buffer(6)]],
    device ulong* routed_arg_out [[buffer(7)]],
    device uint* io_status_out [[buffer(8)]],
    device uint* selected_out [[buffer(9)]],
    constant GPUSelectParams& params [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = params.num_experts;
    const uint k = params.top_k;
    if (n == 0u || n > 512u || k == 0u || k > kMaxStreamedExperts) {
        if (lane == 0u) {
            selected_out[k] = 0u;
            io_status_out[0] = 2u;
        }
        return;
    }

    threadgroup uint tg_slot[512];
    threadgroup float tg_rank[512];
    threadgroup float tg_cost[512];

    for (uint e = lane; e < n; e += 32u) {
        const ExpertResidencyGPU entry = residency[e];
        const bool is_res = (entry.state == 2u)
            && (entry.slot < params.slot_count)
            && (slot_addrs[entry.slot] != 0ull);
        tg_slot[e] = is_res ? entry.slot : 0xffffffffu;
        const float lg = router_logits[e];
        const float sb = (params.sigmoid_bias_mode != 0u)
            ? ((1.0f / (1.0f + exp(-lg))) + selection_bias[e])
            : lg;
        tg_rank[e] = sb;
        tg_cost[e] = (params.sigmoid_bias_mode == 2u) ? sb : lg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint used_mask[16];
    for (uint w = 0u; w < 16u; ++w) used_mask[w] = 0u;

    uint picks[kMaxStreamedExperts];
    uint miss_indices[kMaxStreamedExperts];
    uint miss_count = 0u;
    bool has_forced_miss = false;

    for (uint i = 0u; i < k; ++i) {
        const uint exp = min(topk_indices[i], n - 1u);
        picks[i] = exp;
        if (tg_slot[exp] != 0xffffffffu) {
            used_mask[exp >> 5u] |= (1u << (exp & 31u));
        } else if (params.tempo_enabled == 0u || i < params.min_rank) {
            has_forced_miss = true;
        } else {
            miss_indices[miss_count++] = i;
        }
    }

    if (has_forced_miss) {
        if (lane == 0u) {
            selected_out[k] = 0u;
            io_status_out[0] = 2u;
        }
        return;
    }

    uint sub_orig[kMaxStreamedExperts];
    float sub_regret[kMaxStreamedExperts];
    uint sub_count = 0u;
    bool ok = true;

    if (miss_count > 0u) {
        const float gap_scale = (params.sigmoid_bias_mode == 2u) ? 4.0f : 1.0f;
        const float cliff_budget = (params.knapsack_enabled != 0u)
            ? (params.cliff_multiplier * params.budget)
            : params.budget;
        const float layer_cap = (params.knapsack_enabled != 0u)
            ? (params.layer_cap_multiplier * params.budget)
            : INFINITY;
        const float hard_th = (params.regret_promote != 0u && params.budget > 0.0f)
            ? (params.hard_regret_mult * params.budget)
            : INFINITY;
        float total_regret = 0.0f;

        for (uint m = 0u; m < miss_count; ++m) {
            const uint i = miss_indices[m];
            const uint orig = picks[i];

            float my_best = -FLT_MAX;
            uint my_cand = 0xffffffffu;
            for (uint e = lane; e < n; e += 32u) {
                const bool unused = ((used_mask[e >> 5u] >> (e & 31u)) & 1u) == 0u;
                if (tg_slot[e] != 0xffffffffu && unused) {
                    const float s = tg_rank[e];
                    if (s > my_best || (s == my_best && e < my_cand)) {
                        my_best = s;
                        my_cand = e;
                    }
                }
            }
            const float best_s = simd_max(my_best);
            const uint cand = simd_min((my_best == best_s) ? my_cand : 0xffffffffu);
            if (cand == 0xffffffffu) {
                ok = false;
                break;
            }
            const float r = float(topk_weights[i]) * gap_scale * max(0.0f, tg_cost[orig] - tg_cost[cand]);
            const float pick_limit = (i < 2u) ? min(params.budget, cliff_budget) : cliff_budget;
            const float raw_prior = (params.regret_promote != 0u) ? ghost_regret[orig] : 0.0f;
            const float prior = (raw_prior > 0.0f) ? (raw_prior * params.regret_decay) : 0.0f;
            if (r > pick_limit || (prior + r) >= hard_th || (total_regret + r) > layer_cap) {
                ok = false;
                break;
            }
            picks[i] = cand;
            used_mask[cand >> 5u] |= (1u << (cand & 31u));
            total_regret += r;
            sub_orig[sub_count] = orig;
            sub_regret[sub_count] = r;
            sub_count++;
        }
    }

    if (!ok) {
        if (lane == 0u) {
            selected_out[k] = 0u;
            io_status_out[0] = 2u;
        }
        return;
    }

    if (params.tempo_enabled != 0u && params.regret_promote != 0u) {
        for (uint e = lane; e < n; e += 32u) {
            if (tg_slot[e] != 0xffffffffu) {
                ghost_regret[e] = 0.0f;
            } else if (ghost_regret[e] > 0.0f) {
                ghost_regret[e] *= params.regret_decay;
            }
        }
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0u) {
            for (uint m = 0u; m < sub_count; ++m) {
                ghost_regret[sub_orig[m]] += sub_regret[m];
            }
        }
    }

    if (lane == 0u) {
        for (uint i = 0u; i < k; ++i) {
            const uint exp = picks[i];
            routed_arg_out[i] = slot_addrs[tg_slot[exp]];
            selected_out[i] = exp;
        }
        selected_out[k] = sub_count;
        io_status_out[0] = 1u;
    }
}

static inline float moe_hidden_activation(float x) {
    if (is_function_constant_defined(FC_MOE_ACT_SILU) && FC_MOE_ACT_SILU) {
        return x / (1.0f + exp(-x));
    }
    return gelu_pytorch_tanh(x);
}

static inline float moe_gate_up_activation(float gate, float up) {
    if (is_function_constant_defined(FC_MOE_ACT_SITU) && FC_MOE_ACT_SITU) {
        constexpr float beta = 4.0f;
        constexpr float lb = 25.0f;
        float act = beta * metal::tanh(gate / beta) * (1.0f / (1.0f + metal::exp(-gate)));
        float up_capped = lb * metal::tanh(up / lb);
        return act * up_capped;
    }
    if (is_function_constant_defined(FC_MOE_ACT_SILU) && FC_MOE_ACT_SILU) {
        return (gate / (1.0f + metal::exp(-gate))) * up;
    }
    return gelu_pytorch_tanh(gate) * up;
}

struct ExpertOffsets {
    uint gate_W_off;
    uint gate_s_off;
    uint gate_b_off;
    uint up_W_off;
    uint up_s_off;
    uint up_b_off;
    uint down_W_off;
    uint down_s_off;
    uint down_b_off;
};

struct RoutedBlobs {
    device const uint8_t* blob[kMaxStreamedExperts];
};

constant uint FC_ROUTER_BITS [[function_constant(44)]];

static inline uint router_affine_bits() {
    return is_function_constant_defined(FC_ROUTER_BITS) ? FC_ROUTER_BITS : 8u;
}

static inline uint router_affine_value(device const uint8_t* packed,
                                       uint element,
                                       uint bits) {
    const uint bit_offset = element * bits;
    const uint byte_offset = bit_offset >> 3;
    const uint shift = bit_offset & 7u;
    uint word = uint(packed[byte_offset]);
    if (shift + bits > 8u) word |= uint(packed[byte_offset + 1u]) << 8u;
    return (word >> shift) & ((1u << bits) - 1u);
}

static inline void router_gemv_body(
    device const uint8_t* W,
    device const bfloat* scales,
    device const bfloat* biases,
    device const half* hidden,
    device const bfloat* effective_scale,
    device float* out_logits,
    constant uint& num_experts,
    constant uint& D,
    uint rows_per_tg,
    uint tg_idx,
    uint sg_idx,
    uint lane
) {
    const uint NE = router_fc_num_experts(num_experts);
    const uint DD = router_fc_d(D);
    const uint e = tg_idx * rows_per_tg + sg_idx;
    if (e >= NE) return;

    const uint bits = router_affine_bits();
    const uint n_groups = DD / kMoEGroupSize;
    const uint row_bytes = DD * bits / 8u;
    device const uint8_t* W_row = W + uint(e) * row_bytes;
    device const bfloat* s_row = scales + uint(e) * n_groups;
    device const bfloat* b_row = biases + uint(e) * n_groups;

    float acc = 0.0f;
    // bits == 16 means the router was promoted to the checkpoint's own bf16:
    // no packing, no per-group scale or bias, one multiply per weight. The
    // row stride above already lands in the right place -- DD * 16 / 8 is the
    // byte length of a bf16 row -- so only the inner read changes.
    //
    // The router produces a *ranking*, and a ranking either matches or it does
    // not. That is why this one is worth promoting where a bulk projection is
    // not: at 8 bits its top-10 selection agrees with bf16 on 98.8% of tokens,
    // and the disagreements pick different experts.
    if (bits == 16u) {
        device const bfloat* W_bf = (device const bfloat*)W_row;
        for (uint g = 0; g < n_groups; ++g) {
            const uint idx = g * kMoEGroupSize + lane * 2u;
            const float x0 = float(hidden[idx]) * float(effective_scale[idx]);
            const float x1 = float(hidden[idx + 1u]) * float(effective_scale[idx + 1u]);
            acc = fma(float(W_bf[idx]), x0, acc);
            acc = fma(float(W_bf[idx + 1u]), x1, acc);
        }
    } else {
        for (uint g = 0; g < n_groups; ++g) {
            const float s = float(s_row[g]);
            const float b = float(b_row[g]);
            const uint idx = g * kMoEGroupSize + lane * 2u;
            const float q0 = float(router_affine_value(W_row, idx, bits));
            const float q1 = float(router_affine_value(W_row, idx + 1u, bits));
            const float x0 = float(hidden[idx]) * float(effective_scale[idx]);
            const float x1 = float(hidden[idx + 1u]) * float(effective_scale[idx + 1u]);
            acc = fma(s, q0 * x0 + q1 * x1, acc);
            acc = fma(b, x0 + x1, acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out_logits[e] = acc;
}

kernel void router_gemv_r4(
    device const uint8_t* W [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const half* hidden [[buffer(3)]],
    device const bfloat* effective_scale [[buffer(4)]],
    device float* out_logits [[buffer(5)]],
    constant uint& num_experts [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    router_gemv_body(W, scales, biases, hidden, effective_scale,
                            out_logits, num_experts, D, 4, tg_idx, sg_idx, lane);
}

kernel void router_topk_select_k8(
    device const float* logits [[buffer(0)]],
    device const bfloat* per_expert_scale [[buffer(1)]],
    device uint* out_indices [[buffer(2)]],
    device half* out_weights [[buffer(3)]],
    constant uint& num_experts [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0) return;
    const uint NE = router_fc_num_experts(num_experts);
    uint top_idx[8];
    float top_score[8];
    for (uint i = 0; i < 8; ++i) {
        top_idx[i] = 0u;
        top_score[i] = -INFINITY;
    }

    for (uint e = 0; e < NE; ++e) {
        const float s = logits[e];
        // Equal scores at the boundary are still considered so the inner
        // loop's lower-index tie-break (matching the reference) applies.
        if (s < top_score[7]) continue;
        uint pos = 8u;
        for (uint i = 0; i < 8; ++i) {
            if (s > top_score[i] || (s == top_score[i] && e < top_idx[i])) {
                pos = i;
                break;
            }
        }
        if (pos >= 8u) continue;
        for (uint i = 7; i > pos; --i) {
            top_idx[i] = top_idx[i - 1];
            top_score[i] = top_score[i - 1];
        }
        top_idx[pos] = e;
        top_score[pos] = s;
    }

    const float max_s = top_score[0];
    float sum_exp = 0.0f;
    float exps[8];
    for (uint i = 0; i < 8; ++i) {
        const float ex = fast::exp(top_score[i] - max_s);
        exps[i] = ex;
        sum_exp += ex;
    }
    for (uint i = 0; i < 8; ++i) {
        const uint expert_idx = top_idx[i];
        const float weight = exps[i] / sum_exp;
        out_indices[i] = expert_idx;
        out_weights[i] = half(weight * float(per_expert_scale[expert_idx]));
    }
}

// Same selection as router_topk_select_kn on one simdgroup instead of one
// thread. The serial kernel scans NE logits with an insertion sort on a
// single lane, which at 512 experts is thousands of dependent steps per layer.
// Here each lane keeps NE/32 logits in registers and the top-k is K rounds
// of (max score, then lowest index among equals) simd reductions, which is
// the serial kernel's order exactly: score descending, lower index on ties,
// NaN never selected. Lane 0 then runs the identical exp/sum sequence, so the
// weights are bit-identical too.
constant constexpr uint kRouterSimdMaxPerLane = 32u;   // NE <= 1024

kernel void router_topk_select_kn_simd(
    device const float* logits [[buffer(0)]],
    device const bfloat* per_expert_scale [[buffer(1)]],
    device uint* out_indices [[buffer(2)]],
    device half* out_weights [[buffer(3)]],
    constant uint& num_experts [[buffer(4)]],
    constant uint& top_k [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint NE = router_fc_num_experts(num_experts);
    const uint K = min(top_k, kMaxStreamedExperts);
    const uint per_lane = (NE + 31u) / 32u;
    float v[kRouterSimdMaxPerLane];
    for (uint j = 0; j < kRouterSimdMaxPerLane; ++j) {
        const uint e = lane + 32u * j;
        v[j] = (j < per_lane && e < NE) ? logits[e] : -INFINITY;
    }
    uint top_idx[kMaxStreamedExperts];
    float top_score[kMaxStreamedExperts];
    for (uint r = 0; r < K; ++r) {
        float best = -INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint j = 0; j < kRouterSimdMaxPerLane; ++j) {
            if (j < per_lane && v[j] > best) {   // strict: first (lowest e) wins
                best = v[j];
                bidx = lane + 32u * j;
            }
        }
        const float gmax = simd_max(best);
        const uint cand = (best == gmax) ? bidx : 0xFFFFFFFFu;
        const uint gidx = simd_min(cand);
        // Nothing selectable (all -inf or NaN): the serial kernel leaves the
        // slot at index 0 with score -inf.
        top_score[r] = gmax;
        top_idx[r] = (gidx == 0xFFFFFFFFu) ? 0u : gidx;
        if (gidx != 0xFFFFFFFFu && (gidx & 31u) == lane) {
            for (uint j = 0; j < kRouterSimdMaxPerLane; ++j) {
                if (lane + 32u * j == gidx) v[j] = -INFINITY;
            }
        }
    }
    if (lane != 0) return;
    const float max_s = top_score[0];
    float sum_exp = 0.0f;
    float exps[kMaxStreamedExperts];
    for (uint i = 0; i < K; ++i) {
        const float ex = fast::exp(top_score[i] - max_s);
        exps[i] = ex;
        sum_exp += ex;
    }
    for (uint i = 0; i < K; ++i) {
        const uint expert_idx = top_idx[i];
        const float weight = exps[i] / sum_exp;
        out_indices[i] = expert_idx;
        out_weights[i] = half(weight * float(per_expert_scale[expert_idx]));
    }
}

// Top-k router select for k != 8. The k8 kernel above is left exactly as it
// was: it is on the golden path for every shipping model, and a shared
// implementation would put a k-dependent loop bound in front of output that is
// pinned byte-for-byte. This variant is identical in method -- same insertion
// sort, same lower-index tie-break, same softmax over the SELECTED scores
// (which is what norm_topk_prob=true means: renormalizing over the top-k is
// the same as softmax-over-all then renormalize).
kernel void router_topk_select_kn(
    device const float* logits [[buffer(0)]],
    device const bfloat* per_expert_scale [[buffer(1)]],
    device uint* out_indices [[buffer(2)]],
    device half* out_weights [[buffer(3)]],
    constant uint& num_experts [[buffer(4)]],
    constant uint& top_k [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0) return;
    const uint NE = router_fc_num_experts(num_experts);
    const uint K = min(top_k, kMaxStreamedExperts);
    uint top_idx[kMaxStreamedExperts];
    float top_score[kMaxStreamedExperts];
    for (uint i = 0; i < K; ++i) {
        top_idx[i] = 0u;
        top_score[i] = -INFINITY;
    }

    for (uint e = 0; e < NE; ++e) {
        const float s = logits[e];
        if (s < top_score[K - 1u]) continue;
        uint pos = K;
        for (uint i = 0; i < K; ++i) {
            if (s > top_score[i] || (s == top_score[i] && e < top_idx[i])) {
                pos = i;
                break;
            }
        }
        if (pos >= K) continue;
        for (uint i = K - 1u; i > pos; --i) {
            top_idx[i] = top_idx[i - 1];
            top_score[i] = top_score[i - 1];
        }
        top_idx[pos] = e;
        top_score[pos] = s;
    }

    const float max_s = top_score[0];
    float sum_exp = 0.0f;
    float exps[kMaxStreamedExperts];
    for (uint i = 0; i < K; ++i) {
        const float ex = fast::exp(top_score[i] - max_s);
        exps[i] = ex;
        sum_exp += ex;
    }
    for (uint i = 0; i < K; ++i) {
        const uint expert_idx = top_idx[i];
        const float weight = exps[i] / sum_exp;
        out_indices[i] = expert_idx;
        out_weights[i] = half(weight * float(per_expert_scale[expert_idx]));
    }
}

// LFM2 routing, one thread: scores = sigmoid(logits); the top-k is chosen on
// score + selection_bias (fp32, lower index wins ties, NaN never chosen), and
// each chosen expert is weighted by its *unbiased* score over the sum of the
// chosen scores plus 1e-6 (`norm_topk_prob`, mlx-lm's Lfm2MoeSparseMoeBlock),
// times routed_scaling_factor 1.0. A separate kernel rather than a flag on the
// softmax selectors, which every shipping model's golden output runs through.
kernel void router_topk_select_sigmoid_bias(
    device const float* logits [[buffer(0)]],
    device const float* selection_bias [[buffer(1)]],
    device uint* out_indices [[buffer(2)]],
    device half* out_weights [[buffer(3)]],
    constant uint& num_experts [[buffer(4)]],
    constant uint& top_k [[buffer(5)]],
    constant float& route_scale [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0) return;
    const uint NE = num_experts;
    const uint K = min(top_k, kMaxStreamedExperts);
    uint top_idx[kMaxStreamedExperts];
    float top_key[kMaxStreamedExperts];
    for (uint i = 0; i < K; ++i) {
        top_idx[i] = 0u;
        top_key[i] = -INFINITY;
    }
    for (uint e = 0; e < NE; ++e) {
        const float score = 1.0f / (1.0f + exp(-logits[e]));
        const float key = score + selection_bias[e];
        if (!(key >= top_key[K - 1u])) continue;
        uint pos = K;
        for (uint i = 0; i < K; ++i) {
            if (key > top_key[i] || (key == top_key[i] && e < top_idx[i])) {
                pos = i;
                break;
            }
        }
        if (pos >= K) continue;
        for (uint i = K - 1u; i > pos; --i) {
            top_idx[i] = top_idx[i - 1];
            top_key[i] = top_key[i - 1];
        }
        top_idx[pos] = e;
        top_key[pos] = key;
    }
    float scores[kMaxStreamedExperts];
    float sum = 0.0f;
    for (uint i = 0; i < K; ++i) {
        scores[i] = 1.0f / (1.0f + exp(-logits[top_idx[i]]));
        sum += scores[i];
    }
    const float inv = route_scale / (sum + 1e-6f);
    for (uint i = 0; i < K; ++i) {
        out_indices[i] = top_idx[i];
        out_weights[i] = half(scores[i] * inv);
    }
}

// `router_topk_select_sigmoid_bias` across one simdgroup: each lane scores its
// share of the experts, then K rounds of a simd argmax pick the experts in the
// same order the single-thread insertion sort does (larger key first, the
// lower index on a tie, NaN never chosen). Lane 0 then forms the weights in
// the original order, so indices and weights are bit-identical to the serial
// kernel; it only removes the one-thread scan (~47 us per call at 128 experts).
kernel void router_topk_select_sigmoid_bias_simd(
    device const float* logits [[buffer(0)]],
    device const float* selection_bias [[buffer(1)]],
    device uint* out_indices [[buffer(2)]],
    device half* out_weights [[buffer(3)]],
    constant uint& num_experts [[buffer(4)]],
    constant uint& top_k [[buffer(5)]],
    constant float& route_scale [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid >= 32u) return;
    const uint NE = num_experts;
    const uint K = min(top_k, kMaxStreamedExperts);
    uint chosen[kMaxStreamedExperts];
    uint taken_mask = 0u;   // which of this lane's slots are already selected (NE <= 1024)
    for (uint round = 0; round < K; ++round) {
        // This lane's best remaining candidate.
        float best_key = -INFINITY;
        uint best_idx = 0xffffffffu;
        uint slot = 0u;
        for (uint e = lane; e < NE; e += 32u, ++slot) {
            if ((taken_mask >> slot) & 1u) continue;
            const float score = 1.0f / (1.0f + exp(-logits[e]));
            const float key = score + selection_bias[e];
            if (!(key >= -INFINITY)) continue;   // NaN
            if (best_idx == 0xffffffffu || key > best_key) {
                best_key = key;
                best_idx = e;
            }
        }
        // Simd argmax: larger key wins, the lower index on a tie.
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            const float other_key = simd_shuffle_xor(best_key, offset);
            const uint other_idx = simd_shuffle_xor(best_idx, offset);
            const bool other_better = other_idx != 0xffffffffu &&
                (best_idx == 0xffffffffu || other_key > best_key ||
                 (other_key == best_key && other_idx < best_idx));
            if (other_better) {
                best_key = other_key;
                best_idx = other_idx;
            }
        }
        chosen[round] = best_idx;
        if (best_idx != 0xffffffffu && best_idx % 32u == lane) {
            taken_mask |= 1u << (best_idx / 32u);
        }
    }
    if (lane != 0u) return;
    float scores[kMaxStreamedExperts];
    float sum = 0.0f;
    for (uint i = 0; i < K; ++i) {
        const uint e = chosen[i] == 0xffffffffu ? 0u : chosen[i];
        scores[i] = 1.0f / (1.0f + exp(-logits[e]));
        sum += scores[i];
    }
    const float inv = route_scale / (sum + 1e-6f);
    for (uint i = 0; i < K; ++i) {
        out_indices[i] = chosen[i] == 0xffffffffu ? 0u : chosen[i];
        out_weights[i] = half(scores[i] * inv);
    }
}

// Each SIMD computes one affine INT4 row. Four adjacent groups are loaded as
// two 16-bit weight halves (sub-tensor offsets are only guaranteed 2-byte
// aligned, so a 4-byte `uint*` load would be misaligned — undefined); the
// remaining groups use one byte per lane.
static inline float moe_int4_gemv_row_simd_dev_vec(
    device const uint8_t* W,
    device const bfloat* S,
    device const bfloat* B,
    device const half* x,
    uint row,
    uint N,
    uint lane
) {
    const uint n_groups = N / kMoEGroupSize;
    const uint row_bytes = N / 2;
    device const uint8_t* W_row = W + uint(row) * row_bytes;
    device const bfloat* s_row = S + uint(row) * n_groups;
    device const bfloat* b_row = B + uint(row) * n_groups;

    float acc = 0.0f;
    const uint full_blocks = n_groups / 4;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        // Read the 4-byte weight chunk as two ushorts: row stride N/2,
        // sub-tensor weightsOffset, and byte_base are all even, so a
        // `ushort*` load is always aligned even when the row is only
        // 2-byte aligned overall.
        device const ushort* wp = (device const ushort*)(W_row + byte_base);
        const uint w4 = uint(wp[0]) | (uint(wp[1]) << 16);
        const uint g = blk * 4u + (lane >> 3);
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint elem = byte_base * 2u;
        const half4 xa = *((device const half4*)(x + elem));
        const half4 xb = *((device const half4*)(x + elem + 4u));
        const uint b0 = w4 & 0xFFu;
        const uint b1 = (w4 >> 8) & 0xFFu;
        const uint b2 = (w4 >> 16) & 0xFFu;
        const uint b3 = (w4 >> 24) & 0xFFu;
        const float e0 = float(xa.x), e1 = float(xa.y);
        const float e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y);
        const float e6 = float(xb.z), e7 = float(xb.w);
        float dot = 0.0f;
        dot = fma(float(b0 & 0x0Fu), e0, dot); dot = fma(float(b0 >> 4), e1, dot);
        dot = fma(float(b1 & 0x0Fu), e2, dot); dot = fma(float(b1 >> 4), e3, dot);
        dot = fma(float(b2 & 0x0Fu), e4, dot); dot = fma(float(b2 >> 4), e5, dot);
        dot = fma(float(b3 & 0x0Fu), e6, dot); dot = fma(float(b3 >> 4), e7, dot);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
        acc = fma(s, dot, acc);
        acc = fma(b, sum, acc);
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint8_t byte = W_row[g * (kMoEGroupSize / 2) + lane];
        const float x0 = float(x[g * kMoEGroupSize + lane * 2u]);
        const float x1 = float(x[g * kMoEGroupSize + lane * 2u + 1u]);
        float dot = fma(float(uint(byte & 0x0Fu)), x0, 0.0f);
        dot = fma(float(uint(byte >> 4)), x1, dot);
        acc = fma(s, dot, acc);
        acc = fma(b, x0 + x1, acc);
    }
    return simd_sum(acc);
}

static inline float moe_affine_gemv_row_simd(
    device const uint8_t* W, device const bfloat* S,
    device const bfloat* B, device const half* x,
    uint row, uint N, uint lane
) {
    const uint bits = moe_weight_bits();
    const uint groups = N / kMoEGroupSize;
    const uint row_bytes = N * bits / 8u;
    device const uint8_t* wr = W + row * row_bytes;
    device const bfloat* sr = S + row * groups;
    device const bfloat* br = B + row * groups;
    float acc = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const uint e = g * kMoEGroupSize + lane * 2u;
        const float x0 = float(x[e]);
        const float x1 = float(x[e + 1u]);
        const float q0 = float(moe_affine_value(wr, e, bits));
        const float q1 = float(moe_affine_value(wr, e + 1u, bits));
        acc = fma(float(sr[g]), q0 * x0 + q1 * x1, acc);
        acc = fma(float(br[g]), x0 + x1, acc);
    }
    return simd_sum(acc);
}

static inline float2 moe_affine_gate_up_rows_simd(
    device const uint8_t* gateW, device const bfloat* gateS,
    device const bfloat* gateB, device const uint8_t* upW,
    device const bfloat* upS, device const bfloat* upB,
    device const half* x, uint row, uint N, uint lane
) {
    return float2(moe_affine_gemv_row_simd(gateW, gateS, gateB, x, row, N, lane),
                  moe_affine_gemv_row_simd(upW, upS, upB, x, row, N, lane));
}

// Gate and up rows share activation loads. Two 16-bit loads assemble each
// 4-byte weight chunk because packed sub-tensor offsets need only be 2-byte aligned.
static inline float2 moe_int4_gate_up_rows_simd_dev_vec_u16load(
    device const uint8_t* gateW,
    device const bfloat* gateS,
    device const bfloat* gateB,
    device const uint8_t* upW,
    device const bfloat* upS,
    device const bfloat* upB,
    device const half* x,
    uint row,
    uint N,
    uint lane
) {
    const uint n_groups = N / kMoEGroupSize;
    const uint row_bytes = N / 2;
    device const uint8_t* gW_row = gateW + uint(row) * row_bytes;
    device const uint8_t* uW_row = upW + uint(row) * row_bytes;
    device const bfloat* gS_row = gateS + uint(row) * n_groups;
    device const bfloat* gB_row = gateB + uint(row) * n_groups;
    device const bfloat* uS_row = upS + uint(row) * n_groups;
    device const bfloat* uB_row = upB + uint(row) * n_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    const uint full_blocks = n_groups / 4;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        device const ushort* gp = (device const ushort*)(gW_row + byte_base);
        device const ushort* up = (device const ushort*)(uW_row + byte_base);
        const uint gw4 = uint(gp[0]) | (uint(gp[1]) << 16);
        const uint uw4 = uint(up[0]) | (uint(up[1]) << 16);
        const uint g = blk * 4u + (lane >> 3);
        const float gs = float(gS_row[g]);
        const float gb = float(gB_row[g]);
        const float us = float(uS_row[g]);
        const float ub = float(uB_row[g]);
        const uint elem = byte_base * 2u;
        const half4 xa = *((device const half4*)(x + elem));
        const half4 xb = *((device const half4*)(x + elem + 4u));
        const float e0 = float(xa.x), e1 = float(xa.y);
        const float e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y);
        const float e6 = float(xb.z), e7 = float(xb.w);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;

        const uint gb0 = gw4 & 0xFFu;
        const uint gb1 = (gw4 >> 8) & 0xFFu;
        const uint gb2 = (gw4 >> 16) & 0xFFu;
        const uint gb3 = (gw4 >> 24) & 0xFFu;
        float g_dot = 0.0f;
        g_dot = fma(float(gb0 & 0x0Fu), e0, g_dot); g_dot = fma(float(gb0 >> 4), e1, g_dot);
        g_dot = fma(float(gb1 & 0x0Fu), e2, g_dot); g_dot = fma(float(gb1 >> 4), e3, g_dot);
        g_dot = fma(float(gb2 & 0x0Fu), e4, g_dot); g_dot = fma(float(gb2 >> 4), e5, g_dot);
        g_dot = fma(float(gb3 & 0x0Fu), e6, g_dot); g_dot = fma(float(gb3 >> 4), e7, g_dot);

        const uint ub0 = uw4 & 0xFFu;
        const uint ub1 = (uw4 >> 8) & 0xFFu;
        const uint ub2 = (uw4 >> 16) & 0xFFu;
        const uint ub3 = (uw4 >> 24) & 0xFFu;
        float u_dot = 0.0f;
        u_dot = fma(float(ub0 & 0x0Fu), e0, u_dot); u_dot = fma(float(ub0 >> 4), e1, u_dot);
        u_dot = fma(float(ub1 & 0x0Fu), e2, u_dot); u_dot = fma(float(ub1 >> 4), e3, u_dot);
        u_dot = fma(float(ub2 & 0x0Fu), e4, u_dot); u_dot = fma(float(ub2 >> 4), e5, u_dot);
        u_dot = fma(float(ub3 & 0x0Fu), e6, u_dot); u_dot = fma(float(ub3 >> 4), e7, u_dot);

        g_acc = fma(gs, g_dot, g_acc);
        g_acc = fma(gb, sum, g_acc);
        u_acc = fma(us, u_dot, u_acc);
        u_acc = fma(ub, sum, u_acc);
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const float gs = float(gS_row[g]);
        const float gb = float(gB_row[g]);
        const float us = float(uS_row[g]);
        const float ub = float(uB_row[g]);
        const uint8_t gbv = gW_row[g * (kMoEGroupSize / 2) + lane];
        const uint8_t ubv = uW_row[g * (kMoEGroupSize / 2) + lane];
        const float x0 = float(x[g * kMoEGroupSize + lane * 2u]);
        const float x1 = float(x[g * kMoEGroupSize + lane * 2u + 1u]);
        const float sum = x0 + x1;
        float g_dot = fma(float(uint(gbv & 0x0Fu)), x0, 0.0f);
        g_dot = fma(float(uint(gbv >> 4)), x1, g_dot);
        float u_dot = fma(float(uint(ubv & 0x0Fu)), x0, 0.0f);
        u_dot = fma(float(uint(ubv >> 4)), x1, u_dot);
        g_acc = fma(gs, g_dot, g_acc);
        g_acc = fma(gb, sum, g_acc);
        u_acc = fma(us, u_dot, u_acc);
        u_acc = fma(ub, sum, u_acc);
    }
    return float2(simd_sum(g_acc), simd_sum(u_acc));
}

// Threadgroup-staged activation for phase-1: all rows of a threadgroup share
// the same x vector, but each SIMD row loop re-loads the full x from L2.
// Staging it in threadgroup memory once per threadgroup (cooperatively, then
// a barrier) removes those re-reads — measured 38% -> 56% of peak bandwidth
// on the M3 with 16 rows/threadgroup (StowawayBench moe_phase1_xsh16).
static inline float2 moe_int4_gate_up_rows_simd_tgmem_u16load(
    threadgroup const half* x,
    device const uint8_t* gateW,
    device const bfloat* gateS,
    device const bfloat* gateB,
    device const uint8_t* upW,
    device const bfloat* upS,
    device const bfloat* upB,
    uint row,
    uint N,
    uint lane
) {
    const uint n_groups = N / kMoEGroupSize;
    const uint row_bytes = N / 2;
    device const uint8_t* gW_row = gateW + uint(row) * row_bytes;
    device const uint8_t* uW_row = upW + uint(row) * row_bytes;
    device const bfloat* gS_row = gateS + uint(row) * n_groups;
    device const bfloat* gB_row = gateB + uint(row) * n_groups;
    device const bfloat* uS_row = upS + uint(row) * n_groups;
    device const bfloat* uB_row = upB + uint(row) * n_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    const uint full_blocks = n_groups / 4;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        device const ushort* gp = (device const ushort*)(gW_row + byte_base);
        device const ushort* up = (device const ushort*)(uW_row + byte_base);
        const uint gw4 = uint(gp[0]) | (uint(gp[1]) << 16);
        const uint uw4 = uint(up[0]) | (uint(up[1]) << 16);
        const uint g = blk * 4u + (lane >> 3);
        const float gs = float(gS_row[g]);
        const float gb = float(gB_row[g]);
        const float us = float(uS_row[g]);
        const float ub = float(uB_row[g]);
        const uint elem = byte_base * 2u;
        const float e0 = float(x[elem]), e1 = float(x[elem + 1u]);
        const float e2 = float(x[elem + 2u]), e3 = float(x[elem + 3u]);
        const float e4 = float(x[elem + 4u]), e5 = float(x[elem + 5u]);
        const float e6 = float(x[elem + 6u]), e7 = float(x[elem + 7u]);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;

        const uint gb0 = gw4 & 0xFFu;
        const uint gb1 = (gw4 >> 8) & 0xFFu;
        const uint gb2 = (gw4 >> 16) & 0xFFu;
        const uint gb3 = (gw4 >> 24) & 0xFFu;
        float g_dot = 0.0f;
        g_dot = fma(float(gb0 & 0x0Fu), e0, g_dot); g_dot = fma(float(gb0 >> 4), e1, g_dot);
        g_dot = fma(float(gb1 & 0x0Fu), e2, g_dot); g_dot = fma(float(gb1 >> 4), e3, g_dot);
        g_dot = fma(float(gb2 & 0x0Fu), e4, g_dot); g_dot = fma(float(gb2 >> 4), e5, g_dot);
        g_dot = fma(float(gb3 & 0x0Fu), e6, g_dot); g_dot = fma(float(gb3 >> 4), e7, g_dot);

        const uint ub0 = uw4 & 0xFFu;
        const uint ub1 = (uw4 >> 8) & 0xFFu;
        const uint ub2 = (uw4 >> 16) & 0xFFu;
        const uint ub3 = (uw4 >> 24) & 0xFFu;
        float u_dot = 0.0f;
        u_dot = fma(float(ub0 & 0x0Fu), e0, u_dot); u_dot = fma(float(ub0 >> 4), e1, u_dot);
        u_dot = fma(float(ub1 & 0x0Fu), e2, u_dot); u_dot = fma(float(ub1 >> 4), e3, u_dot);
        u_dot = fma(float(ub2 & 0x0Fu), e4, u_dot); u_dot = fma(float(ub2 >> 4), e5, u_dot);
        u_dot = fma(float(ub3 & 0x0Fu), e6, u_dot); u_dot = fma(float(ub3 >> 4), e7, u_dot);

        g_acc = fma(gs, g_dot, g_acc);
        g_acc = fma(gb, sum, g_acc);
        u_acc = fma(us, u_dot, u_acc);
        u_acc = fma(ub, sum, u_acc);
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const float gs = float(gS_row[g]);
        const float gb = float(gB_row[g]);
        const float us = float(uS_row[g]);
        const float ub = float(uB_row[g]);
        const uint8_t gbv = gW_row[g * (kMoEGroupSize / 2) + lane];
        const uint8_t ubv = uW_row[g * (kMoEGroupSize / 2) + lane];
        const float x0 = float(x[g * kMoEGroupSize + lane * 2u]);
        const float x1 = float(x[g * kMoEGroupSize + lane * 2u + 1u]);
        const float sum = x0 + x1;
        float g_dot = fma(float(uint(gbv & 0x0Fu)), x0, 0.0f);
        g_dot = fma(float(uint(gbv >> 4)), x1, g_dot);
        float u_dot = fma(float(uint(ubv & 0x0Fu)), x0, 0.0f);
        u_dot = fma(float(uint(ubv >> 4)), x1, u_dot);
        g_acc = fma(gs, g_dot, g_acc);
        g_acc = fma(gb, sum, g_acc);
        u_acc = fma(us, u_dot, u_acc);
        u_acc = fma(ub, sum, u_acc);
    }
    return float2(simd_sum(g_acc), simd_sum(u_acc));
}

static inline void moe_phase1_gate_up_act_u16load_body(
    device const RoutedBlobs& routed,
    constant ExpertOffsets& routed_offsets,
    device const half* x,
    device half* acts,
    uint D,
    uint F,
    uint top_k,
    uint rows_per_tg,
    uint tg_idx,
    uint sg_idx,
    uint lane
) {
    const uint rowg = tg_idx * rows_per_tg + sg_idx;
    if (rowg >= top_k * F) return;
    const uint slot = rowg / F;
    const uint f = rowg % F;

    device const uint8_t* base = routed.blob[slot];
    const ExpertOffsets re = routed_offsets;
    device const uint8_t* gW = base + re.gate_W_off;
    device const uint8_t* uW = base + re.up_W_off;
    device const bfloat* gS = (device const bfloat*)(base + re.gate_s_off);
    device const bfloat* uS = (device const bfloat*)(base + re.up_s_off);
    device const bfloat* gB = (device const bfloat*)(base + re.gate_b_off);
    device const bfloat* uB = (device const bfloat*)(base + re.up_b_off);

    const float2 gu = moe_int4_gate_up_rows_simd_dev_vec_u16load(
        gW, gS, gB, uW, uS, uB, x, f, D, lane);
    if (lane == 0) acts[slot * F + f] = half(clamp(moe_gate_up_activation(gu.x, gu.y), -65504.0f, 65504.0f));
}

kernel void moe_phase1_gate_up_act_u16load(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& routed_offsets [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& F [[buffer(5)]],
    constant uint& top_k [[buffer(6)]],
    device const uint* io_status [[buffer(7)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (!moe_io_ready(io_status)) return;
    // 16 rows per threadgroup with the activation staged in threadgroup
    // memory. Each simdgroup redundantly loads the full x (the shared input),
    // then a barrier makes it visible to the row loops.
    constexpr uint rows_per_tg = 16;
    threadgroup half xt[kMoEXMaxD];
    const uint DD = moe_fc_d(D);
    const uint tid = sg_idx * 32u + lane;
    for (uint i = tid; i < DD; i += 512u) {
        xt[i] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rowg = tg_idx * rows_per_tg + sg_idx;
    if (rowg >= moe_fc_top_k(top_k) * moe_fc_f(F)) return;
    const uint slot = rowg / moe_fc_f(F);
    const uint f = rowg % moe_fc_f(F);

    device const uint8_t* base = routed.blob[slot];
    const ExpertOffsets re = routed_offsets;
    const float2 gu = moe_int4_gate_up_rows_simd_tgmem_u16load(
        xt, base + re.gate_W_off,
        (device const bfloat*)(base + re.gate_s_off),
        (device const bfloat*)(base + re.gate_b_off),
        base + re.up_W_off,
        (device const bfloat*)(base + re.up_s_off),
        (device const bfloat*)(base + re.up_b_off),
        f, DD, lane);
    if (lane == 0) acts[slot * moe_fc_f(F) + f] = half(clamp(moe_gate_up_activation(gu.x, gu.y), -65504.0f, 65504.0f));
}

kernel void moe_phase1_gate_up_act_subset_u16load(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& routed_offsets [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& F [[buffer(5)]],
    constant uint& top_k [[buffer(6)]],
    device const uint* active_slots [[buffer(7)]],
    constant uint& active_count [[buffer(8)]],
    device const uint* io_status [[buffer(9)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (!moe_io_ready(io_status)) return;
    constexpr uint rows_per_tg = 16;
    threadgroup half xt[kMoEXMaxD];
    const uint DD = moe_fc_d(D);
    const uint tid = sg_idx * 32u + lane;
    for (uint i = tid; i < DD; i += 512u) {
        xt[i] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rowg = tg_idx * rows_per_tg + sg_idx;
    if (rowg >= active_count * moe_fc_f(F)) return;
    const uint active_idx = rowg / moe_fc_f(F);
    const uint slot = active_slots[active_idx];
    if (slot >= moe_fc_top_k(top_k)) return;
    const uint f = rowg % moe_fc_f(F);

    device const uint8_t* base = routed.blob[slot];
    const ExpertOffsets re = routed_offsets;
    const float2 gu = moe_int4_gate_up_rows_simd_tgmem_u16load(
        xt, base + re.gate_W_off,
        (device const bfloat*)(base + re.gate_s_off),
        (device const bfloat*)(base + re.gate_b_off),
        base + re.up_W_off,
        (device const bfloat*)(base + re.up_s_off),
        (device const bfloat*)(base + re.up_b_off),
        f, DD, lane);
    if (lane == 0) acts[slot * moe_fc_f(F) + f] = half(clamp(moe_gate_up_activation(gu.x, gu.y), -65504.0f, 65504.0f));
}

kernel void moe_phase1_gate_up_act_u16load_r16(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& routed_offsets [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& F [[buffer(5)]],
    constant uint& top_k [[buffer(6)]],
    device const uint* io_status [[buffer(7)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (!moe_io_ready(io_status)) return;
    constexpr uint rows_per_tg = 16;
    moe_phase1_gate_up_act_u16load_body(
        routed, routed_offsets, x, acts, moe_fc_d(D), moe_fc_f(F),
        moe_fc_top_k(top_k), rows_per_tg, tg_idx, sg_idx, lane);
}

kernel void moe_phase1_gate_up_act_u16load_r8(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& routed_offsets [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& F [[buffer(5)]],
    constant uint& top_k [[buffer(6)]],
    device const uint* io_status [[buffer(7)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (!moe_io_ready(io_status)) return;
    constexpr uint rows_per_tg = 8;
    moe_phase1_gate_up_act_u16load_body(
        routed, routed_offsets, x, acts, moe_fc_d(D), moe_fc_f(F),
        moe_fc_top_k(top_k), rows_per_tg, tg_idx, sg_idx, lane);
}

kernel void moe_phase2_down_reduce_k8(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& routed_offsets [[buffer(1)]],
    device const half* acts [[buffer(2)]],
    device const half* routing_w [[buffer(3)]],
    device const half* residual [[buffer(4)]],
    device half* y [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& F [[buffer(7)]],
    device const uint* io_status [[buffer(8)]],
    uint d [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[8];
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);
    if (d >= DD) return;
    if (!moe_io_ready(io_status)) {
        if (sg_idx == 0 && lane == 0) y[d] = residual[d];
        return;
    }

    device const uint8_t* base = routed.blob[sg_idx];
    const ExpertOffsets re = routed_offsets;
    device const uint8_t* dW = base + re.down_W_off;
    device const bfloat* dS = (device const bfloat*)(base + re.down_s_off);
    device const bfloat* dB = (device const bfloat*)(base + re.down_b_off);
    device const half* act_slot = acts + sg_idx * FF;

    const float value = moe_int4_gemv_row_simd_dev_vec(
        dW, dS, dB, act_slot, d, FF, lane);
    if (lane == 0) partial[sg_idx] = float(routing_w[sg_idx]) * value;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_idx == 0 && lane == 0) {
        float acc = float(residual[d]);
        acc += partial[0]; acc += partial[1]; acc += partial[2]; acc += partial[3];
        acc += partial[4]; acc += partial[5]; acc += partial[6]; acc += partial[7];
        y[d] = half(clamp(acc, -65504.0f, 65504.0f));
    }
}

kernel void moe_affine_phase1_gate_up_act(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& re [[buffer(1)]],
    device const half* x [[buffer(2)]], device half* acts [[buffer(3)]],
    constant uint& D [[buffer(4)]], constant uint& F [[buffer(5)]],
    constant uint& top_k [[buffer(6)]], device const uint* io_status [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (!moe_io_ready(io_status)) return;
    constexpr uint rows_per_tg = 16;
    const uint DD = moe_fc_d(D), FF = moe_fc_f(F), TK = moe_fc_top_k(top_k);
    const uint rowg = tg * rows_per_tg + sg;
    if (rowg >= TK * FF) return;
    const uint slot = rowg / FF, row = rowg % FF;
    device const uint8_t* base = routed.blob[slot];
    const float2 gu = moe_affine_gate_up_rows_simd(
        base + re.gate_W_off, (device const bfloat*)(base + re.gate_s_off),
        (device const bfloat*)(base + re.gate_b_off), base + re.up_W_off,
        (device const bfloat*)(base + re.up_s_off),
        (device const bfloat*)(base + re.up_b_off), x, row, DD, lane);
    if (lane == 0) acts[slot * FF + row] = half(clamp(moe_gate_up_activation(gu.x, gu.y), -65504.0f, 65504.0f));
}

kernel void moe_affine_phase1_gate_up_act_subset(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& re [[buffer(1)]],
    device const half* x [[buffer(2)]], device half* acts [[buffer(3)]],
    constant uint& D [[buffer(4)]], constant uint& F [[buffer(5)]],
    constant uint& top_k [[buffer(6)]], device const uint* active_slots [[buffer(7)]],
    constant uint& active_count [[buffer(8)]], device const uint* io_status [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (!moe_io_ready(io_status)) return;
    constexpr uint rows_per_tg = 16;
    const uint DD = moe_fc_d(D), FF = moe_fc_f(F), TK = moe_fc_top_k(top_k);
    const uint rowg = tg * rows_per_tg + sg;
    if (rowg >= active_count * FF) return;
    const uint slot = active_slots[rowg / FF];
    if (slot >= TK) return;
    const uint row = rowg % FF;
    device const uint8_t* base = routed.blob[slot];
    const float2 gu = moe_affine_gate_up_rows_simd(
        base + re.gate_W_off, (device const bfloat*)(base + re.gate_s_off),
        (device const bfloat*)(base + re.gate_b_off), base + re.up_W_off,
        (device const bfloat*)(base + re.up_s_off),
        (device const bfloat*)(base + re.up_b_off), x, row, DD, lane);
    if (lane == 0) acts[slot * FF + row] = half(clamp(moe_gate_up_activation(gu.x, gu.y), -65504.0f, 65504.0f));
}

kernel void moe_affine_phase2_down_reduce_k8(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& re [[buffer(1)]],
    device const half* acts [[buffer(2)]], device const half* routing_w [[buffer(3)]],
    device const half* residual [[buffer(4)]], device half* y [[buffer(5)]],
    constant uint& D [[buffer(6)]], constant uint& F [[buffer(7)]],
    device const uint* io_status [[buffer(8)]],
    uint d [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    const uint DD = moe_fc_d(D), FF = moe_fc_f(F);
    if (d >= DD) return;
    if (!moe_io_ready(io_status)) {
        if (sg == 0 && lane == 0) y[d] = residual[d];
        return;
    }
    device const uint8_t* base = routed.blob[sg];
    const float value = moe_affine_gemv_row_simd(
        base + re.down_W_off, (device const bfloat*)(base + re.down_s_off),
        (device const bfloat*)(base + re.down_b_off), acts + sg * FF,
        d, FF, lane);
    if (lane == 0) partial[sg] = float(routing_w[sg]) * value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float acc = float(residual[d]);
        for (uint i = 0; i < 8u; ++i) acc += partial[i];
        y[d] = half(clamp(acc, -65504.0f, 65504.0f));
    }
}

// Phase-2 reduce for k != 8. The k8 kernels stay untouched on the golden
// path; here the partial array is sized to the argument buffer's bound and
// simdgroups past k return early rather than reading an unset blob pointer.
kernel void moe_phase2_down_reduce_kn(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& routed_offsets [[buffer(1)]],
    device const half* acts [[buffer(2)]],
    device const half* routing_w [[buffer(3)]],
    device const half* residual [[buffer(4)]],
    device half* y [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& F [[buffer(7)]],
    device const uint* io_status [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    uint d [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[kMaxStreamedExperts];
    const uint K = min(top_k, kMaxStreamedExperts);
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);
    if (d >= DD) return;
    if (!moe_io_ready(io_status)) {
        if (sg_idx == 0 && lane == 0) y[d] = residual[d];
        return;
    }

    // No sg_idx >= K guard: the dispatch launches exactly K simdgroups, so
    // every simdgroup owns a real slot. An early return here would skip the
    // threadgroup_barrier below, which every thread in the group must reach.
    device const uint8_t* base = routed.blob[sg_idx];
    const ExpertOffsets re = routed_offsets;
    device const uint8_t* dW = base + re.down_W_off;
    device const bfloat* dS = (device const bfloat*)(base + re.down_s_off);
    device const bfloat* dB = (device const bfloat*)(base + re.down_b_off);
    device const half* act_slot = acts + sg_idx * FF;

    const float value = moe_int4_gemv_row_simd_dev_vec(
        dW, dS, dB, act_slot, d, FF, lane);
    if (lane == 0) partial[sg_idx] = float(routing_w[sg_idx]) * value;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_idx == 0 && lane == 0) {
        float acc = float(residual[d]);
        // Summed in slot order so the result is bit-identical to the k8
        // kernel's unrolled chain when k == 8.
        for (uint i = 0; i < K; ++i) acc += partial[i];
        y[d] = half(clamp(acc, -65504.0f, 65504.0f));
    }
}

// Phase-2 reduce for k != 8. The k8 kernels stay untouched on the golden
// path; here the partial array is sized to the argument buffer's bound and
// simdgroups past k return early rather than reading an unset blob pointer.
kernel void moe_affine_phase2_down_reduce_kn(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& re [[buffer(1)]],
    device const half* acts [[buffer(2)]], device const half* routing_w [[buffer(3)]],
    device const half* residual [[buffer(4)]], device half* y [[buffer(5)]],
    constant uint& D [[buffer(6)]], constant uint& F [[buffer(7)]],
    device const uint* io_status [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    uint d [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[kMaxStreamedExperts];
    const uint K = min(top_k, kMaxStreamedExperts);
    const uint DD = moe_fc_d(D), FF = moe_fc_f(F);
    if (d >= DD) return;
    if (!moe_io_ready(io_status)) {
        if (sg == 0 && lane == 0) y[d] = residual[d];
        return;
    }
    device const uint8_t* base = routed.blob[sg];
    const float value = moe_affine_gemv_row_simd(
        base + re.down_W_off, (device const bfloat*)(base + re.down_s_off),
        (device const bfloat*)(base + re.down_b_off), acts + sg * FF,
        d, FF, lane);
    if (lane == 0) partial[sg] = float(routing_w[sg]) * value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float acc = float(residual[d]);
        // K, not 8: this variant exists precisely because k differs.
        for (uint i = 0; i < K; ++i) acc += partial[i];
        y[d] = half(clamp(acc, -65504.0f, 65504.0f));
    }
}

// ---------------------------------------------------------------------------
// Phase 1, second layout (StowawayBench moe_phase1_v2; wired only if it wins).
// Same per-row arithmetic as moe_int4_gate_up_rows_simd_tgmem_u16load -- the
// fma order, the s*dot + b*sum factoring and the half rounding are untouched,
// so rows are bit-identical -- with three changes to the load pattern, which
// is what the 38 GB/s was: the activation is staged once by the whole
// threadgroup instead of once per simdgroup (16x fewer staging loads), it is
// read back as half4 (two loads per block instead of eight), and each
// simdgroup carries two rows so one activation read feeds four dots.
// ---------------------------------------------------------------------------
static inline void moe_int4_gate_up_row_pointers(
    device const RoutedBlobs& routed, constant ExpertOffsets& re,
    uint rowg, uint F, uint row_bytes, uint n_groups,
    thread device const uint8_t*& gW, thread device const bfloat*& gS,
    thread device const bfloat*& gB, thread device const uint8_t*& uW,
    thread device const bfloat*& uS, thread device const bfloat*& uB,
    thread uint& slot, thread uint& f)
{
    slot = rowg / F;
    f = rowg - slot * F;
    device const uint8_t* base = routed.blob[slot];
    gW = base + re.gate_W_off + f * row_bytes;
    gS = (device const bfloat*)(base + re.gate_s_off) + f * n_groups;
    gB = (device const bfloat*)(base + re.gate_b_off) + f * n_groups;
    uW = base + re.up_W_off + f * row_bytes;
    uS = (device const bfloat*)(base + re.up_s_off) + f * n_groups;
    uB = (device const bfloat*)(base + re.up_b_off) + f * n_groups;
}

#define MOE_GU_BLOCK(gW, gS, gB, uW, uS, uB, g_acc, u_acc)                       \
    {                                                                            \
        device const ushort* gp = (device const ushort*)(gW + byte_base);        \
        device const ushort* up = (device const ushort*)(uW + byte_base);        \
        const uint gw4 = uint(gp[0]) | (uint(gp[1]) << 16);                      \
        const uint uw4 = uint(up[0]) | (uint(up[1]) << 16);                      \
        const float gs = float(gS[g]);                                           \
        const float gb = float(gB[g]);                                           \
        const float us = float(uS[g]);                                           \
        const float ub = float(uB[g]);                                           \
        const uint gb0 = gw4 & 0xFFu, gb1 = (gw4 >> 8) & 0xFFu;                  \
        const uint gb2 = (gw4 >> 16) & 0xFFu, gb3 = (gw4 >> 24) & 0xFFu;         \
        float g_dot = 0.0f;                                                      \
        g_dot = fma(float(gb0 & 0x0Fu), e0, g_dot); g_dot = fma(float(gb0 >> 4), e1, g_dot); \
        g_dot = fma(float(gb1 & 0x0Fu), e2, g_dot); g_dot = fma(float(gb1 >> 4), e3, g_dot); \
        g_dot = fma(float(gb2 & 0x0Fu), e4, g_dot); g_dot = fma(float(gb2 >> 4), e5, g_dot); \
        g_dot = fma(float(gb3 & 0x0Fu), e6, g_dot); g_dot = fma(float(gb3 >> 4), e7, g_dot); \
        const uint ub0 = uw4 & 0xFFu, ub1 = (uw4 >> 8) & 0xFFu;                  \
        const uint ub2 = (uw4 >> 16) & 0xFFu, ub3 = (uw4 >> 24) & 0xFFu;         \
        float u_dot = 0.0f;                                                      \
        u_dot = fma(float(ub0 & 0x0Fu), e0, u_dot); u_dot = fma(float(ub0 >> 4), e1, u_dot); \
        u_dot = fma(float(ub1 & 0x0Fu), e2, u_dot); u_dot = fma(float(ub1 >> 4), e3, u_dot); \
        u_dot = fma(float(ub2 & 0x0Fu), e4, u_dot); u_dot = fma(float(ub2 >> 4), e5, u_dot); \
        u_dot = fma(float(ub3 & 0x0Fu), e6, u_dot); u_dot = fma(float(ub3 >> 4), e7, u_dot); \
        g_acc = fma(gs, g_dot, g_acc);                                           \
        g_acc = fma(gb, sum, g_acc);                                             \
        u_acc = fma(us, u_dot, u_acc);                                           \
        u_acc = fma(ub, sum, u_acc);                                             \
    }

#define MOE_GU_TAIL(gW, gS, gB, uW, uS, uB, g_acc, u_acc)                        \
    {                                                                            \
        const float gs = float(gS[g]);                                           \
        const float gb = float(gB[g]);                                           \
        const float us = float(uS[g]);                                           \
        const float ub = float(uB[g]);                                           \
        const uint8_t gbv = gW[g * (kMoEGroupSize / 2) + lane];                  \
        const uint8_t ubv = uW[g * (kMoEGroupSize / 2) + lane];                  \
        float g_dot = fma(float(uint(gbv & 0x0Fu)), x0, 0.0f);                   \
        g_dot = fma(float(uint(gbv >> 4)), x1, g_dot);                           \
        float u_dot = fma(float(uint(ubv & 0x0Fu)), x0, 0.0f);                   \
        u_dot = fma(float(uint(ubv >> 4)), x1, u_dot);                           \
        g_acc = fma(gs, g_dot, g_acc);                                           \
        g_acc = fma(gb, sum, g_acc);                                             \
        u_acc = fma(us, u_dot, u_acc);                                           \
        u_acc = fma(ub, sum, u_acc);                                             \
    }

kernel void moe_phase1_gate_up_act_u16load_v2(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& routed_offsets [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& F [[buffer(5)]],
    constant uint& top_k [[buffer(6)]],
    device const uint* io_status [[buffer(7)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]]
) {
    if (!moe_io_ready(io_status)) return;
    constexpr uint rows_per_sg = 2;
    threadgroup half xt[kMoEXMaxD];
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);
    const uint total = moe_fc_top_k(top_k) * FF;
    for (uint i = lid; i < DD; i += lsize) xt[i] = x[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sgs = lsize / 32u;
    const uint row0 = (tg_idx * sgs + sg_idx) * rows_per_sg;
    if (row0 >= total) return;
    const bool two = row0 + 1u < total;
    const uint n_groups = DD / kMoEGroupSize;
    const uint row_bytes = DD / 2;
    device const uint8_t* gW0; device const bfloat* gS0; device const bfloat* gB0;
    device const uint8_t* uW0; device const bfloat* uS0; device const bfloat* uB0;
    device const uint8_t* gW1; device const bfloat* gS1; device const bfloat* gB1;
    device const uint8_t* uW1; device const bfloat* uS1; device const bfloat* uB1;
    uint slot0, f0, slot1 = 0u, f1 = 0u;
    moe_int4_gate_up_row_pointers(routed, routed_offsets, row0, FF, row_bytes, n_groups,
                                  gW0, gS0, gB0, uW0, uS0, uB0, slot0, f0);
    if (two) {
        moe_int4_gate_up_row_pointers(routed, routed_offsets, row0 + 1u, FF, row_bytes, n_groups,
                                      gW1, gS1, gB1, uW1, uS1, uB1, slot1, f1);
    } else {
        gW1 = gW0; gS1 = gS0; gB1 = gB0; uW1 = uW0; uS1 = uS0; uB1 = uB0;
    }

    float g_acc0 = 0.0f, u_acc0 = 0.0f, g_acc1 = 0.0f, u_acc1 = 0.0f;
    const uint full_blocks = n_groups / 4;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        const uint g = blk * 4u + (lane >> 3);
        const uint elem = byte_base * 2u;
        const half4 xa = *((threadgroup const half4*)(xt + elem));
        const half4 xb = *((threadgroup const half4*)(xt + elem + 4u));
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
        MOE_GU_BLOCK(gW0, gS0, gB0, uW0, uS0, uB0, g_acc0, u_acc0)
        if (two) MOE_GU_BLOCK(gW1, gS1, gB1, uW1, uS1, uB1, g_acc1, u_acc1)
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const float x0 = float(xt[g * kMoEGroupSize + lane * 2u]);
        const float x1 = float(xt[g * kMoEGroupSize + lane * 2u + 1u]);
        const float sum = x0 + x1;
        MOE_GU_TAIL(gW0, gS0, gB0, uW0, uS0, uB0, g_acc0, u_acc0)
        if (two) MOE_GU_TAIL(gW1, gS1, gB1, uW1, uS1, uB1, g_acc1, u_acc1)
    }
    const float g0 = simd_sum(g_acc0), u0 = simd_sum(u_acc0);
    const float g1 = simd_sum(g_acc1), u1 = simd_sum(u_acc1);
    if (lane == 0) {
        acts[slot0 * FF + f0] = half(clamp(moe_gate_up_activation(g0, u0), -65504.0f, 65504.0f));
        if (two) acts[slot1 * FF + f1] = half(clamp(moe_gate_up_activation(g1, u1), -65504.0f, 65504.0f));
    }
}

// ============================================================================
// Wide routed-expert kernels (uint4 128-bit loads): hidden D (quantization
// groups of 64, processed in SIMD-32 strides), 4-bit experts with 16-byte-aligned
// rows. Staged x activations and group sums are computed cooperatively once per
// threadgroup.
//
// Each lane reads a group with two 16-byte uint4 loads and applies one scale
// and one bias, where the u16-load kernels take eight 4-byte steps per row.
// Word order inside a group is rotated by lane so threadgroup reads spread over
// banks without bank conflicts.
// ============================================================================

constant constexpr uint kWideMaxD = 2816;
constant constexpr uint kWideMaxGroups = kWideMaxD / kMoEGroupSize;   // 44
constant constexpr uint kWideMaxActs = 12288;                    // K * F bound (e.g. 8 * 1536 or 8 * 1152)

/// One group of a 4-bit row against 64 threadgroup values: sum_j q_j * x_j.
static inline float wide_group_dot(device const uint8_t* group_bytes,
                                   threadgroup const half* xg, uint lane) {
    device const uint4* p = (device const uint4*)group_bytes;
    const uint4 a = p[0];
    const uint4 b = p[1];
    const uint words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float dot = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        const uint w = (i + lane) & 7u;
        const uint word = words[w];
        threadgroup const half* xw = xg + w * 8u;
        for (uint k = 0; k < 8u; ++k) {
            dot = fma(float((word >> (4u * k)) & 0xFu), float(xw[k]), dot);
        }
    }
    return dot;
}

// ---------------------------------------------------------------------------
// NVFP4 experts (Inkling 2 Mini's vendor format, read as shipped).
//
// Each matrix row is E2M1 codes, two per byte (low nibble first, the order
// the 4-bit affine rows use), in `*_W_off`; one signed FP8 E4M3 scale per 16
// values in `*_s_off` (D/16 bytes a row, the space the affine scales and
// biases share); and one fp32 scale for the whole matrix at `*_b_off`
// (amax / denominator from the checkpoint). A weight is
// e2m1(code) * e4m3(block scale) * matrix scale.
//
// Both decodes are arithmetic, after the reference nvfp4_gemv_ids:
// the E2M1 magnitude bits shifted into an fp16 give value * 2^-14 (the
// subnormal 0.5 included) and the E4M3 bits give value * 2^-8, so a row sum
// is rescaled by 2^22 once at the end.
// ---------------------------------------------------------------------------

constant constexpr float kNVFP4Unscale = 4194304.0f;  // 2^14 * 2^8

/// Four E2M1 codes (the low nibble of each byte of `codes`) as value * 2^-14,
/// in byte order: the magnitude bits shifted into an fp16's exponent and
/// mantissa give the value exactly, the subnormal 0.5 included; bit 3 is
/// the sign. Applied to a row word it yields elements 0, 2, 4, 6; to the word
/// shifted right by 4, elements 1, 3, 5, 7.
static inline float4 nvfp4_e2m1x4(uint codes) {
    const uint even = codes & 0x000F000Fu;          // bytes 0 and 2
    const uint odd = (codes >> 8u) & 0x000F000Fu;   // bytes 1 and 3
    const half2 a = as_type<half2>(((even & 0x00070007u) << 9u) | ((even & 0x00080008u) << 12u));
    const half2 b = as_type<half2>(((odd & 0x00070007u) << 9u) | ((odd & 0x00080008u) << 12u));
    return float4(float(a.x), float(b.x), float(a.y), float(b.y));
}

/// Signed E4M3 byte as value * 2^-8 (scales are finite; 0x7F/0xFF never occur).
static inline float nvfp4_e4m3(uint code) {
    return float(as_type<half>(ushort(((code & 0x80u) << 8u) | ((code & 0x7Fu) << 7u))));
}

/// Eight consecutive NVFP4 weights (one 32-bit word of codes) against eight
/// activations, in units of 2^-14.
static inline float nvfp4_dot8(uint w, half4 xa, half4 xb) {
    const float4 lo = nvfp4_e2m1x4(w);
    const float4 hi = nvfp4_e2m1x4(w >> 4u);
    return dot(lo, float4(float(xa.x), float(xa.z), float(xb.x), float(xb.z)))
         + dot(hi, float4(float(xa.y), float(xa.w), float(xb.y), float(xb.w)));
}

// moe_phase1_wide_gate_up_act for NVFP4 experts, same dispatch geometry (16
// rows per threadgroup, one simdgroup per row). Each lane takes eight
// consecutive weights a step, so a simdgroup reads 128 contiguous bytes of
// codes; lanes 2i and 2i+1 share a block scale.
kernel void moe_phase1_wide_gate_up_act_nvfp4(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& re [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    constant uint& F [[buffer(4)]],
    device const uint* active_slots [[buffer(5)]],
    constant uint& active_count [[buffer(6)]],
    device const uint* io_status [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (!moe_io_ready(io_status)) return;
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);

    threadgroup half xt[kWideMaxD];
    for (uint i = tid; i < DD; i += 512u) xt[i] = x[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rowg = tg_idx * 16u + sg_idx;
    if (rowg >= active_count * FF) return;
    const uint slot = active_slots[rowg / FF];
    const uint f = rowg % FF;
    device const uint8_t* base = routed.blob[slot];
    device const uint8_t* g_row = base + re.gate_W_off + f * (DD / 2u);
    device const uint8_t* u_row = base + re.up_W_off + f * (DD / 2u);
    device const uint8_t* g_sc = base + re.gate_s_off + f * (DD / 16u);
    device const uint8_t* u_sc = base + re.up_s_off + f * (DD / 16u);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint elem = lane * 8u; elem < DD; elem += 256u) {
        const half4 xa = *((threadgroup const half4*)(xt + elem));
        const half4 xb = *((threadgroup const half4*)(xt + elem + 4u));
        const uint gw = *((device const uint*)(g_row + elem / 2u));
        const uint uw = *((device const uint*)(u_row + elem / 2u));
        g_acc = fma(nvfp4_e4m3(g_sc[elem / 16u]), nvfp4_dot8(gw, xa, xb), g_acc);
        u_acc = fma(nvfp4_e4m3(u_sc[elem / 16u]), nvfp4_dot8(uw, xa, xb), u_acc);
    }
    const float gs = *(device const float*)(base + re.gate_b_off) * kNVFP4Unscale;
    const float us = *(device const float*)(base + re.up_b_off) * kNVFP4Unscale;
    const float g = simd_sum(g_acc) * gs;
    const float u = simd_sum(u_acc) * us;
    if (lane == 0) acts[slot * FF + f] = half(clamp(moe_gate_up_activation(g, u), -65504.0f, 65504.0f));
}

// Phase 2 (down, weighted sum, residual) for NVFP4 experts, in
// moe_phase2_down_reduce_k8's geometry: one threadgroup per output row, one
// simdgroup per expert slot (32 * top_k threads), eight consecutive weights
// per lane a step. Slots are summed in order, as the k8 kernel does.
kernel void moe_phase2_down_reduce_nvfp4(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& re [[buffer(1)]],
    device const half* acts [[buffer(2)]],
    device const half* routing_w [[buffer(3)]],
    device const half* residual [[buffer(4)]],
    device half* y [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& F [[buffer(7)]],
    device const uint* io_status [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    uint d [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[kMaxStreamedExperts];
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);
    if (d >= DD) return;
    if (!moe_io_ready(io_status)) {
        if (sg_idx == 0 && lane == 0) y[d] = residual[d];
        return;
    }
    device const uint8_t* base = routed.blob[sg_idx];
    device const uint8_t* w_row = base + re.down_W_off + d * (FF / 2u);
    device const uint8_t* sc = base + re.down_s_off + d * (FF / 16u);
    device const half* a = acts + sg_idx * FF;
    float v = 0.0f;
    for (uint elem = lane * 8u; elem < FF; elem += 256u) {
        const half4 xa = *((device const half4*)(a + elem));
        const half4 xb = *((device const half4*)(a + elem + 4u));
        const uint w = *((device const uint*)(w_row + elem / 2u));
        v = fma(nvfp4_e4m3(sc[elem / 16u]), nvfp4_dot8(w, xa, xb), v);
    }
    v = simd_sum(v) * (*(device const float*)(base + re.down_b_off) * kNVFP4Unscale);
    if (lane == 0) partial[sg_idx] = float(routing_w[sg_idx]) * v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_idx == 0 && lane == 0) {
        float acc = float(residual[d]);
        for (uint i = 0; i < top_k; ++i) acc += partial[i];
        y[d] = half(clamp(acc, -65504.0f, 65504.0f));
    }
}

// ---------------------------------------------------------------------------
// GGUF experts (K-quant or Q8_0 blocks kept as the GGUF ships them; see
// gguf_blocks.metal). Each matrix is its rows' blocks back to back at
// `*_W_off`; the scales live inside the blocks, so `*_s_off`/`*_b_off` are
// unused. Same dispatch geometry as the NVFP4 pair above: phase 1 is 16 rows
// per threadgroup, one simdgroup per row; phase 2 one threadgroup per output
// row, one simdgroup per expert slot. A lane takes one sixteen-value chunk a
// step.
// ---------------------------------------------------------------------------

template <uint FMT>
static inline float gguf_moe_dot16(device const uchar* row, uint col, const threadgroup half* x) {
    float w[16];
    gguf_chunk16<FMT>(row, col, w);
    float acc = 0.0f;
    for (uint l = 0u; l < 16u; ++l) acc = fma(w[l], float(x[l]), acc);
    return acc;
}

template <uint FMT>
static inline float gguf_moe_dot16_device(device const uchar* row, uint col, device const half* x) {
    float w[16];
    gguf_chunk16<FMT>(row, col, w);
    float acc = 0.0f;
    for (uint l = 0u; l < 16u; ++l) acc = fma(w[l], float(x[l]), acc);
    return acc;
}

template <uint FMT>
kernel void moe_phase1_gate_up_act_gguf(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& re [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    constant uint& F [[buffer(4)]],
    device const uint* active_slots [[buffer(5)]],
    constant uint& active_count [[buffer(6)]],
    device const uint* io_status [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (!moe_io_ready(io_status)) return;
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);

    threadgroup half xt[kWideMaxD];
    for (uint i = tid; i < DD; i += 512u) xt[i] = x[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rowg = tg_idx * 16u + sg_idx;
    if (rowg >= active_count * FF) return;
    const uint slot = active_slots[rowg / FF];
    const uint f = rowg % FF;
    device const uint8_t* base = routed.blob[slot];
    const uint row_bytes = gguf_row_bytes(FMT, DD);
    device const uchar* g_row = base + re.gate_W_off + f * row_bytes;
    device const uchar* u_row = base + re.up_W_off + f * row_bytes;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint col = lane * 16u; col < DD; col += 512u) {
        g_acc += gguf_moe_dot16<FMT>(g_row, col, xt + col);
        u_acc += gguf_moe_dot16<FMT>(u_row, col, xt + col);
    }
    float g = simd_sum(g_acc);
    float u = simd_sum(u_acc);
    // A matrix with a separate fp32 scale (GGUF NVFP4, and matrices a GGUF
    // requantized from NVFP4 that kept its `.scale`) has it at `*_s_off`;
    // zero means none (offset 0 is always the gate's own blocks).
    if (re.gate_s_off != 0u) g *= *(device const float*)(base + re.gate_s_off);
    if (re.up_s_off != 0u) u *= *(device const float*)(base + re.up_s_off);
    if (lane == 0) acts[slot * FF + f] = half(clamp(moe_gate_up_activation(g, u), -65504.0f, 65504.0f));
}

template <uint FMT>
kernel void moe_phase2_down_reduce_gguf(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& re [[buffer(1)]],
    device const half* acts [[buffer(2)]],
    device const half* routing_w [[buffer(3)]],
    device const half* residual [[buffer(4)]],
    device half* y [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& F [[buffer(7)]],
    device const uint* io_status [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    uint d [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[kMaxStreamedExperts];
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);
    if (d >= DD) return;
    if (!moe_io_ready(io_status)) {
        if (sg_idx == 0 && lane == 0) y[d] = residual[d];
        return;
    }
    device const uint8_t* base = routed.blob[sg_idx];
    device const uchar* w_row = base + re.down_W_off + d * gguf_row_bytes(FMT, FF);
    device const half* a = acts + sg_idx * FF;
    float v = 0.0f;
    for (uint col = lane * 16u; col < FF; col += 512u) {
        v += gguf_moe_dot16_device<FMT>(w_row, col, a + col);
    }
    v = simd_sum(v);
    if (re.down_s_off != 0u) v *= *(device const float*)(base + re.down_s_off);
    if (lane == 0) partial[sg_idx] = float(routing_w[sg_idx]) * v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_idx == 0 && lane == 0) {
        float acc = float(residual[d]);
        for (uint i = 0; i < top_k; ++i) acc += partial[i];
        y[d] = half(clamp(acc, -65504.0f, 65504.0f));
    }
}

#define GGUF_MOE_KERNELS(SUFFIX, FMT) \
template [[host_name("moe_phase1_gate_up_act_gguf_" #SUFFIX)]] kernel void \
moe_phase1_gate_up_act_gguf<FMT>( \
    device const RoutedBlobs&, constant ExpertOffsets&, device const half*, device half*, \
    constant uint&, device const uint*, constant uint&, device const uint*, constant uint&, \
    uint, uint, uint, uint); \
template [[host_name("moe_phase2_down_reduce_gguf_" #SUFFIX)]] kernel void \
moe_phase2_down_reduce_gguf<FMT>( \
    device const RoutedBlobs&, constant ExpertOffsets&, device const half*, device const half*, \
    device const half*, device half*, constant uint&, constant uint&, device const uint*, \
    constant uint&, uint, uint, uint);

GGUF_MOE_KERNELS(q3_k, kGGUFFormatQ3K)
GGUF_MOE_KERNELS(q4_k, kGGUFFormatQ4K)
GGUF_MOE_KERNELS(q5_k, kGGUFFormatQ5K)
GGUF_MOE_KERNELS(q6_k, kGGUFFormatQ6K)
GGUF_MOE_KERNELS(q8_0, kGGUFFormatQ8_0)
GGUF_MOE_KERNELS(iq2_xxs, kGGUFFormatIQ2_XXS)
GGUF_MOE_KERNELS(iq2_xs, kGGUFFormatIQ2_XS)
GGUF_MOE_KERNELS(iq2_s, kGGUFFormatIQ2_S)
GGUF_MOE_KERNELS(iq3_xxs, kGGUFFormatIQ3_XXS)
GGUF_MOE_KERNELS(iq3_s, kGGUFFormatIQ3_S)
GGUF_MOE_KERNELS(iq4_nl, kGGUFFormatIQ4_NL)
GGUF_MOE_KERNELS(iq4_xs, kGGUFFormatIQ4_XS)
GGUF_MOE_KERNELS(q4_0, kGGUFFormatQ4_0)
GGUF_MOE_KERNELS(q4_1, kGGUFFormatQ4_1)
GGUF_MOE_KERNELS(q5_0, kGGUFFormatQ5_0)
GGUF_MOE_KERNELS(q5_1, kGGUFFormatQ5_1)
GGUF_MOE_KERNELS(q2_0, kGGUFFormatQ2_0)
GGUF_MOE_KERNELS(nvfp4, kGGUFFormatNVFP4)
GGUF_MOE_KERNELS(iq1_s, kGGUFFormatIQ1_S)
GGUF_MOE_KERNELS(iq1_m, kGGUFFormatIQ1_M)

// Phase 1 (gate, up, activation) for `active_count` slots listed in
// `active_slots` (the identity list for a full layer). 16 rows per
// threadgroup, one simdgroup per row.
kernel void moe_phase1_wide_gate_up_act(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& re [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    constant uint& F [[buffer(4)]],
    device const uint* active_slots [[buffer(5)]],
    constant uint& active_count [[buffer(6)]],
    device const uint* io_status [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (!moe_io_ready(io_status)) return;
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);
    const uint nG = DD / kMoEGroupSize;
    const uint row_bytes = DD / 2u;

    threadgroup half xt[kWideMaxD];
    threadgroup float xsum[kWideMaxGroups];

    // Cooperative staged loading of x (no redundant loads across SIMD groups)
    for (uint i = tid; i < DD; i += 512u) xt[i] = x[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute activation group sums once per threadgroup across all nG groups
    if (tid < nG) {
        float s = 0.0f;
        threadgroup const half* xg = xt + tid * kMoEGroupSize;
        for (uint j = 0; j < kMoEGroupSize; ++j) {
            s += float(xg[j]);
        }
        xsum[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rowg = tg_idx * 16u + sg_idx;
    if (rowg >= active_count * FF) return;
    const uint slot = active_slots[rowg / FF];
    const uint f = rowg % FF;
    device const uint8_t* base = routed.blob[slot];

    device const uint8_t* g_row = base + re.gate_W_off + f * row_bytes;
    device const uint8_t* u_row = base + re.up_W_off + f * row_bytes;
    device const bfloat* gS = (device const bfloat*)(base + re.gate_s_off) + f * nG;
    device const bfloat* gB = (device const bfloat*)(base + re.gate_b_off) + f * nG;
    device const bfloat* uS = (device const bfloat*)(base + re.up_s_off) + f * nG;
    device const bfloat* uB = (device const bfloat*)(base + re.up_b_off) + f * nG;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint g = lane; g < nG; g += 32u) {
        threadgroup const half* xg = xt + g * kMoEGroupSize;
        const float gd = wide_group_dot(g_row + g * 32u, xg, lane);
        const float ud = wide_group_dot(u_row + g * 32u, xg, lane);
        const float s = xsum[g];
        g_acc = fma(float(gS[g]), gd, fma(float(gB[g]), s, g_acc));
        u_acc = fma(float(uS[g]), ud, fma(float(uB[g]), s, u_acc));
    }
    const float g = simd_sum(g_acc);
    const float u = simd_sum(u_acc);
    if (lane == 0) acts[slot * FF + f] = half(clamp(moe_gate_up_activation(g, u), -65504.0f, 65504.0f));
}

// Phase 2 (down, weighted sum, residual): 32 / K rows per threadgroup, one
// simdgroup per (row, slot); the K activation vectors and their group sums are
// staged once per threadgroup. Slots are summed in order, as the kn kernel does.
kernel void moe_phase2_wide_down_reduce(
    device const RoutedBlobs& routed [[buffer(0)]],
    constant ExpertOffsets& re [[buffer(1)]],
    device const half* acts [[buffer(2)]],
    device const half* routing_w [[buffer(3)]],
    device const half* residual [[buffer(4)]],
    device half* y [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& F [[buffer(7)]],
    device const uint* io_status [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint K = top_k;
    const uint rows = 32u / K;
    const uint e = sg_idx % K;
    const uint r = sg_idx / K;
    const uint d = tg_idx * rows + r;
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);
    if (!moe_io_ready(io_status)) {
        if (e == 0 && lane == 0 && d < DD) y[d] = residual[d];
        return;
    }
    const uint nG = FF / kMoEGroupSize;
    threadgroup half at[kWideMaxActs];
    threadgroup float asum[kMaxStreamedExperts * kWideMaxGroups];
    threadgroup float partial[32];
    for (uint i = tid; i < K * FF; i += 1024u) at[i] = acts[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < K * nG; idx += 1024u) {
        const uint slot = idx / nG, g = idx % nG;
        threadgroup const half* a = at + slot * FF + g * kMoEGroupSize;
        float s = 0.0f;
        for (uint j = 0; j < kMoEGroupSize; ++j) s += float(a[j]);
        asum[slot * kWideMaxGroups + g] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float v = 0.0f;
    if (d < DD) {
        device const uint8_t* base = routed.blob[e];
        const uint row_bytes = FF / 2u;
        device const uint8_t* w_row = base + re.down_W_off + d * row_bytes;
        device const bfloat* dS = (device const bfloat*)(base + re.down_s_off) + d * nG;
        device const bfloat* dB = (device const bfloat*)(base + re.down_b_off) + d * nG;
        for (uint g = lane; g < nG; g += 32u) {
            const float dot = wide_group_dot(w_row + g * 32u,
                                             at + e * FF + g * kMoEGroupSize, lane);
            v = fma(float(dS[g]), dot, fma(float(dB[g]), asum[e * kWideMaxGroups + g], v));
        }
    }
    v = simd_sum(v);
    if (lane == 0) partial[sg_idx] = float(routing_w[e]) * v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0 && lane == 0 && d < DD) {
        float acc = float(residual[d]);
        for (uint i = 0; i < K; ++i) acc += partial[r * K + i];
        y[d] = half(clamp(acc, -65504.0f, 65504.0f));
    }
}

struct TaggedRouterPublishParams {
    uint tag_shifted;        // (gen8 & 0xFFu) << 24, gen8 in 1..255
    uint top_k;              // K (<= 16)
    uint num_experts;        // NE (<= 512)
    uint publish_prediction; // 0 or 1: also publish K predicted next-layer expert IDs
    uint publish_tempo;      // 0 or 1: also publish K fp16 weights + 2*NE fp32 logit halves
};

/// Publishes router outputs directly into `.storageModeShared` memory as
/// self-tagged 32-bit atomic words (`[31:24] = gen8`, `[23:0] = payload`).
/// Tag and payload travel together in each atomic store so the CPU never reads
/// non-atomic shared memory behind a separate ready flag.
/// Dispatch: 1 threadgroup of 32 threads.
kernel void moe_publish_tagged_router(
    device const uint* topk_indices [[buffer(0)]],
    device const half* topk_weights [[buffer(1)]],
    device const float* router_logits [[buffer(2)]],
    device const uint* pred_indices [[buffer(3)]],
    device atomic_uint* mailbox [[buffer(4)]],
    constant TaggedRouterPublishParams& params [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint tag = params.tag_shifted;
    const uint k = min(params.top_k, kMaxStreamedExperts);
    if (lane < k) {
        const uint idx = topk_indices[lane] & 0x00FFFFFFu;
        atomic_store_explicit(&mailbox[lane], tag | idx, memory_order_relaxed);
    }
    uint base = k;
    if (params.publish_prediction != 0u) {
        if (lane < k) {
            const uint pidx = pred_indices[lane] & 0x00FFFFFFu;
            atomic_store_explicit(&mailbox[base + lane], tag | pidx, memory_order_relaxed);
        }
        base += k;
    }
    if (params.publish_tempo != 0u) {
        if (lane < k) {
            const uint wbits = uint(as_type<ushort>(topk_weights[lane]));
            atomic_store_explicit(&mailbox[base + lane], tag | wbits, memory_order_relaxed);
        }
        base += k;
        const uint ne = params.num_experts;
        for (uint e = lane; e < ne; e += 32u) {
            const uint fbits = as_type<uint>(router_logits[e]);
            atomic_store_explicit(&mailbox[base + 2u * e],
                                  tag | (fbits & 0xFFFFu),
                                  memory_order_relaxed);
            atomic_store_explicit(&mailbox[base + 2u * e + 1u],
                                  tag | (fbits >> 16u),
                                  memory_order_relaxed);
        }
    }
}

/// Optional profiler-only 1-thread marker encoded right before
/// `encodeWaitForEvent` when `STOWAWAY_CAUSAL_PROFILE` is enabled, allowing
/// the CPU worker to verify whether it signaled the shared event before the
/// GPU reached the wait.
kernel void moe_mark_wait_reached(
    device atomic_uint* wait_reached [[buffer(0)]],
    constant uint& seq [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid == 0u) {
        atomic_store_explicit(wait_reached, seq, memory_order_relaxed);
    }
}
