#include <metal_stdlib>
using namespace metal;

#if defined(__HAVE_TENSOR__)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

constant constexpr uint kPrefillGroupSize = 64;
constant constexpr uint kPrefillRmsMaxSimdGroups = 8;
// 512, for Qwen3.8-Flash-Next. This sizes a threadgroup score array AND
// clamps the scored range (`NE = min(num_experts, ...)`), so a model with more
// experts than this does not fail -- it silently scores only the first N and
// routes as if the rest did not exist. 512 floats is 2 KiB of threadgroup
// memory, well inside the limit.
constant constexpr uint kPrefillRouterMaxExperts = 512;
constant constexpr uint kPrefillRouterMaxTopK = 64;
constant constexpr uint kPrefillAttentionMaxSimdGroups = 16;
constant constexpr uint kPrefillMaxTileExperts = 16;
constant constexpr float kPrefillGeluSqrt2OverPi = 0.7978845608028654f;
constant constexpr float kPrefillGeluCubicCoeff = 0.044715f;
constant uint FC_PREFILL_KV_RING_CAP [[function_constant(76)]];
// Unset/false = gelu_pytorch_tanh, true = silu (Qwen 3.6 SwiGLU).
constant bool FC_PREFILL_ACT_SILU [[function_constant(77)]];
// Packed affine weight width for chunked embedding, projections, and routed
// experts. Leaving it unset preserves the original INT4 specialization.
constant uint FC_PREFILL_AFFINE_BITS [[function_constant(78)]];
constant uint FC_PREFILL_ROUTER_BITS [[function_constant(79)]];
// Softcapped SwiGLU for Inkling 2 (situ)
constant bool FC_PREFILL_ACT_SITU [[function_constant(120)]];
// Routed experts stored in NVFP4 (see moe.metal's NVFP4 section) rather than
// affine; only the simdgroup-matrix routed kernels read them.
constant bool FC_PREFILL_EXPERT_NVFP4 [[function_constant(121)]];
static inline bool prefill_expert_nvfp4() {
    return is_function_constant_defined(FC_PREFILL_EXPERT_NVFP4) && FC_PREFILL_EXPERT_NVFP4;
}
// Routed experts kept in a GGUF block format (gguf_blocks.metal's format
// codes); 0 or undefined means affine or NVFP4.
constant uint FC_PREFILL_EXPERT_GGUF [[function_constant(122)]];
static inline uint prefill_expert_gguf() {
    return is_function_constant_defined(FC_PREFILL_EXPERT_GGUF) ? FC_PREFILL_EXPERT_GGUF : 0u;
}

static inline uint prefill_affine_bits() {
    return is_function_constant_defined(FC_PREFILL_AFFINE_BITS)
        ? FC_PREFILL_AFFINE_BITS : 4u;
}

static inline uint prefill_affine_value(
    device const uint8_t* packed,
    uint element,
    uint bits
) {
    const uint bit_offset = element * bits;
    const uint byte_offset = bit_offset >> 3;
    const uint shift = bit_offset & 7u;
    uint word = uint(packed[byte_offset]);
    if (shift + bits > 8u) {
        word |= uint(packed[byte_offset + 1u]) << 8u;
    }
    return (word >> shift) & ((1u << bits) - 1u);
}

static inline float prefill_gelu_pytorch_tanh(float x) {
    const float x3 = x * x * x;
    float inner = kPrefillGeluSqrt2OverPi * (x + kPrefillGeluCubicCoeff * x3);
    inner = clamp(inner, -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

static inline float prefill_hidden_activation(float x) {
    if (is_function_constant_defined(FC_PREFILL_ACT_SILU) &&
        FC_PREFILL_ACT_SILU) {
        return x / (1.0f + exp(-x));
    }
    return prefill_gelu_pytorch_tanh(x);
}

static inline float prefill_moe_activation(float gate, float up) {
    if (is_function_constant_defined(FC_PREFILL_ACT_SITU) && FC_PREFILL_ACT_SITU) {
        float g_cap = 4.0f * tanh(gate * 0.25f);
        float g_act = g_cap * (1.0f / (1.0f + exp(-gate)));
        float u_cap = 25.0f * tanh(up * 0.04f);
        return g_act * u_cap;
    }
    return prefill_hidden_activation(gate) * up;
}
kernel void prefill_embed_lookup_affine_block(
    device const uint8_t* table     [[buffer(0)]],
    device const bfloat*  scales    [[buffer(1)]],
    device const bfloat*  biases    [[buffer(2)]],
    device const uint*    tokens    [[buffer(3)]],
    device half*          out       [[buffer(4)]],
    constant uint&        T         [[buffer(5)]],
    constant uint&        D         [[buffer(6)]],
    constant float&       out_scale [[buffer(7)]],
    constant uint&        vocab     [[buffer(8)]],
    uint2                 gid       [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (t >= T || d >= D) return;

    const uint token = tokens[t];
    // OOB token guard: the CPU clamps routed token ids, but a clamped id can
    // still land at the table edge; never index past the vocab rows. Zero
    // embeddings keep the prefill pipeline well-defined for OOB tokens.
    if (token >= vocab) {
        out[t * D + d] = half(0.0f);
        return;
    }
    const uint groups_per_row = D / kPrefillGroupSize;
    const uint bits = prefill_affine_bits();
    const uint row_bytes = D * bits / 8u;
    device const uint8_t* row_q = table + token * row_bytes;
    device const bfloat*  row_s = scales + token * groups_per_row;
    device const bfloat*  row_b = biases + token * groups_per_row;

    const uint q = prefill_affine_value(row_q, d, bits);
    const float s = float(row_s[d / kPrefillGroupSize]);
    const float b = float(row_b[d / kPrefillGroupSize]);
    out[t * D + d] = half((float(q) * s + b) * out_scale);
}

static inline float prefill_rms_block_inv(
    device const half* x,
    uint D,
    float eps,
    uint lid,
    uint lsize,
    uint simd_lane_id,
    uint simd_group_id,
    uint simdgroups,
    threadgroup float* partial
) {
    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        float v = float(x[i]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        float v = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        v = simd_sum(v);
        if (simd_lane_id == 0) {
            partial[0] = rsqrt(v / float(D) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_bf16w_block(
    device const half*   x       [[buffer(0)]],
    device const bfloat* weight  [[buffer(1)]],
    device half*         out     [[buffer(2)]],
    constant uint&       T       [[buffer(3)]],
    constant uint&       D       [[buffer(4)]],
    constant float&      eps     [[buffer(5)]],
    uint                 row     [[threadgroup_position_in_grid]],
    uint                 lid     [[thread_position_in_threadgroup]],
    uint                 lsize   [[threads_per_threadgroup]],
    uint                 lane    [[thread_index_in_simdgroup]],
    uint                 sg      [[simdgroup_index_in_threadgroup]],
    uint                 sgs     [[simdgroups_per_threadgroup]]
) {
    if (row >= T) return;
    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    device const half* xr = x + row * D;
    device half* yr = out + row * D;
    const float inv = prefill_rms_block_inv(xr, D, eps, lid, lsize, lane, sg, sgs, partial);

    for (uint i = lid; i < D; i += lsize) {
        yr[i] = half(float(xr[i]) * inv * float(weight[i]));
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_bf16w_perhead_block(
    device const half*   x                   [[buffer(0)]],
    device const bfloat* weight              [[buffer(1)]],
    device half*         out                 [[buffer(2)]],
    constant uint&       T                   [[buffer(3)]],
    constant uint&       head_dim            [[buffer(4)]],
    constant uint&       num_heads           [[buffer(5)]],
    constant uint&       token_stride_elems  [[buffer(6)]],
    constant float&      eps                 [[buffer(7)]],
    uint3                tg                  [[threadgroup_position_in_grid]],
    uint3                lid3                [[thread_position_in_threadgroup]],
    uint3                lsize3              [[threads_per_threadgroup]],
    uint                 lane                [[thread_index_in_simdgroup]],
    uint                 sg                  [[simdgroup_index_in_threadgroup]],
    uint                 sgs                 [[simdgroups_per_threadgroup]]
) {
    const uint h = tg.x;
    const uint t = tg.y;
    const uint lid = lid3.x;
    const uint lsize = lsize3.x;
    if (t >= T || h >= num_heads) return;

    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    device const half* xh = x + t * token_stride_elems + h * head_dim;
    device half* yh = out + t * token_stride_elems + h * head_dim;
    const float inv = prefill_rms_block_inv(xh, head_dim, eps, lid, lsize, lane, sg, sgs, partial);

    for (uint i = lid; i < head_dim; i += lsize) {
        yh[i] = half(float(xh[i]) * inv * float(weight[i]));
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_no_scale_perhead_block(
    device const half*   x                   [[buffer(0)]],
    device half*         out                 [[buffer(1)]],
    constant uint&       T                   [[buffer(2)]],
    constant uint&       head_dim            [[buffer(3)]],
    constant uint&       num_heads           [[buffer(4)]],
    constant uint&       token_stride_elems  [[buffer(5)]],
    constant float&      eps                 [[buffer(6)]],
    uint3                tg                  [[threadgroup_position_in_grid]],
    uint3                lid3                [[thread_position_in_threadgroup]],
    uint3                lsize3              [[threads_per_threadgroup]],
    uint                 lane                [[thread_index_in_simdgroup]],
    uint                 sg                  [[simdgroup_index_in_threadgroup]],
    uint                 sgs                 [[simdgroups_per_threadgroup]]
) {
    const uint h = tg.x;
    const uint t = tg.y;
    const uint lid = lid3.x;
    const uint lsize = lsize3.x;
    if (t >= T || h >= num_heads) return;

    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    device const half* xh = x + t * token_stride_elems + h * head_dim;
    device half* yh = out + t * token_stride_elems + h * head_dim;
    const float inv = prefill_rms_block_inv(xh, head_dim, eps, lid, lsize, lane, sg, sgs, partial);

    for (uint i = lid; i < head_dim; i += lsize) {
        yh[i] = half(float(xh[i]) * inv);
    }
}

struct PrefillTokenExpertPairMSL {
    uint token;
    uint expert;
    uint rank;
    uint weight_bits_and_reserved;
};

struct PrefillStreamedRoutedBlobsMSL {
    device const uint8_t* blob[kPrefillMaxTileExperts];
};

struct PrefillGroupedRoutedMoEStreamedParamsMSL {
    uint pair_start;
    uint pair_count;
    uint D;
    uint F;
    uint top_k;
    uint hidden_stride_elements;
    uint live_expert_count;
    uint local_expert_0;
    uint local_expert_1;
    uint local_expert_2;
    uint local_expert_3;
    uint local_expert_4;
    uint local_expert_5;
    uint local_expert_6;
    uint local_expert_7;
    uint local_expert_8;
    uint local_expert_9;
    uint local_expert_10;
    uint local_expert_11;
    uint local_expert_12;
    uint local_expert_13;
    uint local_expert_14;
    uint local_expert_15;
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

static inline uint prefill_streamed_local_expert_id(
    constant PrefillGroupedRoutedMoEStreamedParamsMSL& p,
    uint slot
) {
    switch (slot) {
        case 0: return p.local_expert_0;
        case 1: return p.local_expert_1;
        case 2: return p.local_expert_2;
        case 3: return p.local_expert_3;
        case 4: return p.local_expert_4;
        case 5: return p.local_expert_5;
        case 6: return p.local_expert_6;
        case 7: return p.local_expert_7;
        case 8: return p.local_expert_8;
        case 9: return p.local_expert_9;
        case 10: return p.local_expert_10;
        case 11: return p.local_expert_11;
        case 12: return p.local_expert_12;
        case 13: return p.local_expert_13;
        case 14: return p.local_expert_14;
        default: return p.local_expert_15;
    }
}

static inline float prefill_moe_affine_gemv_row_dev(
    device const uint8_t* W,
    device const bfloat* S,
    device const bfloat* B,
    device const half* x,
    uint row,
    uint N
) {
    const uint groups = N / kPrefillGroupSize;
    const uint bits = prefill_affine_bits();
    const uint row_bytes = N * bits / 8u;
    device const uint8_t* W_row = W + row * row_bytes;
    device const bfloat* s_row = S + row * groups;
    device const bfloat* b_row = B + row * groups;

    float acc = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const float scale = float(s_row[g]);
        const float bias = float(b_row[g]);
        device const half* xg = x + g * kPrefillGroupSize;
        float dot_qx = 0.0f;
        float sum_x = 0.0f;
        if (bits == 4u) {
            device const uint8_t* Wg = W_row + g * (kPrefillGroupSize / 2u);
            for (uint k = 0; k < kPrefillGroupSize / 2u; ++k) {
                const uint8_t packed = Wg[k];
                const float x0 = float(xg[2u * k]);
                const float x1 = float(xg[2u * k + 1u]);
                dot_qx = fma(float(uint(packed & 0x0Fu)), x0, dot_qx);
                dot_qx = fma(float(uint(packed >> 4)), x1, dot_qx);
                sum_x += x0 + x1;
            }
        } else {
            const uint group_base = g * kPrefillGroupSize;
            for (uint k = 0; k < kPrefillGroupSize; ++k) {
                const float xv = float(xg[k]);
                const uint q = prefill_affine_value(W_row, group_base + k, bits);
                dot_qx = fma(float(q), xv, dot_qx);
                sum_x += xv;
            }
        }
        acc = fma(scale, dot_qx, acc);
        acc = fma(bias, sum_x, acc);
    }
    return acc;
}

kernel void prefill_router_block(
    device const uint8_t* W                [[buffer(0)]],
    device const bfloat*  scales           [[buffer(1)]],
    device const bfloat*  biases           [[buffer(2)]],
    device const half*    hidden           [[buffer(3)]],
    device const bfloat*  effective_scale  [[buffer(4)]],
    device const bfloat*  per_expert_scale [[buffer(5)]],
    device uint*          out_indices      [[buffer(6)]],
    device half*          out_weights      [[buffer(7)]],
    constant uint&        T                [[buffer(8)]],
    constant uint&        num_experts      [[buffer(9)]],
    constant uint&        D                [[buffer(10)]],
    constant uint&        top_k            [[buffer(11)]],
    constant uint&        hidden_stride    [[buffer(12)]],
    // use_scores != 0: the scores were computed by prefill_router_scores_sgmm
    // and this kernel only selects; otherwise it computes them per row.
    device const float*   precomputed      [[buffer(13)]],
    constant uint&        use_scores       [[buffer(14)]],
    // sigmoid_select != 0: LFM2 routing -- select on sigmoid(score) +
    // selection_bias, weight by the unbiased sigmoid over the selection's sum
    // plus 1e-6 (the decode path's router_topk_select_sigmoid_bias).
    device const float*   selection_bias   [[buffer(15)]],
    constant uint&        sigmoid_select   [[buffer(16)]],
    constant float&       route_scale      [[buffer(17)]],
    uint                  row              [[threadgroup_position_in_grid]],
    uint                  tid              [[thread_position_in_threadgroup]],
    uint                  tg_size          [[threads_per_threadgroup]]
) {
    if (row >= T) return;
    threadgroup float scores[kPrefillRouterMaxExperts];
    const uint NE = min(num_experts, kPrefillRouterMaxExperts);
    const uint KK = min(top_k, kPrefillRouterMaxTopK);
    device const half* row_hidden = hidden + row * hidden_stride;

    if (use_scores != 0u) {
        for (uint e = tid; e < NE; e += tg_size) {
            scores[e] = precomputed[row * num_experts + e];
        }
    } else
    for (uint e = tid; e < NE; e += tg_size) {
        const uint n_groups = D / kPrefillGroupSize;
        const uint bits = is_function_constant_defined(FC_PREFILL_ROUTER_BITS)
            ? FC_PREFILL_ROUTER_BITS : 8u;
        const uint row_bytes = D * bits / 8u;
        device const uint8_t* W_row = W + e * row_bytes;
        device const bfloat* s_row = scales + e * n_groups;
        device const bfloat* b_row = biases + e * n_groups;

        float acc = 0.0f;
        // bits == 16: the router was promoted to the checkpoint's own bf16.
        // `row_bytes` above is already D * 16 / 8, the byte length of a bf16
        // row, so only the read changes. Kept in step with the decode path in
        // moe.metal -- prefill and decode must agree on routing or a prompt
        // and its continuation would select different experts.
        if (bits == 16u) {
            device const bfloat* W_bf = (device const bfloat*)W_row;
            for (uint g = 0; g < n_groups; ++g) {
                device const half* xg = row_hidden + g * kPrefillGroupSize;
                device const bfloat* eg = effective_scale + g * kPrefillGroupSize;
                for (uint k = 0; k < kPrefillGroupSize; ++k) {
                    const uint idx = g * kPrefillGroupSize + k;
                    acc = fma(float(W_bf[idx]),
                              float(xg[k]) * float(eg[k]), acc);
                }
            }
        } else {
        for (uint g = 0; g < n_groups; ++g) {
            float s = float(s_row[g]);
            float b = float(b_row[g]);
            device const half* xg = row_hidden + g * kPrefillGroupSize;
            device const bfloat* eg = effective_scale + g * kPrefillGroupSize;
            float dot_qx = 0.0f;
            float sum_x = 0.0f;
            for (uint k = 0; k < kPrefillGroupSize; ++k) {
                float q = float(prefill_affine_value(
                    W_row, g * kPrefillGroupSize + k, bits));
                float xv = float(xg[k]) * float(eg[k]);
                dot_qx = fma(q, xv, dot_qx);
                sum_x += xv;
            }
            acc = fma(s, dot_qx, acc);
            acc = fma(b, sum_x, acc);
        }
        }
        scores[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0 && sigmoid_select != 0u) {
        uint top_idx[kPrefillRouterMaxTopK];
        float top_key[kPrefillRouterMaxTopK];
        for (uint i = 0; i < KK; ++i) {
            top_idx[i] = 0u;
            top_key[i] = -INFINITY;
        }
        for (uint e = 0; e < NE; ++e) {
            const float key = 1.0f / (1.0f + exp(-scores[e])) + selection_bias[e];
            if (KK == 0 || !(key >= top_key[KK - 1])) continue;
            uint pos = KK;
            for (uint i = 0; i < KK; ++i) {
                if (key > top_key[i] || (key == top_key[i] && e < top_idx[i])) {
                    pos = i;
                    break;
                }
            }
            if (pos >= KK) continue;
            for (uint i = KK - 1; i > pos; --i) {
                top_idx[i] = top_idx[i - 1];
                top_key[i] = top_key[i - 1];
            }
            top_idx[pos] = e;
            top_key[pos] = key;
        }
        float sig[kPrefillRouterMaxTopK];
        float sum = 0.0f;
        for (uint i = 0; i < KK; ++i) {
            sig[i] = 1.0f / (1.0f + exp(-scores[top_idx[i]]));
            sum += sig[i];
        }
        const float inv = route_scale / (sum + 1e-6f);
        for (uint i = 0; i < KK; ++i) {
            out_indices[row * top_k + i] = top_idx[i];
            out_weights[row * top_k + i] = half(sig[i] * inv);
        }
        return;
    }

    if (tid == 0) {
        uint top_idx[kPrefillRouterMaxTopK];
        float top_score[kPrefillRouterMaxTopK];
        for (uint i = 0; i < kPrefillRouterMaxTopK; ++i) {
            top_idx[i] = 0u;
            top_score[i] = -INFINITY;
        }

        for (uint e = 0; e < NE; ++e) {
            float s = scores[e];
            // Strictly less than, mirroring the decode router. `<=` skipped an
            // expert on an exact tie with the k-th score, while decode admitted
            // it and let the lower-index tie-break decide -- so a prompt and its
            // continuation could select different experts for identical logits,
            // which this kernel's own nearby comment forbids.
            if (KK > 0 && s < top_score[KK - 1]) continue;
            uint pos = KK;
            for (uint i = 0; i < KK; ++i) {
                if (s > top_score[i] || (s == top_score[i] && e < top_idx[i])) {
                    pos = i;
                    break;
                }
            }
            if (pos >= KK) continue;
            for (uint i = KK - 1; i > pos; --i) {
                top_idx[i] = top_idx[i - 1];
                top_score[i] = top_score[i - 1];
            }
            top_idx[pos] = e;
            top_score[pos] = s;
        }

        float max_s = top_score[0];
        float sum_exp = 0.0f;
        float exps[kPrefillRouterMaxTopK];
        for (uint i = 0; i < KK; ++i) {
            float e = fast::exp(top_score[i] - max_s);
            exps[i] = e;
            sum_exp += e;
        }
        for (uint i = 0; i < KK; ++i) {
            const uint expert_idx = top_idx[i];
            const float w = exps[i] / sum_exp;
            const float gain = float(per_expert_scale[expert_idx]);
            out_indices[row * top_k + i] = expert_idx;
            out_weights[row * top_k + i] = half(w * gain);
        }
    }
}

kernel void prefill_moe_reduce_token_major(
    device const half* route_partials [[buffer(0)]],
    device const half* route_weights  [[buffer(1)]],
    device half*       h2             [[buffer(2)]],
    constant uint&     T              [[buffer(3)]],
    constant uint&     top_k          [[buffer(4)]],
    constant uint&     D              [[buffer(5)]],
    uint2              gid            [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (t >= T || d >= D) return;

    float acc = 0.0f;
    for (uint r = 0; r < top_k; ++r) {
        const uint partial_index = (t * top_k + r) * D + d;
        acc = fma(float(route_weights[t * top_k + r]),
                  float(route_partials[partial_index]),
                  acc);
    }
    h2[t * D + d] = half(clamp(acc, -65504.0f, 65504.0f));
}

kernel void prefill_grouped_routed_moe_batched_phase1(
    device const half*                                   hidden               [[buffer(0)]],
    device const PrefillTokenExpertPairMSL*              sorted_pairs         [[buffer(1)]],
    device half*                                         gate_up_act_scratch  [[buffer(7)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed               [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p                    [[buffer(10)]],
    uint2                                                gid                  [[thread_position_in_grid]]
) {
    const uint f = gid.x;
    const uint pair_local = gid.y;
    if (f >= p.F || pair_local >= p.pair_count) return;

    const PrefillTokenExpertPairMSL pair = sorted_pairs[p.pair_start + pair_local];
    uint local_slot = kPrefillMaxTileExperts;
    for (uint slot = 0; slot < p.live_expert_count; ++slot) {
        if (prefill_streamed_local_expert_id(p, slot) == pair.expert) {
            local_slot = slot;
            break;
        }
    }
    if (local_slot >= p.live_expert_count) return;

    device const uint8_t* expert = routed.blob[local_slot];
    device const half* x = hidden + pair.token * p.hidden_stride_elements;
    device const uint8_t* gate_W = expert + p.gate_W_off;
    device const bfloat* gate_s = reinterpret_cast<device const bfloat*>(expert + p.gate_s_off);
    device const bfloat* gate_b = reinterpret_cast<device const bfloat*>(expert + p.gate_b_off);
    device const uint8_t* up_W = expert + p.up_W_off;
    device const bfloat* up_s = reinterpret_cast<device const bfloat*>(expert + p.up_s_off);
    device const bfloat* up_b = reinterpret_cast<device const bfloat*>(expert + p.up_b_off);

    const float gate = prefill_moe_affine_gemv_row_dev(gate_W, gate_s, gate_b, x, f, p.D);
    const float up = prefill_moe_affine_gemv_row_dev(up_W, up_s, up_b, x, f, p.D);
    const uint row_elements = p.pair_count * p.F;
    const uint index = pair_local * p.F + f;
    const float act_val = prefill_moe_activation(gate, up);
    gate_up_act_scratch[2u * row_elements + index] =
        half(clamp(act_val, -65504.0f, 65504.0f));
}

kernel void prefill_grouped_routed_moe_batched_down(
    device const PrefillTokenExpertPairMSL*              sorted_pairs         [[buffer(1)]],
    device half*                                         route_partials       [[buffer(5)]],
    device const half*                                   gate_up_act_scratch  [[buffer(7)]],
    device half*                                         down_scratch         [[buffer(8)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed               [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p                    [[buffer(10)]],
    uint2                                                gid                  [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint pair_local = gid.y;
    if (d >= p.D || pair_local >= p.pair_count) return;

    const PrefillTokenExpertPairMSL pair = sorted_pairs[p.pair_start + pair_local];
    uint local_slot = kPrefillMaxTileExperts;
    for (uint slot = 0; slot < p.live_expert_count; ++slot) {
        if (prefill_streamed_local_expert_id(p, slot) == pair.expert) {
            local_slot = slot;
            break;
        }
    }
    if (local_slot >= p.live_expert_count) return;

    device const uint8_t* expert = routed.blob[local_slot];
    device const uint8_t* down_W = expert + p.down_W_off;
    device const bfloat* down_s = reinterpret_cast<device const bfloat*>(expert + p.down_s_off);
    device const bfloat* down_b = reinterpret_cast<device const bfloat*>(expert + p.down_b_off);
    device const half* act = gate_up_act_scratch + 2u * p.pair_count * p.F + pair_local * p.F;
    const float val = prefill_moe_affine_gemv_row_dev(down_W, down_s, down_b, act, d, p.F);
    const half value = half(clamp(val, -65504.0f, 65504.0f));
    down_scratch[pair_local * p.D + d] = value;
    route_partials[(pair.token * p.top_k + pair.rank) * p.D + d] = value;
}

// Routed experts on simdgroup matrices. The batched kernels above give each
// thread one output and walk the whole weight row for it; these give each
// threadgroup up to 64 pairs of ONE expert by 32 output features, stage
// 64-wide K slices of the activations and the dequantized weights (half) in
// threadgroup memory, and multiply them as 8x8 matrices. The host splits a
// tile's expert-sorted pairs into entries of at most 64 same-expert rows: the
// weights are unpacked once an entry, so 64 rows cost half of what 32 did a
// row. A simdgroup owns eight rows and skips the products when the entry ends
// before them. Every row's own sums do not depend on either.
struct PrefillRoutedSgmmEntryMSL {
    uint pair_offset;  // relative to p.pair_start; also the act row
    uint rows;         // 1...64
    uint local_slot;   // index into routed.blob
    uint reserved;
};

constant constexpr uint kRoutedSgmmRows = 32;
constant constexpr uint kRoutedSgmmCols = 32;
constant constexpr uint kRoutedSgmmK = 64;
constant constexpr uint kRoutedSgmmThreads = 128;
constant constexpr uint kRoutedMoeRows = 64;
constant constexpr uint kRoutedMoeThreads = 256;

// 32 weight rows x one 64-wide group, dequantized to half. 128 threads, 16
// weights each.
static inline void prefill_routed_sgmm_load_weights(
    device const uint8_t* W,
    device const bfloat* S,
    device const bfloat* B,
    uint first_row,
    uint K,
    uint g,
    threadgroup half* dst,
    uint tid,
    uint bits = prefill_affine_bits()
) {
    const uint r = tid / 4u;
    const uint c0 = (tid % 4u) * 16u;
    const uint row = first_row + r;
    const uint groups = K / kPrefillGroupSize;
    const uint row_bytes = K * bits / 8u;
    const float scale = float(S[row * groups + g]);
    const float bias = float(B[row * groups + g]);
    device const uint8_t* w_row = W + row * row_bytes;
    threadgroup half* out = dst + r * kRoutedSgmmK + c0;
    if (bits == 4u) {
        device const uint8_t* src = w_row + (g * kRoutedSgmmK + c0) / 2u;
        for (uint i = 0u; i < 8u; ++i) {
            const uint8_t v = src[i];
            out[2u * i] = half(fma(float(uint(v & 0x0Fu)), scale, bias));
            out[2u * i + 1u] = half(fma(float(uint(v >> 4)), scale, bias));
        }
    } else if (bits == 8u) {
        device const uint8_t* src = w_row + g * kRoutedSgmmK + c0;
        for (uint i = 0u; i < 16u; ++i) {
            out[i] = half(fma(float(uint(src[i])), scale, bias));
        }
    } else {
        for (uint i = 0u; i < 16u; ++i) {
            const uint q = prefill_affine_value(w_row, g * kRoutedSgmmK + c0 + i, bits);
            out[i] = half(fma(float(q), scale, bias));
        }
    }
}

// 32 weight rows x one 64-wide group of an NVFP4 matrix, as half, without the
// matrix's fp32 scale (the caller applies it to the accumulated tile, which
// keeps small weights out of half's subnormal range). Each thread's 16
// weights are exactly one NVFP4 block: one E4M3 scale, eight code bytes.
static inline void prefill_routed_sgmm_load_weights_nvfp4(
    device const uint8_t* W,
    device const uint8_t* S,
    uint first_row,
    uint K,
    uint g,
    threadgroup half* dst,
    uint tid
) {
    const uint r = tid / 4u;
    const uint c0 = (tid % 4u) * 16u;
    const uint row = first_row + r;
    const uint col = g * kRoutedSgmmK + c0;
    const uint sc = S[row * (K / 16u) + col / 16u];
    // E4M3 bits in an fp16 give value * 2^-8; E2M1 bits give value * 2^-14,
    // four at a time (`nvfp4_e2m1x4`). The product is taken in float: 2^22
    // does not fit a half.
    const float scale = nvfp4_e4m3(sc) * kNVFP4Unscale;
    device const uint* src = reinterpret_cast<device const uint*>(W + row * (K / 2u) + col / 2u);
    threadgroup half4* out = reinterpret_cast<threadgroup half4*>(dst + r * kRoutedSgmmK + c0);
    for (uint i = 0u; i < 2u; ++i) {
        const half4 even = half4(nvfp4_e2m1x4(src[i]) * scale);
        const half4 odd = half4(nvfp4_e2m1x4(src[i] >> 4u) * scale);
        out[2u * i] = half4(even.x, odd.x, even.y, odd.y);
        out[2u * i + 1u] = half4(even.z, odd.z, even.w, odd.w);
    }
}

// 32 weight rows x one 64-wide group of a GGUF-block matrix, as half. Each
// thread's sixteen weights are one chunk with a single scale.
static inline void prefill_routed_sgmm_load_weights_gguf(
    uint format,
    device const uint8_t* W,
    uint first_row,
    uint K,
    uint g,
    threadgroup half* dst,
    uint tid
) {
    const uint r = tid / 4u;
    const uint col = g * kRoutedSgmmK + (tid % 4u) * 16u;
    float w[16];
    gguf_chunk16_any(format, W + (first_row + r) * gguf_row_bytes(format, K), col, w);
    threadgroup half* out = dst + r * kRoutedSgmmK + (tid % 4u) * 16u;
    for (uint i = 0u; i < 16u; ++i) out[i] = half(w[i]);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void prefill_routed_moe_sgmm_phase1(
    device const half*                                   hidden          [[buffer(0)]],
    device const PrefillTokenExpertPairMSL*              sorted_pairs    [[buffer(1)]],
    device const PrefillRoutedSgmmEntryMSL*              entries         [[buffer(2)]],
    device half*                                         act             [[buffer(7)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed          [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p               [[buffer(10)]],
    uint2                                                tg              [[threadgroup_position_in_grid]],
    uint                                                 tid             [[thread_index_in_threadgroup]],
    uint                                                 sg              [[simdgroup_index_in_threadgroup]]
) {
    // The outputs reuse the staging memory once the sums are in registers:
    // apart, 64 rows would not fit in 32 KB.
    threadgroup float mem[2u * kRoutedMoeRows * kRoutedSgmmCols];
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(mem);
    threadgroup half* gw = xs + kRoutedMoeRows * kRoutedSgmmK;
    threadgroup half* uw = gw + kRoutedSgmmCols * kRoutedSgmmK;
    threadgroup float* out_g = mem;
    threadgroup float* out_u = mem + kRoutedMoeRows * kRoutedSgmmCols;
    threadgroup uint tokens[kRoutedMoeRows];

    const PrefillRoutedSgmmEntryMSL e = entries[tg.y];
    const uint f0 = tg.x * kRoutedSgmmCols;
    if (f0 >= p.F) return;
    if (tid < kRoutedMoeRows) {
        tokens[tid] = tid < e.rows
            ? sorted_pairs[p.pair_start + e.pair_offset + tid].token : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint8_t* expert = routed.blob[e.local_slot];
    device const uint8_t* gate_W = expert + p.gate_W_off;
    device const bfloat* gate_s = reinterpret_cast<device const bfloat*>(expert + p.gate_s_off);
    device const bfloat* gate_b = reinterpret_cast<device const bfloat*>(expert + p.gate_b_off);
    device const uint8_t* up_W = expert + p.up_W_off;
    device const bfloat* up_s = reinterpret_cast<device const bfloat*>(expert + p.up_s_off);
    device const bfloat* up_b = reinterpret_cast<device const bfloat*>(expert + p.up_b_off);

    simdgroup_float8x8 ag[4];
    simdgroup_float8x8 au[4];
    for (uint i = 0u; i < 4u; ++i) {
        ag[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        au[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const bool live = sg * 8u < e.rows;
    const bool loader = tid < kRoutedSgmmCols * 4u;  // four threads a weight row
    const uint xr = tid / 4u;
    const uint xc = (tid % 4u) * 16u;
    const uint token = tokens[xr];
    const uint groups = p.D / kRoutedSgmmK;
    for (uint g = 0u; g < groups; ++g) {
        threadgroup half* xdst = xs + xr * kRoutedSgmmK + xc;
        if (token != 0xFFFFFFFFu) {
            device const half* src = hidden + token * p.hidden_stride_elements + g * kRoutedSgmmK + xc;
            for (uint i = 0u; i < 16u; ++i) xdst[i] = src[i];
        } else {
            for (uint i = 0u; i < 16u; ++i) xdst[i] = 0.0h;
        }
        if (!loader) {
            // Only the first 128 threads unpack weights.
        } else if (prefill_expert_gguf() != 0u) {
            prefill_routed_sgmm_load_weights_gguf(prefill_expert_gguf(), gate_W, f0, p.D, g, gw, tid);
            prefill_routed_sgmm_load_weights_gguf(prefill_expert_gguf(), up_W, f0, p.D, g, uw, tid);
        } else if (prefill_expert_nvfp4()) {
            prefill_routed_sgmm_load_weights_nvfp4(gate_W, expert + p.gate_s_off, f0, p.D, g, gw, tid);
            prefill_routed_sgmm_load_weights_nvfp4(up_W, expert + p.up_s_off, f0, p.D, g, uw, tid);
        } else {
            prefill_routed_sgmm_load_weights(gate_W, gate_s, gate_b, f0, p.D, g, gw, tid);
            prefill_routed_sgmm_load_weights(up_W, up_s, up_b, f0, p.D, g, uw, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; live && kk < kRoutedSgmmK / 8u; ++kk) {
            simdgroup_half8x8 a;
            simdgroup_load(a, xs + (sg * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK);
            for (uint fb = 0u; fb < 4u; ++fb) {
                simdgroup_half8x8 bg;
                simdgroup_half8x8 bu;
                simdgroup_load(bg, gw + (fb * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK,
                               ulong2(0, 0), true);
                simdgroup_load(bu, uw + (fb * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK,
                               ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ag[fb], a, bg, ag[fb]);
                simdgroup_multiply_accumulate(au[fb], a, bu, au[fb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint fb = 0u; fb < 4u; ++fb) {
        simdgroup_store(ag[fb], out_g + (sg * 8u) * kRoutedSgmmCols + fb * 8u, kRoutedSgmmCols);
        simdgroup_store(au[fb], out_u + (sg * 8u) * kRoutedSgmmCols + fb * 8u, kRoutedSgmmCols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The matrix's fp32 scale: NVFP4 keeps it at `*_b_off`, GGUF's NVFP4 at
    // `*_s_off`; both decode their blocks without it.
    // A GGUF matrix may carry one at `*_s_off` (zero: none), whatever its
    // block format (GGUF NVFP4, and matrices requantized from NVFP4).
    const bool gguf = prefill_expert_gguf() != 0u;
    const float g_mat = gguf ? (p.gate_s_off != 0u ? *(device const float*)(expert + p.gate_s_off) : 1.0f)
        : prefill_expert_nvfp4() ? *(device const float*)(expert + p.gate_b_off) : 1.0f;
    const float u_mat = gguf ? (p.up_s_off != 0u ? *(device const float*)(expert + p.up_s_off) : 1.0f)
        : prefill_expert_nvfp4() ? *(device const float*)(expert + p.up_b_off) : 1.0f;
    for (uint i = 0u; i < (kRoutedMoeRows * kRoutedSgmmCols) / kRoutedMoeThreads; ++i) {
        const uint idx = tid + i * kRoutedMoeThreads;
        const uint r = idx / kRoutedSgmmCols;
        const uint c = idx % kRoutedSgmmCols;
        if (r < e.rows) {
            const float act_val = prefill_moe_activation(out_g[idx] * g_mat, out_u[idx] * u_mat);
            act[(e.pair_offset + r) * p.F + f0 + c] =
                half(clamp(act_val, -65504.0f, 65504.0f));
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void prefill_routed_moe_sgmm_down(
    device const PrefillTokenExpertPairMSL*              sorted_pairs    [[buffer(1)]],
    device const PrefillRoutedSgmmEntryMSL*              entries         [[buffer(2)]],
    device half*                                         route_partials  [[buffer(5)]],
    device const half*                                   act             [[buffer(7)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed          [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p               [[buffer(10)]],
    uint2                                                tg              [[threadgroup_position_in_grid]],
    uint                                                 tid             [[thread_index_in_threadgroup]],
    uint                                                 sg              [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half xs[kRoutedMoeRows * kRoutedSgmmK];
    threadgroup half dw[kRoutedSgmmCols * kRoutedSgmmK];
    threadgroup float out_d[kRoutedMoeRows * kRoutedSgmmCols];
    threadgroup uint dst_rows[kRoutedMoeRows];

    const PrefillRoutedSgmmEntryMSL e = entries[tg.y];
    const uint d0 = tg.x * kRoutedSgmmCols;
    if (d0 >= p.D) return;
    if (tid < kRoutedMoeRows) {
        uint dst = 0xFFFFFFFFu;
        if (tid < e.rows) {
            const PrefillTokenExpertPairMSL pair = sorted_pairs[p.pair_start + e.pair_offset + tid];
            dst = pair.token * p.top_k + pair.rank;
        }
        dst_rows[tid] = dst;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint8_t* expert = routed.blob[e.local_slot];
    device const uint8_t* down_W = expert + p.down_W_off;
    device const bfloat* down_s = reinterpret_cast<device const bfloat*>(expert + p.down_s_off);
    device const bfloat* down_b = reinterpret_cast<device const bfloat*>(expert + p.down_b_off);

    simdgroup_float8x8 ad[4];
    for (uint i = 0u; i < 4u; ++i) {
        ad[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const bool live = sg * 8u < e.rows;
    const bool loader = tid < kRoutedSgmmCols * 4u;  // four threads a weight row
    const uint xr = tid / 4u;
    const uint xc = (tid % 4u) * 16u;
    const bool row_live = xr < e.rows;
    const uint groups = p.F / kRoutedSgmmK;
    for (uint g = 0u; g < groups; ++g) {
        threadgroup half* xdst = xs + xr * kRoutedSgmmK + xc;
        if (row_live) {
            device const half* src = act + (e.pair_offset + xr) * p.F + g * kRoutedSgmmK + xc;
            for (uint i = 0u; i < 16u; ++i) xdst[i] = src[i];
        } else {
            for (uint i = 0u; i < 16u; ++i) xdst[i] = 0.0h;
        }
        if (!loader) {
            // Only the first 128 threads unpack weights.
        } else if (prefill_expert_gguf() != 0u) {
            prefill_routed_sgmm_load_weights_gguf(prefill_expert_gguf(), down_W, d0, p.F, g, dw, tid);
        } else if (prefill_expert_nvfp4()) {
            prefill_routed_sgmm_load_weights_nvfp4(down_W, expert + p.down_s_off, d0, p.F, g, dw, tid);
        } else {
            prefill_routed_sgmm_load_weights(down_W, down_s, down_b, d0, p.F, g, dw, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; live && kk < kRoutedSgmmK / 8u; ++kk) {
            simdgroup_half8x8 a;
            simdgroup_load(a, xs + (sg * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK);
            for (uint fb = 0u; fb < 4u; ++fb) {
                simdgroup_half8x8 b;
                simdgroup_load(b, dw + (fb * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK,
                               ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ad[fb], a, b, ad[fb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint fb = 0u; fb < 4u; ++fb) {
        simdgroup_store(ad[fb], out_d + (sg * 8u) * kRoutedSgmmCols + fb * 8u, kRoutedSgmmCols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float d_mat = prefill_expert_gguf() != 0u
        ? (p.down_s_off != 0u ? *(device const float*)(expert + p.down_s_off) : 1.0f)
        : prefill_expert_nvfp4() ? *(device const float*)(expert + p.down_b_off) : 1.0f;
    for (uint i = 0u; i < (kRoutedMoeRows * kRoutedSgmmCols) / kRoutedMoeThreads; ++i) {
        const uint idx = tid + i * kRoutedMoeThreads;
        const uint r = idx / kRoutedSgmmCols;
        const uint c = idx % kRoutedSgmmCols;
        if (dst_rows[r] != 0xFFFFFFFFu) {
            route_partials[dst_rows[r] * p.D + d0 + c] = half(clamp(out_d[idx] * d_mat, -65504.0f, 65504.0f));
        }
    }
}

// Phase 3.2 (STOWAWAY_PREFILL_SMALL_ROW_MOE=1): bit-identical SGMM variants:
// 1) Dual-half phase-1 loader (`tid 0..127` gate, `128..255` up concurrently).
// 2) `out_d` threadgroup-memory union in down (20 KB -> 12 KB for 2x occupancy).
// 3) Dedicated 1..8-row small-row phase-1 (256 threads = 8 active SGs: 4 gate +
//    4 up, 9 KB TG mem) and small-row down (128 threads = 4 active SGs, 5 KB
//    TG mem). Every `simdgroup_multiply_accumulate` tile is identical to the
//    64-row SGMM kernels.
constant constexpr uint kRoutedSmallRows = 8;
constant constexpr uint kRoutedSmallDownThreads = 128;

[[max_total_threads_per_threadgroup(256)]]
kernel void prefill_routed_moe_sgmm_phase1_dual(
    device const half*                                   hidden          [[buffer(0)]],
    device const PrefillTokenExpertPairMSL*              sorted_pairs    [[buffer(1)]],
    device const PrefillRoutedSgmmEntryMSL*              entries         [[buffer(2)]],
    device half*                                         act             [[buffer(7)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed          [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p               [[buffer(10)]],
    uint2                                                tg              [[threadgroup_position_in_grid]],
    uint                                                 tid             [[thread_index_in_threadgroup]],
    uint                                                 sg              [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float mem[2u * kRoutedMoeRows * kRoutedSgmmCols];
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(mem);
    threadgroup half* gw = xs + kRoutedMoeRows * kRoutedSgmmK;
    threadgroup half* uw = gw + kRoutedSgmmCols * kRoutedSgmmK;
    threadgroup float* out_g = mem;
    threadgroup float* out_u = mem + kRoutedMoeRows * kRoutedSgmmCols;
    threadgroup uint tokens[kRoutedMoeRows];

    const PrefillRoutedSgmmEntryMSL e = entries[tg.y];
    const uint f0 = tg.x * kRoutedSgmmCols;
    if (f0 >= p.F) return;
    if (tid < kRoutedMoeRows) {
        tokens[tid] = tid < e.rows
            ? sorted_pairs[p.pair_start + e.pair_offset + tid].token : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint8_t* expert = routed.blob[e.local_slot];
    device const uint8_t* gate_W = expert + p.gate_W_off;
    device const bfloat* gate_s = reinterpret_cast<device const bfloat*>(expert + p.gate_s_off);
    device const bfloat* gate_b = reinterpret_cast<device const bfloat*>(expert + p.gate_b_off);
    device const uint8_t* up_W = expert + p.up_W_off;
    device const bfloat* up_s = reinterpret_cast<device const bfloat*>(expert + p.up_s_off);
    device const bfloat* up_b = reinterpret_cast<device const bfloat*>(expert + p.up_b_off);

    simdgroup_float8x8 ag[4];
    simdgroup_float8x8 au[4];
    for (uint i = 0u; i < 4u; ++i) {
        ag[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        au[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const bool live = sg * 8u < e.rows;
    const bool load_gate = tid < 128u;
    const uint ltid = tid & 127u;
    const uint xr = tid / 4u;
    const uint xc = (tid % 4u) * 16u;
    const uint token = tokens[xr];
    const uint groups = p.D / kRoutedSgmmK;
    for (uint g = 0u; g < groups; ++g) {
        threadgroup half* xdst = xs + xr * kRoutedSgmmK + xc;
        if (token != 0xFFFFFFFFu) {
            device const half* src = hidden + token * p.hidden_stride_elements + g * kRoutedSgmmK + xc;
            for (uint i = 0u; i < 16u; ++i) xdst[i] = src[i];
        } else {
            for (uint i = 0u; i < 16u; ++i) xdst[i] = 0.0h;
        }
        // Dual-half cooperative weight load: tid 0..127 -> gate, 128..255 -> up.
        if (prefill_expert_gguf() != 0u) {
            prefill_routed_sgmm_load_weights_gguf(
                prefill_expert_gguf(), load_gate ? gate_W : up_W,
                f0, p.D, g, load_gate ? gw : uw, ltid);
        } else if (prefill_expert_nvfp4()) {
            prefill_routed_sgmm_load_weights_nvfp4(
                load_gate ? gate_W : up_W,
                expert + (load_gate ? p.gate_s_off : p.up_s_off),
                f0, p.D, g, load_gate ? gw : uw, ltid);
        } else {
            prefill_routed_sgmm_load_weights(
                load_gate ? gate_W : up_W,
                load_gate ? gate_s : up_s,
                load_gate ? gate_b : up_b,
                f0, p.D, g, load_gate ? gw : uw, ltid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; live && kk < kRoutedSgmmK / 8u; ++kk) {
            simdgroup_half8x8 a;
            simdgroup_load(a, xs + (sg * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK);
            for (uint fb = 0u; fb < 4u; ++fb) {
                simdgroup_half8x8 bg;
                simdgroup_half8x8 bu;
                simdgroup_load(bg, gw + (fb * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK,
                               ulong2(0, 0), true);
                simdgroup_load(bu, uw + (fb * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK,
                               ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ag[fb], a, bg, ag[fb]);
                simdgroup_multiply_accumulate(au[fb], a, bu, au[fb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint fb = 0u; fb < 4u; ++fb) {
        simdgroup_store(ag[fb], out_g + (sg * 8u) * kRoutedSgmmCols + fb * 8u, kRoutedSgmmCols);
        simdgroup_store(au[fb], out_u + (sg * 8u) * kRoutedSgmmCols + fb * 8u, kRoutedSgmmCols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool gguf = prefill_expert_gguf() != 0u;
    const float g_mat = gguf ? (p.gate_s_off != 0u ? *(device const float*)(expert + p.gate_s_off) : 1.0f)
        : prefill_expert_nvfp4() ? *(device const float*)(expert + p.gate_b_off) : 1.0f;
    const float u_mat = gguf ? (p.up_s_off != 0u ? *(device const float*)(expert + p.up_s_off) : 1.0f)
        : prefill_expert_nvfp4() ? *(device const float*)(expert + p.up_b_off) : 1.0f;
    for (uint i = 0u; i < (kRoutedMoeRows * kRoutedSgmmCols) / kRoutedMoeThreads; ++i) {
        const uint idx = tid + i * kRoutedMoeThreads;
        const uint r = idx / kRoutedSgmmCols;
        const uint c = idx % kRoutedSgmmCols;
        if (r < e.rows) {
            const float act_val = prefill_moe_activation(out_g[idx] * g_mat, out_u[idx] * u_mat);
            act[(e.pair_offset + r) * p.F + f0 + c] =
                half(clamp(act_val, -65504.0f, 65504.0f));
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void prefill_routed_moe_sgmm_down_union(
    device const PrefillTokenExpertPairMSL*              sorted_pairs    [[buffer(1)]],
    device const PrefillRoutedSgmmEntryMSL*              entries         [[buffer(2)]],
    device half*                                         route_partials  [[buffer(5)]],
    device const half*                                   act             [[buffer(7)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed          [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p               [[buffer(10)]],
    uint2                                                tg              [[threadgroup_position_in_grid]],
    uint                                                 tid             [[thread_index_in_threadgroup]],
    uint                                                 sg              [[simdgroup_index_in_threadgroup]]
) {
    // Union `out_d` (8 KB) over `xs` (8 KB) + `dw` (4 KB) = 12 KB total instead
    // of 20 KB so 2 threadgroups fit simultaneously per Apple Silicon core.
    threadgroup float mem[((kRoutedMoeRows + kRoutedSgmmCols) * kRoutedSgmmK) / 2u];
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(mem);
    threadgroup half* dw = xs + kRoutedMoeRows * kRoutedSgmmK;
    threadgroup float* out_d = mem;
    threadgroup uint dst_rows[kRoutedMoeRows];

    const PrefillRoutedSgmmEntryMSL e = entries[tg.y];
    const uint d0 = tg.x * kRoutedSgmmCols;
    if (d0 >= p.D) return;
    if (tid < kRoutedMoeRows) {
        uint dst = 0xFFFFFFFFu;
        if (tid < e.rows) {
            const PrefillTokenExpertPairMSL pair = sorted_pairs[p.pair_start + e.pair_offset + tid];
            dst = pair.token * p.top_k + pair.rank;
        }
        dst_rows[tid] = dst;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint8_t* expert = routed.blob[e.local_slot];
    device const uint8_t* down_W = expert + p.down_W_off;
    device const bfloat* down_s = reinterpret_cast<device const bfloat*>(expert + p.down_s_off);
    device const bfloat* down_b = reinterpret_cast<device const bfloat*>(expert + p.down_b_off);

    simdgroup_float8x8 ad[4];
    for (uint i = 0u; i < 4u; ++i) {
        ad[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const bool live = sg * 8u < e.rows;
    const bool loader = tid < kRoutedSgmmCols * 4u;
    const uint xr = tid / 4u;
    const uint xc = (tid % 4u) * 16u;
    const bool row_live = xr < e.rows;
    const uint groups = p.F / kRoutedSgmmK;
    for (uint g = 0u; g < groups; ++g) {
        threadgroup half* xdst = xs + xr * kRoutedSgmmK + xc;
        if (row_live) {
            device const half* src = act + (e.pair_offset + xr) * p.F + g * kRoutedSgmmK + xc;
            for (uint i = 0u; i < 16u; ++i) xdst[i] = src[i];
        } else {
            for (uint i = 0u; i < 16u; ++i) xdst[i] = 0.0h;
        }
        if (!loader) {
            // Only the first 128 threads unpack weights.
        } else if (prefill_expert_gguf() != 0u) {
            prefill_routed_sgmm_load_weights_gguf(prefill_expert_gguf(), down_W, d0, p.F, g, dw, tid);
        } else if (prefill_expert_nvfp4()) {
            prefill_routed_sgmm_load_weights_nvfp4(down_W, expert + p.down_s_off, d0, p.F, g, dw, tid);
        } else {
            prefill_routed_sgmm_load_weights(down_W, down_s, down_b, d0, p.F, g, dw, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; live && kk < kRoutedSgmmK / 8u; ++kk) {
            simdgroup_half8x8 a;
            simdgroup_load(a, xs + (sg * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK);
            for (uint fb = 0u; fb < 4u; ++fb) {
                simdgroup_half8x8 b;
                simdgroup_load(b, dw + (fb * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK,
                               ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ad[fb], a, b, ad[fb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint fb = 0u; fb < 4u; ++fb) {
        simdgroup_store(ad[fb], out_d + (sg * 8u) * kRoutedSgmmCols + fb * 8u, kRoutedSgmmCols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float d_mat = prefill_expert_gguf() != 0u
        ? (p.down_s_off != 0u ? *(device const float*)(expert + p.down_s_off) : 1.0f)
        : prefill_expert_nvfp4() ? *(device const float*)(expert + p.down_b_off) : 1.0f;
    for (uint i = 0u; i < (kRoutedMoeRows * kRoutedSgmmCols) / kRoutedMoeThreads; ++i) {
        const uint idx = tid + i * kRoutedMoeThreads;
        const uint r = idx / kRoutedSgmmCols;
        const uint c = idx % kRoutedSgmmCols;
        if (dst_rows[r] != 0xFFFFFFFFu) {
            route_partials[dst_rows[r] * p.D + d0 + c] = half(clamp(out_d[idx] * d_mat, -65504.0f, 65504.0f));
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void prefill_routed_moe_small_phase1(
    device const half*                                   hidden          [[buffer(0)]],
    device const PrefillTokenExpertPairMSL*              sorted_pairs    [[buffer(1)]],
    device const PrefillRoutedSgmmEntryMSL*              entries         [[buffer(2)]],
    device half*                                         act             [[buffer(7)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed          [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p               [[buffer(10)]],
    uint2                                                tg              [[threadgroup_position_in_grid]],
    uint                                                 tid             [[thread_index_in_threadgroup]],
    uint                                                 sg              [[simdgroup_index_in_threadgroup]]
) {
    // 1..8 rows x 32 cols: xs (1 KB) + gw (4 KB) + uw (4 KB) = 9 KB total,
    // unioned with out_g (1 KB) + out_u (1 KB). All 8 simdgroups stay active
    // (sg 0..3 -> gate cols 0..31, sg 4..7 -> up cols 0..31), 1 acc per SG.
    threadgroup float mem[(kRoutedSmallRows * kRoutedSgmmK + 2u * kRoutedSgmmCols * kRoutedSgmmK) / 2u];
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(mem);
    threadgroup half* gw = xs + kRoutedSmallRows * kRoutedSgmmK;
    threadgroup half* uw = gw + kRoutedSgmmCols * kRoutedSgmmK;
    threadgroup float* out_g = mem;
    threadgroup float* out_u = mem + kRoutedSmallRows * kRoutedSgmmCols;
    threadgroup uint tokens[kRoutedSmallRows];

    const PrefillRoutedSgmmEntryMSL e = entries[tg.y];
    const uint f0 = tg.x * kRoutedSgmmCols;
    if (f0 >= p.F) return;
    if (tid < kRoutedSmallRows) {
        tokens[tid] = tid < e.rows
            ? sorted_pairs[p.pair_start + e.pair_offset + tid].token : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint8_t* expert = routed.blob[e.local_slot];
    device const uint8_t* gate_W = expert + p.gate_W_off;
    device const bfloat* gate_s = reinterpret_cast<device const bfloat*>(expert + p.gate_s_off);
    device const bfloat* gate_b = reinterpret_cast<device const bfloat*>(expert + p.gate_b_off);
    device const uint8_t* up_W = expert + p.up_W_off;
    device const bfloat* up_s = reinterpret_cast<device const bfloat*>(expert + p.up_s_off);
    device const bfloat* up_b = reinterpret_cast<device const bfloat*>(expert + p.up_b_off);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const bool load_gate = tid < 128u;
    const uint ltid = tid & 127u;
    const bool is_up = sg >= 4u;
    const uint fb = sg & 3u;
    threadgroup const half* w_slice = (is_up ? uw : gw) + (fb * 8u) * kRoutedSgmmK;
    const uint groups = p.D / kRoutedSgmmK;
    for (uint g = 0u; g < groups; ++g) {
        if (tid < kRoutedSmallRows * 4u) {
            const uint xr = tid / 4u;
            const uint xc = (tid % 4u) * 16u;
            const uint token = tokens[xr];
            threadgroup half* xdst = xs + xr * kRoutedSgmmK + xc;
            if (token != 0xFFFFFFFFu) {
                device const half* src = hidden + token * p.hidden_stride_elements + g * kRoutedSgmmK + xc;
                for (uint i = 0u; i < 16u; ++i) xdst[i] = src[i];
            } else {
                for (uint i = 0u; i < 16u; ++i) xdst[i] = 0.0h;
            }
        }
        if (prefill_expert_gguf() != 0u) {
            prefill_routed_sgmm_load_weights_gguf(
                prefill_expert_gguf(), load_gate ? gate_W : up_W,
                f0, p.D, g, load_gate ? gw : uw, ltid);
        } else if (prefill_expert_nvfp4()) {
            prefill_routed_sgmm_load_weights_nvfp4(
                load_gate ? gate_W : up_W,
                expert + (load_gate ? p.gate_s_off : p.up_s_off),
                f0, p.D, g, load_gate ? gw : uw, ltid);
        } else {
            prefill_routed_sgmm_load_weights(
                load_gate ? gate_W : up_W,
                load_gate ? gate_s : up_s,
                load_gate ? gate_b : up_b,
                f0, p.D, g, load_gate ? gw : uw, ltid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < kRoutedSgmmK / 8u; ++kk) {
            simdgroup_half8x8 a;
            simdgroup_half8x8 b;
            simdgroup_load(a, xs + kk * 8u, kRoutedSgmmK);
            simdgroup_load(b, w_slice + kk * 8u, kRoutedSgmmK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, (is_up ? out_u : out_g) + fb * 8u, kRoutedSgmmCols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool gguf = prefill_expert_gguf() != 0u;
    const float g_mat = gguf ? (p.gate_s_off != 0u ? *(device const float*)(expert + p.gate_s_off) : 1.0f)
        : prefill_expert_nvfp4() ? *(device const float*)(expert + p.gate_b_off) : 1.0f;
    const float u_mat = gguf ? (p.up_s_off != 0u ? *(device const float*)(expert + p.up_s_off) : 1.0f)
        : prefill_expert_nvfp4() ? *(device const float*)(expert + p.up_b_off) : 1.0f;
    const uint r = tid / kRoutedSgmmCols;
    const uint c = tid % kRoutedSgmmCols;
    if (r < e.rows) {
        const float act_val = prefill_moe_activation(out_g[tid] * g_mat, out_u[tid] * u_mat);
        act[(e.pair_offset + r) * p.F + f0 + c] =
            half(clamp(act_val, -65504.0f, 65504.0f));
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void prefill_routed_moe_small_down(
    device const PrefillTokenExpertPairMSL*              sorted_pairs    [[buffer(1)]],
    device const PrefillRoutedSgmmEntryMSL*              entries         [[buffer(2)]],
    device half*                                         route_partials  [[buffer(5)]],
    device const half*                                   act             [[buffer(7)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed          [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p               [[buffer(10)]],
    uint2                                                tg              [[threadgroup_position_in_grid]],
    uint                                                 tid             [[thread_index_in_threadgroup]],
    uint                                                 sg              [[simdgroup_index_in_threadgroup]]
) {
    // 1..8 rows x 32 cols: xs (1 KB) + dw (4 KB) = 5 KB total, unioned with
    // out_d (1 KB). All 4 simdgroups stay active (1 acc per SG).
    threadgroup float mem[((kRoutedSmallRows + kRoutedSgmmCols) * kRoutedSgmmK) / 2u];
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(mem);
    threadgroup half* dw = xs + kRoutedSmallRows * kRoutedSgmmK;
    threadgroup float* out_d = mem;
    threadgroup uint dst_rows[kRoutedSmallRows];

    const PrefillRoutedSgmmEntryMSL e = entries[tg.y];
    const uint d0 = tg.x * kRoutedSgmmCols;
    if (d0 >= p.D) return;
    if (tid < kRoutedSmallRows) {
        uint dst = 0xFFFFFFFFu;
        if (tid < e.rows) {
            const PrefillTokenExpertPairMSL pair = sorted_pairs[p.pair_start + e.pair_offset + tid];
            dst = pair.token * p.top_k + pair.rank;
        }
        dst_rows[tid] = dst;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint8_t* expert = routed.blob[e.local_slot];
    device const uint8_t* down_W = expert + p.down_W_off;
    device const bfloat* down_s = reinterpret_cast<device const bfloat*>(expert + p.down_s_off);
    device const bfloat* down_b = reinterpret_cast<device const bfloat*>(expert + p.down_b_off);

    simdgroup_float8x8 ad = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup const half* w_slice = dw + (sg * 8u) * kRoutedSgmmK;
    const uint groups = p.F / kRoutedSgmmK;
    for (uint g = 0u; g < groups; ++g) {
        if (tid < kRoutedSmallRows * 4u) {
            const uint xr = tid / 4u;
            const uint xc = (tid % 4u) * 16u;
            threadgroup half* xdst = xs + xr * kRoutedSgmmK + xc;
            if (xr < e.rows) {
                device const half* src = act + (e.pair_offset + xr) * p.F + g * kRoutedSgmmK + xc;
                for (uint i = 0u; i < 16u; ++i) xdst[i] = src[i];
            } else {
                for (uint i = 0u; i < 16u; ++i) xdst[i] = 0.0h;
            }
        }
        if (prefill_expert_gguf() != 0u) {
            prefill_routed_sgmm_load_weights_gguf(prefill_expert_gguf(), down_W, d0, p.F, g, dw, tid);
        } else if (prefill_expert_nvfp4()) {
            prefill_routed_sgmm_load_weights_nvfp4(down_W, expert + p.down_s_off, d0, p.F, g, dw, tid);
        } else {
            prefill_routed_sgmm_load_weights(down_W, down_s, down_b, d0, p.F, g, dw, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < kRoutedSgmmK / 8u; ++kk) {
            simdgroup_half8x8 a;
            simdgroup_half8x8 b;
            simdgroup_load(a, xs + kk * 8u, kRoutedSgmmK);
            simdgroup_load(b, w_slice + kk * 8u, kRoutedSgmmK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ad, a, b, ad);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(ad, out_d + sg * 8u, kRoutedSgmmCols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float d_mat = prefill_expert_gguf() != 0u
        ? (p.down_s_off != 0u ? *(device const float*)(expert + p.down_s_off) : 1.0f)
        : prefill_expert_nvfp4() ? *(device const float*)(expert + p.down_b_off) : 1.0f;
    for (uint i = 0u; i < (kRoutedSmallRows * kRoutedSgmmCols) / kRoutedSmallDownThreads; ++i) {
        const uint idx = tid + i * kRoutedSmallDownThreads;
        const uint r = idx / kRoutedSgmmCols;
        const uint c = idx % kRoutedSgmmCols;
        if (dst_rows[r] != 0xFFFFFFFFu) {
            route_partials[dst_rows[r] * p.D + d0 + c] =
                half(clamp(out_d[idx] * d_mat, -65504.0f, 65504.0f));
        }
    }
}

// Router logits for a block of rows on simdgroup matrices:
//   scores[t, e] = sum_k W[e, k] * (hidden[t, k] * effective_scale[k])
// 32 rows x 32 experts per threadgroup; the weights are dequantized to half
// and the scaled activations rounded to half, accumulation is float.
// prefill_router_block (use_scores = 1) then selects top-k unchanged.
[[max_total_threads_per_threadgroup(128)]]
kernel void prefill_router_scores_sgmm(
    device const uint8_t* W                [[buffer(0)]],
    device const bfloat*  scales           [[buffer(1)]],
    device const bfloat*  biases           [[buffer(2)]],
    device const half*    hidden           [[buffer(3)]],
    device const bfloat*  effective_scale  [[buffer(4)]],
    constant uint&        T                [[buffer(8)]],
    constant uint&        num_experts      [[buffer(9)]],
    constant uint&        D                [[buffer(10)]],
    constant uint&        hidden_stride    [[buffer(12)]],
    device float*         scores_out       [[buffer(13)]],
    uint2                 tg               [[threadgroup_position_in_grid]],
    uint                  tid              [[thread_index_in_threadgroup]],
    uint                  sg               [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half xs[kRoutedSgmmRows * kRoutedSgmmK];
    threadgroup half ws[kRoutedSgmmCols * kRoutedSgmmK];
    threadgroup float out_s[kRoutedSgmmRows * kRoutedSgmmCols];
    const uint e0 = tg.x * kRoutedSgmmCols;
    const uint t0 = tg.y * kRoutedSgmmRows;
    if (e0 >= num_experts || t0 >= T) return;
    const uint bits = is_function_constant_defined(FC_PREFILL_ROUTER_BITS)
        ? FC_PREFILL_ROUTER_BITS : 8u;

    simdgroup_float8x8 acc[4];
    for (uint i = 0u; i < 4u; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const uint xr = tid / 4u;
    const uint xc = (tid % 4u) * 16u;
    const bool row_live = t0 + xr < T;
    device const half* x_row = hidden + (t0 + xr) * hidden_stride;
    const uint groups = D / kRoutedSgmmK;
    for (uint g = 0u; g < groups; ++g) {
        threadgroup half* xdst = xs + xr * kRoutedSgmmK + xc;
        const uint k0 = g * kRoutedSgmmK + xc;
        for (uint i = 0u; i < 16u; ++i) {
            xdst[i] = row_live
                ? half(float(x_row[k0 + i]) * float(effective_scale[k0 + i])) : 0.0h;
        }
        prefill_routed_sgmm_load_weights(W, scales, biases, e0, D, g, ws, tid, bits);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < kRoutedSgmmK / 8u; ++kk) {
            simdgroup_half8x8 a;
            simdgroup_load(a, xs + (sg * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK);
            for (uint fb = 0u; fb < 4u; ++fb) {
                simdgroup_half8x8 b;
                simdgroup_load(b, ws + (fb * 8u) * kRoutedSgmmK + kk * 8u, kRoutedSgmmK,
                               ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[fb], a, b, acc[fb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint fb = 0u; fb < 4u; ++fb) {
        simdgroup_store(acc[fb], out_s + (sg * 8u) * kRoutedSgmmCols + fb * 8u, kRoutedSgmmCols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < (kRoutedSgmmRows * kRoutedSgmmCols) / kRoutedSgmmThreads; ++i) {
        const uint idx = tid + i * kRoutedSgmmThreads;
        const uint r = idx / kRoutedSgmmCols;
        const uint c = idx % kRoutedSgmmCols;
        if (t0 + r < T) {
            scores_out[(t0 + r) * num_experts + e0 + c] = out_s[idx];
        }
    }
}

kernel void prefill_dequant_affine_qmm_f16_block(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    X      [[buffer(3)]],
    device half*          Y      [[buffer(4)]],
    constant uint&        T      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    constant uint&        K      [[buffer(7)]],
    uint2                 tid    [[thread_position_in_threadgroup]],
    uint2                 tgid   [[threadgroup_position_in_grid]]
) {
    const uint n = tgid.x * 8u + tid.x;
    const uint t = tgid.y * 8u + tid.y;
    if (t >= T || n >= N) return;

    const uint groups = K / kPrefillGroupSize;
    const uint bits = prefill_affine_bits();
    const uint row_bytes = K * bits / 8u;
    device const uint8_t* w_row = W + n * row_bytes;
    device const bfloat* s_row = scales + n * groups;
    device const bfloat* b_row = biases + n * groups;
    device const half* x_row = X + t * K;

    float acc = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const float scale = float(s_row[g]);
        const float bias = float(b_row[g]);
        const uint group_base = g * kPrefillGroupSize;
        for (uint kk = 0; kk < kPrefillGroupSize; ++kk) {
            const uint k = group_base + kk;
            const uint q = prefill_affine_value(w_row, k, bits);
            const float w = fma(float(q), scale, bias);
            acc = fma(w, float(x_row[k]), acc);
        }
    }
    Y[t * N + n] = half(acc);
}

// `prefill_dequant_affine_qmm_f16_block`, tiled. Each output keeps the naive
// kernel's exact arithmetic -- one fp32 accumulator, k ascending, the weight
// dequantized by the same fma -- so the result is bit-identical; what changes
// is the memory traffic. A threadgroup owns 32 tokens x 32 rows and stages one
// 64-wide group of both operands in threadgroup memory, so each weight is
// dequantized once per tile instead of once per token and each activation is
// read once per tile instead of once per row. Every thread computes 2 x 2
// outputs. The naive kernel read everything from device memory per output:
// Qwen4's hyper-connection gates (8-bit, 256 x 8192 over 1,833 tokens) ran at
// about 0.1 TFLOPS.
constant constexpr uint kQMMTile = 32;
constant constexpr uint kQMMWPad = kPrefillGroupSize + 1;   // floats: breaks bank aliasing
constant constexpr uint kQMMXPad = kPrefillGroupSize + 2;   // halves

kernel void prefill_dequant_affine_qmm_f16_tiled(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    X      [[buffer(3)]],
    device half*          Y      [[buffer(4)]],
    constant uint&        T      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    constant uint&        K      [[buffer(7)]],
    uint2                 tid    [[thread_position_in_threadgroup]],
    uint2                 tgid   [[threadgroup_position_in_grid]],
    uint                  lid    [[thread_index_in_threadgroup]]
) {
    threadgroup float ws[kQMMTile * kQMMWPad];
    threadgroup half  xs[kQMMTile * kQMMXPad];

    const uint groups = K / kPrefillGroupSize;
    const uint bits = prefill_affine_bits();
    const uint row_bytes = K * bits / 8u;
    const uint n_base = tgid.x * kQMMTile;
    const uint t_base = tgid.y * kQMMTile;

    // Loader: thread `lid` (0..255) stages 8 consecutive k of one row and of
    // one token.
    const uint load_row = lid / 8u;
    const uint load_k = (lid % 8u) * 8u;
    const uint ln = n_base + load_row;
    const uint lt = t_base + load_row;

    const uint r0 = tid.x, r1 = tid.x + 16u;
    const uint t0 = tid.y, t1 = tid.y + 16u;
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (uint g = 0; g < groups; ++g) {
        const uint group_base = g * kPrefillGroupSize;
        if (ln < N) {
            device const uint8_t* w_row = W + ln * row_bytes;
            const float scale = float(scales[ln * groups + g]);
            const float bias = float(biases[ln * groups + g]);
            for (uint i = 0; i < 8u; ++i) {
                const uint q = prefill_affine_value(w_row, group_base + load_k + i, bits);
                ws[load_row * kQMMWPad + load_k + i] = fma(float(q), scale, bias);
            }
        } else {
            for (uint i = 0; i < 8u; ++i) ws[load_row * kQMMWPad + load_k + i] = 0.0f;
        }
        if (lt < T) {
            device const half* x_row = X + lt * K + group_base + load_k;
            for (uint i = 0; i < 8u; ++i) xs[load_row * kQMMXPad + load_k + i] = x_row[i];
        } else {
            for (uint i = 0; i < 8u; ++i) xs[load_row * kQMMXPad + load_k + i] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < kPrefillGroupSize; ++kk) {
            const float w0 = ws[r0 * kQMMWPad + kk];
            const float w1 = ws[r1 * kQMMWPad + kk];
            const float x0 = float(xs[t0 * kQMMXPad + kk]);
            const float x1 = float(xs[t1 * kQMMXPad + kk]);
            acc00 = fma(w0, x0, acc00);
            acc01 = fma(w1, x0, acc01);
            acc10 = fma(w0, x1, acc10);
            acc11 = fma(w1, x1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint n0 = n_base + r0, n1 = n_base + r1;
    const uint ta = t_base + t0, tb = t_base + t1;
    if (ta < T) {
        if (n0 < N) Y[ta * N + n0] = half(acc00);
        if (n1 < N) Y[ta * N + n1] = half(acc01);
    }
    if (tb < T) {
        if (n0 < N) Y[tb * N + n0] = half(acc10);
        if (n1 < N) Y[tb * N + n1] = half(acc11);
    }
}

static inline void prefill_rope_apply_neox_pair(
    device half* head_ptr,
    uint i,
    uint half_dim,
    uint freq_divisor,
    float position,
    float theta_base
) {
    const float exponent = -float(2u * i) / float(freq_divisor);
    const float freq = pow(theta_base, exponent);
    const float angle = position * freq;
    const float c = cos(angle);
    const float s = sin(angle);

    const uint i0 = i;
    const uint i1 = half_dim + i;
    const float x0 = float(head_ptr[i0]);
    const float x1 = float(head_ptr[i1]);
    head_ptr[i0] = half(x0 * c - x1 * s);
    head_ptr[i1] = half(x0 * s + x1 * c);
}

kernel void prefill_rope_default_neox_block(
    device half*   data                [[buffer(0)]],
    constant uint& start_position      [[buffer(1)]],
    constant uint& head_dim            [[buffer(2)]],
    constant uint& num_heads           [[buffer(3)]],
    constant uint& token_stride_elems  [[buffer(4)]],
    constant float& theta_base         [[buffer(5)]],
    uint3          gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_dim = head_dim / 2u;
    if (i >= half_dim) return;
    if (h >= num_heads) return;

    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_dim, head_dim,
                                 float(start_position + t), theta_base);
}

kernel void prefill_rope_proportional_neox_block(
    device half*   data                [[buffer(0)]],
    constant uint& start_position      [[buffer(1)]],
    constant uint& head_dim            [[buffer(2)]],
    constant uint& num_heads           [[buffer(3)]],
    constant uint& token_stride_elems  [[buffer(4)]],
    constant float& theta_base         [[buffer(5)]],
    constant uint& rotated_pairs       [[buffer(6)]],
    uint3          gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (i >= rotated_pairs) return;
    if (h >= num_heads) return;

    const uint half_dim = head_dim / 2u;
    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_dim, head_dim,
                                 float(start_position + t), theta_base);
}

// Qwen-style partial RoPE: rotation confined to the first `rotary_dim`
// elements per head, pairing (i, rotary_dim/2 + i), frequency divisor =
// rotary_dim; the remaining elements pass through untouched.
kernel void prefill_rope_neox_subdim_block(
    device half*   data                [[buffer(0)]],
    constant uint& start_position      [[buffer(1)]],
    constant uint& head_dim            [[buffer(2)]],
    constant uint& num_heads           [[buffer(3)]],
    constant uint& token_stride_elems  [[buffer(4)]],
    constant float& theta_base         [[buffer(5)]],
    constant uint& rotary_dim          [[buffer(6)]],
    uint3          gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_rotary = rotary_dim / 2u;
    if (i >= half_rotary) return;
    if (h >= num_heads) return;

    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_rotary, rotary_dim,
                                 float(start_position + t), theta_base);
}

// Interleaved mRoPE (Qwen3-VL, Qwen 3.5/3.6) over the same sub-dim pairing:
// each row carries its own (temporal, height, width) position, and rotary
// pair i turns with the height position when i % 3 == 1 and i < 3 * sections.x,
// with the width position when i % 3 == 2 and i < 3 * sections.y, and with the
// temporal one otherwise. A text row has all three equal, which is exactly
// `prefill_rope_neox_subdim_block` at that position; image rows are why this
// kernel exists.
kernel void prefill_rope_mrope_neox_subdim_block(
    device half*       data                [[buffer(0)]],
    device const int4* positions           [[buffer(1)]],
    constant uint&     head_dim            [[buffer(2)]],
    constant uint&     num_heads           [[buffer(3)]],
    constant uint&     token_stride_elems  [[buffer(4)]],
    constant float&    theta_base          [[buffer(5)]],
    constant uint&     rotary_dim          [[buffer(6)]],
    constant uint2&    sections            [[buffer(7)]],
    uint3              gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_rotary = rotary_dim / 2u;
    if (i >= half_rotary) return;
    if (h >= num_heads) return;

    const int4 pos = positions[t];
    int position = pos.x;
    if (i % 3u == 1u && i < 3u * sections.x) {
        position = pos.y;
    } else if (i % 3u == 2u && i < 3u * sections.y) {
        position = pos.z;
    }
    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_rotary, rotary_dim,
                                 float(position), theta_base);
}

kernel void prefill_rope_yarn_neox_subdim_block(
    device half* data [[buffer(0)]],
    device const float* inverse_frequencies [[buffer(1)]],
    constant uint& start_position [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& token_stride_elems [[buffer(5)]],
    constant uint& rotary_dim [[buffer(6)]],
    constant float& attention_factor [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint pair = gid.x;
    const uint head = gid.y;
    const uint token = gid.z;
    const uint half_rotary = rotary_dim / 2u;
    if (pair >= half_rotary || head >= num_heads) return;
    device half* row = data + token * token_stride_elems + head * head_dim;
    const float angle = float(start_position + token) * inverse_frequencies[pair];
    const float cosine = cos(angle) * attention_factor;
    const float sine = sin(angle) * attention_factor;
    const float x0 = float(row[pair]);
    const float x1 = float(row[half_rotary + pair]);
    row[pair] = half(x0 * cosine - x1 * sine);
    row[half_rotary + pair] = half(x0 * sine + x1 * cosine);
}

struct PrefillAttentionParams {
    uint startPosition;
    uint queryCount;
    uint headDim;
    uint numQHeads;
    uint numKVHeads;
    uint kvValidCount;
    uint slidingWindow;
    uint kvTokenStrideElements;
    uint qTokenStrideElements;
    uint oTokenStrideElements;
    float scale;
    uint kvBits;
    uint kvTokenStrideBytes;
    uint kvValueBytes;
    uint kvGroupSize;
    // Absolute positions [start, end) of an image whose tokens see each other
    // in both directions (Gemma 4's sliding layers). Empty when equal.
    uint bidirectionalBlockStart;
    uint bidirectionalBlockEnd;
    // Value-cache format (independent of K for asymmetric K8/V4).
    uint vBits;
    uint vTokenStrideBytes;
    uint vValueBytes;
};

// One past the last key query `abs_q` may see: itself, or the end of the
// bidirectional block it sits in. Non-decreasing in `abs_q`, so a tile's
// last row bounds the whole tile's key range.
static inline uint prefill_causal_end(constant PrefillAttentionParams& p, uint abs_q) {
    const bool in_block = abs_q >= p.bidirectionalBlockStart && abs_q < p.bidirectionalBlockEnd;
    return in_block ? p.bidirectionalBlockEnd : abs_q + 1u;
}

static inline float prefill_load_kv_fmt(
    device const uchar* cache,
    uint physical_position,
    uint flat_element,
    uint bits,
    uint stride_bytes,
    uint value_bytes,
    constant PrefillAttentionParams& p
) {
    const uint elements_per_row = p.numKVHeads * p.headDim;
    if (bits == 16u) {
        device const half* fp16 = reinterpret_cast<device const half*>(cache);
        return float(fp16[physical_position * p.kvTokenStrideElements + flat_element]);
    }
    device const uchar* row = cache + physical_position * stride_bytes;
    uint quantized;
    if (bits == 8u) {
        quantized = uint(row[flat_element]);
    } else {
        const uchar packed = row[flat_element / 2u];
        quantized = (flat_element & 1u) == 0u
            ? uint(packed & 0x0fu) : uint(packed >> 4u);
    }
    const uint groups = (elements_per_row + p.kvGroupSize - 1u) / p.kvGroupSize;
    device const half* scales = reinterpret_cast<device const half*>(row + value_bytes);
    device const half* biases = scales + groups;
    const uint group = flat_element / p.kvGroupSize;
    return float(quantized) * float(scales[group]) + float(biases[group]);
}

static inline float prefill_load_kv(
    device const uchar* cache,
    uint physical_position,
    uint flat_element,
    constant PrefillAttentionParams& p
) {
    return prefill_load_kv_fmt(cache, physical_position, flat_element,
                               p.kvBits, p.kvTokenStrideBytes, p.kvValueBytes, p);
}

static inline float prefill_load_v(
    device const uchar* cache,
    uint physical_position,
    uint flat_element,
    constant PrefillAttentionParams& p
) {
    return prefill_load_kv_fmt(cache, physical_position, flat_element,
                               p.vBits, p.vTokenStrideBytes, p.vValueBytes, p);
}

static inline uint prefill_kv_slot(uint logical) {
    return (is_function_constant_defined(FC_PREFILL_KV_RING_CAP) &&
            FC_PREFILL_KV_RING_CAP != 0u)
        ? (logical % FC_PREFILL_KV_RING_CAP)
        : logical;
}

static inline float prefill_attention_tg_sum(
    float value,
    uint lane,
    uint simd_group,
    uint simdgroups,
    threadgroup float* partial
) {
    float s = simd_sum(value);
    if (lane == 0u) {
        partial[simd_group] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0u) {
        float v = lane < simdgroups ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) {
            partial[0] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

/// One key's Q.K with the affine-group work hoisted out of the element loop.
///
/// `prefill_load_kv` is correct but costs two integer divisions and three loads
/// per element, and the scale/bias pair only changes every `kvGroupSize`
/// elements -- two distinct groups for a 128-wide head. Per group this instead
/// computes
///
///     sum_e q_e * (quant_e * s + b)  ==  s * sum_e q_e*quant_e + b * sum_e q_e
///
/// so the scale and bias are applied once per group rather than once per
/// element, and `sum_e q_e` does not depend on the key at all -- the caller
/// precomputes it once per query and passes it in.
static inline float prefill_qsa_dot(
    device const uchar* cache,
    uint phys,
    uint base,
    uint HD,
    threadgroup const half* q_smem,
    threadgroup const float* q_group_sum,
    constant PrefillAttentionParams& p
) {
    if (p.kvBits == 16u) {
        device const half* fp16 = reinterpret_cast<device const half*>(cache);
        device const half* row = fp16 + phys * p.kvTokenStrideElements + base;
        float dot = 0.0f;
        for (uint e = 0u; e < HD; ++e) { dot = fma(float(q_smem[e]), float(row[e]), dot); }
        return dot;
    }
    device const uchar* row = cache + phys * p.kvTokenStrideBytes;
    const uint elements_per_row = p.numKVHeads * p.headDim;
    const uint groups = (elements_per_row + p.kvGroupSize - 1u) / p.kvGroupSize;
    device const half* scales = reinterpret_cast<device const half*>(row + p.kvValueBytes);
    device const half* biases = scales + groups;

    float dot = 0.0f;
    uint e = 0u;
    // Span index, not e / kvGroupSize: the head's base need not sit on a group
    // boundary, in which case the first span is short and every later index
    // would be off by one against the producer.
    uint gi = 0u;
    while (e < HD) {
        const uint flat = base + e;
        const uint group = flat / p.kvGroupSize;
        // How far to the end of this affine group, clamped to the head.
        const uint span = min(HD - e, p.kvGroupSize - (flat % p.kvGroupSize));
        float sq = 0.0f;
        if (p.kvBits == 8u) {
            for (uint i = 0u; i < span; ++i) {
                sq = fma(float(q_smem[e + i]), float(row[flat + i]), sq);
            }
        } else {
            for (uint i = 0u; i < span; ++i) {
                const uint fe = flat + i;
                const uchar packed = row[fe / 2u];
                const uint q = (fe & 1u) == 0u ? uint(packed & 0x0fu) : uint(packed >> 4u);
                sq = fma(float(q_smem[e + i]), float(q), sq);
            }
        }
        // q_group_sum holds sum(q) for the same span, so the bias term is one
        // multiply instead of `span` adds.
        dot = fma(float(scales[group]), sq,
                  fma(float(biases[group]), q_group_sum[gi], dot));
        e += span;
        gi += 1u;
    }
    return dot;
}

constant constexpr uint kPrefillQSATile = 128u;
constant constexpr uint kPrefillQSAMaxHeadDim = 512u;

/// Same result as `attention_prefill_causal_tiled`, arranged so the threadgroup
/// synchronises once per *tile* of keys instead of once per key.
///
/// The original owns one head-dim element per thread and reduces across the
/// threadgroup for every key's dot product: ~2,048 reductions per query per
/// head at the shipped budget, which is what left QSA layers at 6.8x a GDN
/// layer even after the selection was compacted. Here a thread computes one
/// key's dot product end to end -- no reduction at all -- the tile's scores go
/// to threadgroup memory, and the running softmax advances once per tile.
///
/// Traffic is unchanged: phase A reads TILE x headDim of K, phase C reads
/// TILE x headDim of V, exactly as before. Only the barrier count moves, from
/// O(keys) to O(keys / TILE).
kernel void attention_prefill_causal_qsa_tiled(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    device const uchar* keep [[buffer(5)]],
    constant uint& useKeep [[buffer(6)]],
    constant uint& keepStride [[buffer(7)]],
    device const uint* keepIdx [[buffer(8)]],
    device const uint* keepCount [[buffer(9)]],
    constant uint& keepIdxStride [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 threads3 [[threads_per_threadgroup]]
) {
    const uint t = tg.x;
    const uint qh = tg.y;
    if (t >= p.queryCount || qh >= p.numQHeads) return;

    threadgroup float s_score[kPrefillQSATile];
    threadgroup uint  s_key[kPrefillQSATile];
    threadgroup half  q_smem[kPrefillQSAMaxHeadDim];
    threadgroup float q_gsum[kPrefillQSAMaxHeadDim / 16u];

    const uint threads = threads3.x;
    const uint d = tid.x;
    const uint HD = p.headDim;
    const bool owns = d < HD;
    const uint q_per_kv = p.numQHeads / p.numKVHeads;
    const uint kvh = qh / q_per_kv;
    const uint abs_q = p.startPosition + t;
    uint first = 0u;
    if (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow) {
        first = abs_q + 1u - p.slidingWindow;
    }
    const uint last_exclusive = min(p.kvValidCount, prefill_causal_end(p, abs_q));

    device const half* q_row = Q + t * p.qTokenStrideElements + qh * HD;
    for (uint i = d; i < HD; i += threads) { q_smem[i] = q_row[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // sum(q) per affine group: the bias half of every key's dot product, and
    // the same for all of them.
    const uint qBase = kvh * HD;   // K and V are indexed from the kv head
    if (d == 0u) {
        uint e = 0u;
        uint gi = 0u;
        while (e < HD) {
            const uint flat = qBase + e;
            const uint span = min(HD - e, p.kvGroupSize - (flat % p.kvGroupSize));
            float acc_q = 0.0f;
            for (uint i = 0u; i < span; ++i) { acc_q += float(q_smem[e + i]); }
            q_gsum[gi] = acc_q;
            e += span;
            gi += 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool compacted = (useKeep == 2u);
    const uint iterations = compacted ? keepCount[t] : (last_exclusive - first);

    float row_max = -INFINITY;
    float row_sum = 0.0f;
    float acc = 0.0f;

    for (uint base = 0u; base < iterations; base += kPrefillQSATile) {
        const uint n = min(kPrefillQSATile, iterations - base);

        // Phase A: one key per thread, whole dot product, no reduction.
        for (uint i = d; i < n; i += threads) {
            const uint step = base + i;
            uint key;
            bool valid;
            if (compacted) {
                key = keepIdx[t * keepIdxStride + step];
                valid = (key >= first && key < last_exclusive);
            } else {
                key = first + step;
                valid = (useKeep == 0u) || (keep[t * keepStride + key] != 0u);
            }
            float dot = 0.0f;
            if (valid) {
                dot = prefill_qsa_dot(K, prefill_kv_slot(key), kvh * HD, HD,
                                      q_smem, q_gsum, p);
            }
            s_key[i] = key;
            // A dropped key must contribute nothing through the softmax, and
            // exp(-inf - m) is exactly zero for any finite running maximum.
            s_score[i] = valid ? dot * p.scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B: every thread reads the whole tile from threadgroup memory
        // rather than reducing across threads -- n scratch loads beat a
        // barrier, and it keeps the running softmax identical in every thread.
        float tile_max = -INFINITY;
        for (uint i = 0u; i < n; ++i) { tile_max = max(tile_max, s_score[i]); }
        const float new_max = max(row_max, tile_max);
        // A tile in which every key was dropped leaves new_max at -inf, and
        // exp(-inf - -inf) is NaN rather than 0. Nothing in such a tile can
        // contribute, so carry the running state through untouched. The test
        // is uniform across the threadgroup, so the barrier below is still
        // reached by every thread.
        const bool tileContributes = isfinite(new_max);
        const float old_scale = (row_sum > 0.0f && tileContributes)
            ? fast::exp(row_max - new_max) : (row_sum > 0.0f ? 1.0f : 0.0f);

        // Phase C: accumulate this thread's output element over the tile.
        float tile_sum = 0.0f;
        float a = acc * old_scale;
        for (uint i = 0u; tileContributes && i < n; ++i) {
            const float w = isfinite(s_score[i])
                ? fast::exp(s_score[i] - new_max) : 0.0f;
            tile_sum += w;
            if (owns && w > 0.0f) {
                const uint phys = prefill_kv_slot(s_key[i]);
                a = fma(w, prefill_load_v(V, phys, kvh * HD + d, p), a);
            }
        }
        acc = a;
        row_sum = row_sum * old_scale + tile_sum;
        if (tileContributes) { row_max = new_max; }
        // s_score/s_key are rewritten next iteration.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (owns) {
        device half* out_row = O + t * p.oTokenStrideElements + qh * HD;
        out_row[d] = row_sum > 0.0f ? half(acc / row_sum) : half(0.0f);
    }
}

/// `attention_prefill_causal_qsa_tiled` for eight query heads a KV head (256
/// wide, 8-bit K/V in groups of 64, compacted selection: Qwen3.8 and Qwen4),
/// one threadgroup per query row and KV head instead of one per query head.
///
/// The eight heads attend to the same keys, so each key and value is loaded
/// and dequantized once for all of them; a key's softmax weight is computed by
/// the one thread that scored it instead of by all 256; and key bytes become
/// floats two at a time (see `gguf_scale_bytes16`). Every head's own sums are
/// the same operations in the same order, so the output is bit-identical.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void attention_prefill_causal_qsa_shared_kv(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    device const uint* keepIdx [[buffer(8)]],
    device const uint* keepCount [[buffer(9)]],
    constant uint& keepIdxStride [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint HD = 256u, H = 8u, TILE = kPrefillQSATile;
    const uint t = tg.x;
    const uint kvh = tg.y;
    if (t >= p.queryCount || kvh >= p.numKVHeads) return;

    // Heads are packed in the two float4s of a pair, so [2 * i + h / 4][h % 4].
    threadgroup half4 q_smem[HD * 2u];
    threadgroup float4 q_gsum[4u * 2u];
    threadgroup float4 s_weight[TILE * 2u];
    threadgroup float4 s_max[8u * 2u];
    threadgroup uint s_key[TILE];
    threadgroup float s_sum[H];

    device const half* q_rows = Q + t * p.qTokenStrideElements + kvh * H * HD;
    q_smem[2u * d] = half4(q_rows[d], q_rows[HD + d], q_rows[2u * HD + d], q_rows[3u * HD + d]);
    q_smem[2u * d + 1u] = half4(q_rows[4u * HD + d], q_rows[5u * HD + d],
                                q_rows[6u * HD + d], q_rows[7u * HD + d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 8u) {
        float4 sum = 0.0f;
        for (uint e = 0u; e < 64u; ++e) { sum += float4(q_smem[2u * ((d / 2u) * 64u + e) + (d & 1u)]); }
        q_gsum[d] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint abs_q = p.startPosition + t;
    const uint first = (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow)
        ? abs_q + 1u - p.slidingWindow : 0u;
    const uint last_exclusive = min(p.kvValidCount, prefill_causal_end(p, abs_q));
    const uint iterations = keepCount[t];
    const uint groups = (p.numKVHeads * HD) / 64u;
    const uint base_element = kvh * HD;
    const uint own_group = (base_element + d) / 64u;

    float4 max0 = -INFINITY, max1 = -INFINITY;   // running maximum per head
    float4 acc0 = 0.0f, acc1 = 0.0f;             // this thread's output element per head
    float row_sum = 0.0f;                        // head d's weight sum, threads 0...7 only

    for (uint base = 0u; base < iterations; base += TILE) {
        const uint n = min(TILE, iterations - base);

        // One key per thread: eight whole dot products.
        float4 score0 = -INFINITY, score1 = -INFINITY;
        if (d < n) {
            const uint key = keepIdx[t * keepIdxStride + base + d];
            const bool valid = key >= first && key < last_exclusive;
            s_key[d] = valid ? key : first;
            if (valid) {
                device const uchar* row = K + key * p.kvTokenStrideBytes;
                device const half* scales = reinterpret_cast<device const half*>(row + p.kvValueBytes) + base_element / 64u;
                device const half* biases = scales + groups;
                device const uint* words = reinterpret_cast<device const uint*>(row + base_element);
                float4 dot0 = 0.0f, dot1 = 0.0f;
                for (uint g = 0u; g < 4u; ++g) {
                    float4 sq0 = 0.0f, sq1 = 0.0f;
                    for (uint w = 0u; w < 16u; ++w) {
                        const uint bytes = words[g * 16u + w];
                        const half2 even = as_type<half2>(bytes & 0x00FF00FFu);
                        const half2 odd = as_type<half2>((bytes >> 8) & 0x00FF00FFu);
                        const float4 k = float4(float(even.x), float(odd.x), float(even.y), float(odd.y));
                        threadgroup const half4* q = q_smem + 2u * (g * 64u + w * 4u);
                        for (uint j = 0u; j < 4u; ++j) {
                            sq0 = fma(float4(q[2u * j]), float4(k[j]), sq0);
                            sq1 = fma(float4(q[2u * j + 1u]), float4(k[j]), sq1);
                        }
                    }
                    const float4 s = float(scales[g]) * 16777216.0f;
                    const float4 b = float(biases[g]);
                    dot0 = fma(s, sq0, fma(b, q_gsum[2u * g], dot0));
                    dot1 = fma(s, sq1, fma(b, q_gsum[2u * g + 1u], dot1));
                }
                score0 = dot0 * p.scale;
                score1 = dot1 * p.scale;
            }
        }
        const float4 sg0 = simd_max(score0), sg1 = simd_max(score1);
        if (lane == 0u) { s_max[2u * sg] = sg0; s_max[2u * sg + 1u] = sg1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 new0 = max0, new1 = max1;
        for (uint i = 0u; i < sgs; ++i) { new0 = max(new0, s_max[2u * i]); new1 = max(new1, s_max[2u * i + 1u]); }
        // A head with no key yet keeps nothing; one whose maximum is set has a
        // positive weight sum, because its best key weighs exp(0).
        const float4 old0 = select(float4(0.0f), fast::exp(max0 - new0), max0 > -INFINITY);
        const float4 old1 = select(float4(0.0f), fast::exp(max1 - new1), max1 > -INFINITY);
        if (d < n) {
            s_weight[2u * d] = select(float4(0.0f), fast::exp(score0 - new0), score0 > -INFINITY);
            s_weight[2u * d + 1u] = select(float4(0.0f), fast::exp(score1 - new1), score1 > -INFINITY);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 a0 = acc0 * old0, a1 = acc1 * old1;
        float tile_sum = 0.0f;
        for (uint i = 0u; i < n; ++i) {
            const float4 w0 = s_weight[2u * i], w1 = s_weight[2u * i + 1u];
            device const uchar* row = V + s_key[i] * p.kvTokenStrideBytes;
            device const half* scales = reinterpret_cast<device const half*>(row + p.kvValueBytes) + own_group;
            const float v = float(uint(row[base_element + d])) * float(scales[0]) + float(scales[groups]);
            a0 = fma(w0, float4(v), a0);
            a1 = fma(w1, float4(v), a1);
            if (d < H) { tile_sum += d < 4u ? w0[d] : w1[d - 4u]; }
        }
        acc0 = a0;
        acc1 = a1;
        if (d < H) { row_sum = row_sum * (d < 4u ? old0[d] : old1[d - 4u]) + tile_sum; }
        max0 = new0;
        max1 = new1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (d < H) { s_sum[d] = row_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* out_rows = O + t * p.oTokenStrideElements + kvh * H * HD;
    for (uint h = 0u; h < H; ++h) {
        const float acc = h < 4u ? acc0[h] : acc1[h - 4u];
        out_rows[h * HD + d] = s_sum[h] > 0.0f ? half(acc / s_sum[h]) : half(0.0f);
    }
}

/// Asymmetric K8/V4 counterpart to `attention_prefill_causal_qsa_shared_kv`:
/// keeps the symmetric K8/V8 kernel untouched for bit-identical defaults while
/// sharing K8 and packed V4 loads across the 8 query heads per KV head.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void attention_prefill_causal_qsa_shared_kv_k8v4(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    device const uint* keepIdx [[buffer(8)]],
    device const uint* keepCount [[buffer(9)]],
    constant uint& keepIdxStride [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint HD = 256u, H = 8u, TILE = kPrefillQSATile;
    const uint t = tg.x;
    const uint kvh = tg.y;
    if (t >= p.queryCount || kvh >= p.numKVHeads) return;

    threadgroup half4 q_smem[HD * 2u];
    threadgroup float4 q_gsum[4u * 2u];
    threadgroup float4 s_weight[TILE * 2u];
    threadgroup float4 s_max[8u * 2u];
    threadgroup uint s_key[TILE];
    threadgroup float s_sum[H];

    device const half* q_rows = Q + t * p.qTokenStrideElements + kvh * H * HD;
    q_smem[2u * d] = half4(q_rows[d], q_rows[HD + d], q_rows[2u * HD + d], q_rows[3u * HD + d]);
    q_smem[2u * d + 1u] = half4(q_rows[4u * HD + d], q_rows[5u * HD + d],
                                q_rows[6u * HD + d], q_rows[7u * HD + d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 8u) {
        float4 sum = 0.0f;
        for (uint e = 0u; e < 64u; ++e) { sum += float4(q_smem[2u * ((d / 2u) * 64u + e) + (d & 1u)]); }
        q_gsum[d] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint abs_q = p.startPosition + t;
    const uint first = (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow)
        ? abs_q + 1u - p.slidingWindow : 0u;
    const uint last_exclusive = min(p.kvValidCount, prefill_causal_end(p, abs_q));
    const uint iterations = keepCount[t];
    const uint groups = (p.numKVHeads * HD) / 64u;
    const uint base_element = kvh * HD;
    const uint own_flat = base_element + d;
    const uint own_group = own_flat / 64u;

    float4 max0 = -INFINITY, max1 = -INFINITY;
    float4 acc0 = 0.0f, acc1 = 0.0f;
    float row_sum = 0.0f;

    for (uint base = 0u; base < iterations; base += TILE) {
        const uint n = min(TILE, iterations - base);

        float4 score0 = -INFINITY, score1 = -INFINITY;
        if (d < n) {
            const uint key = keepIdx[t * keepIdxStride + base + d];
            const bool valid = key >= first && key < last_exclusive;
            s_key[d] = valid ? key : first;
            if (valid) {
                device const uchar* row = K + key * p.kvTokenStrideBytes;
                device const half* scales = reinterpret_cast<device const half*>(row + p.kvValueBytes) + base_element / 64u;
                device const half* biases = scales + groups;
                device const uint* words = reinterpret_cast<device const uint*>(row + base_element);
                float4 dot0 = 0.0f, dot1 = 0.0f;
                for (uint g = 0u; g < 4u; ++g) {
                    float4 sq0 = 0.0f, sq1 = 0.0f;
                    for (uint w = 0u; w < 16u; ++w) {
                        const uint bytes = words[g * 16u + w];
                        const half2 even = as_type<half2>(bytes & 0x00FF00FFu);
                        const half2 odd = as_type<half2>((bytes >> 8) & 0x00FF00FFu);
                        const float4 k = float4(float(even.x), float(odd.x), float(even.y), float(odd.y));
                        threadgroup const half4* q = q_smem + 2u * (g * 64u + w * 4u);
                        for (uint j = 0u; j < 4u; ++j) {
                            sq0 = fma(float4(q[2u * j]), float4(k[j]), sq0);
                            sq1 = fma(float4(q[2u * j + 1u]), float4(k[j]), sq1);
                        }
                    }
                    const float4 s = float(scales[g]) * 16777216.0f;
                    const float4 b = float(biases[g]);
                    dot0 = fma(s, sq0, fma(b, q_gsum[2u * g], dot0));
                    dot1 = fma(s, sq1, fma(b, q_gsum[2u * g + 1u], dot1));
                }
                score0 = dot0 * p.scale;
                score1 = dot1 * p.scale;
            }
        }
        const float4 sg0 = simd_max(score0), sg1 = simd_max(score1);
        if (lane == 0u) { s_max[2u * sg] = sg0; s_max[2u * sg + 1u] = sg1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 new0 = max0, new1 = max1;
        for (uint i = 0u; i < sgs; ++i) { new0 = max(new0, s_max[2u * i]); new1 = max(new1, s_max[2u * i + 1u]); }
        const float4 old0 = select(float4(0.0f), fast::exp(max0 - new0), max0 > -INFINITY);
        const float4 old1 = select(float4(0.0f), fast::exp(max1 - new1), max1 > -INFINITY);
        if (d < n) {
            s_weight[2u * d] = select(float4(0.0f), fast::exp(score0 - new0), score0 > -INFINITY);
            s_weight[2u * d + 1u] = select(float4(0.0f), fast::exp(score1 - new1), score1 > -INFINITY);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 a0 = acc0 * old0, a1 = acc1 * old1;
        float tile_sum = 0.0f;
        for (uint i = 0u; i < n; ++i) {
            const float4 w0 = s_weight[2u * i], w1 = s_weight[2u * i + 1u];
            device const uchar* row = V + s_key[i] * p.vTokenStrideBytes;
            device const half* scales = reinterpret_cast<device const half*>(row + p.vValueBytes) + own_group;
            const uchar packed = row[own_flat >> 1];
            const uint qv = (own_flat & 1u) == 0u ? uint(packed & 0x0fu) : uint(packed >> 4u);
            const float v = float(qv) * float(scales[0]) + float(scales[groups]);
            a0 = fma(w0, float4(v), a0);
            a1 = fma(w1, float4(v), a1);
            if (d < H) { tile_sum += d < 4u ? w0[d] : w1[d - 4u]; }
        }
        acc0 = a0;
        acc1 = a1;
        if (d < H) { row_sum = row_sum * (d < 4u ? old0[d] : old1[d - 4u]) + tile_sum; }
        max0 = new0;
        max1 = new1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (d < H) { s_sum[d] = row_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* out_rows = O + t * p.oTokenStrideElements + kvh * H * HD;
    for (uint h = 0u; h < H; ++h) {
        const float acc = h < 4u ? acc0[h] : acc1[h - 4u];
        out_rows[h * HD + d] = s_sum[h] > 0.0f ? half(acc / s_sum[h]) : half(0.0f);
    }
}

[[kernel, max_total_threads_per_threadgroup(512)]]
kernel void attention_prefill_causal_tiled(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    // Sparse-attention selection, one row of `keepStride` bytes per query.
    // Unlike decode's single query, a chunk's rows each pick their own keys,
    // so this is a matrix and not a vector.
    device const uchar* keep [[buffer(5)]],
    constant uint& useKeep [[buffer(6)]],
    constant uint& keepStride [[buffer(7)]],
    // useKeep == 2: the selection arrived compacted as ascending key ids,
    // `keepCounts[query]` of them. The mask form made this loop O(context) --
    // one byte-load per visible key per query per head -- to discover an
    // answer the indexer already knew was O(budget). At 10k context that was
    // 4.53s per layer-chunk against 1.42s at 2.4k, where the two coincide.
    device const uint* keepIdx [[buffer(8)]],
    device const uint* keepCount [[buffer(9)]],
    constant uint& keepIdxStride [[buffer(10)]],
    device const bfloat* softmax_offset [[buffer(11)]],
    constant uint& use_sink [[buffer(12)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    const uint t = tg.x;
    const uint qh = tg.y;
    if (t >= p.queryCount || qh >= p.numQHeads) return;

    threadgroup float partial[2u * kPrefillAttentionMaxSimdGroups];

    const uint d = tid.x;
    const bool owns = d < p.headDim;
    const uint q_per_kv = p.numQHeads / p.numKVHeads;
    const uint kvh = qh / q_per_kv;
    const uint abs_q = p.startPosition + t;
    uint first = 0u;
    if (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow) {
        first = abs_q + 1u - p.slidingWindow;
    }
    const uint last_exclusive = min(p.kvValidCount, prefill_causal_end(p, abs_q));

    device const half* q_row = Q + t * p.qTokenStrideElements + qh * p.headDim;
    float row_max = -INFINITY;
    float row_sum = 0.0f;
    float acc = 0.0f;

    // Compacted selections iterate the budget; everything else iterates the
    // visible range. Both bounds are uniform across the threadgroup, so the
    // reduction below is reached by every thread the same number of times.
    const bool compacted = (useKeep == 2u);
    const uint iterations = compacted ? keepCount[t] : (last_exclusive - first);
    for (uint step = 0u; step < iterations; ++step) {
        uint key;
        if (compacted) {
            key = keepIdx[t * keepIdxStride + step];
            // The host selects only visible keys, but a stale or truncated
            // list must not read outside the cache rather than merely give a
            // wrong answer.
            if (key < first || key >= last_exclusive) { continue; }
        } else {
            key = first + step;
            // Uniform across the threadgroup -- `t` and `key` are the same for
            // every thread in it -- so skipping here cannot strand anyone at the
            // threadgroup reduction below.
            if (useKeep != 0u && keep[t * keepStride + key] == 0u) { continue; }
        }
        const uint phys_key = prefill_kv_slot(key);
        const float qv = owns ? float(q_row[d]) : 0.0f;
        const uint flat = kvh * p.headDim + d;
        const float kv = owns ? prefill_load_kv(K, phys_key, flat, p) : 0.0f;
        const uint bank = key & 1u;
        const float score = prefill_attention_tg_sum(
            qv * kv,
            lane,
            simd_group,
            simdgroups,
            partial + bank * kPrefillAttentionMaxSimdGroups) * p.scale;

        const float new_max = max(row_max, score);
        const float old_scale = row_sum > 0.0f ? fast::exp(row_max - new_max) : 0.0f;
        const float new_scale = fast::exp(score - new_max);
        if (owns) {
            const float vv = prefill_load_v(V, phys_key, flat, p);
            acc = fma(new_scale, vv, acc * old_scale);
        }
        row_sum = row_sum * old_scale + new_scale;
        row_max = new_max;
    }

    if (use_sink != 0 && softmax_offset != nullptr) {
        const float sink = float(softmax_offset[qh]);
        const float new_max = max(row_max, sink);
        const float old_scale = row_sum > 0.0f ? fast::exp(row_max - new_max) : 0.0f;
        row_sum = row_sum * old_scale + fast::exp(sink - new_max);
        acc = acc * old_scale;
        row_max = new_max;
    }

    if (owns) {
        device half* out_row = O + t * p.oTokenStrideElements + qh * p.headDim;
        out_row[d] = row_sum > 0.0f ? half(acc / row_sum) : half(0.0f);
    }
}


// Flash attention for prefill on simdgroup matrices (Apple7+), for GPUs
// without the Apple10 tensor ops. `attention_prefill_causal_tiled` runs one
// threadgroup per (query, head) and meets at a threadgroup reduction for every
// key; this runs one threadgroup per (8-query tile, KV head), one simdgroup per
// query head sharing that KV head, and pays two barriers per 16 keys. Q.K^T
// and P.V are 8x8 matrix multiplies; softmax is online, per query row.
//
// Same inputs, masking and output as the tiled kernel without a selection
// (useKeep == 0). Grid: (ceil(queryCount / 8), numKVHeads); threads:
// 32 * (numQHeads / numKVHeads), at most 8 simdgroups.
constant constexpr uint kPrefillFlashQ = 8;
constant constexpr uint kPrefillFlashMaxSimdGroups = 8;

template <uint HD, uint BK>
static inline void prefill_flash_load_tile(
    device const uchar* cache,
    threadgroup half* tile,
    uint block_start,
    uint key_end,
    uint kvh,
    uint tid,
    uint nthreads,
    uint bits,
    uint stride_bytes,
    uint value_bytes,
    constant PrefillAttentionParams& p
) {
    constexpr uint QUADS_PER_ROW = HD / 4u;
    const uint elements_per_row = p.numKVHeads * HD;
    const uint groups = (elements_per_row + p.kvGroupSize - 1u) / p.kvGroupSize;
    for (uint quad = tid; quad < BK * QUADS_PER_ROW; quad += nthreads) {
        const uint row = quad / QUADS_PER_ROW;
        const uint d = (quad % QUADS_PER_ROW) * 4u;
        const uint key = block_start + row;
        half4 value = half4(0.0h);
        // Keys past the visible range are zero, not whatever the cache holds:
        // their P is zero, and 0 * NaN would still poison the row.
        if (key < key_end) {
            const uint phys = prefill_kv_slot(key);
            const uint flat = kvh * HD + d;
            if (bits == 16u) {
                device const half* src = reinterpret_cast<device const half*>(cache)
                    + phys * p.kvTokenStrideElements + flat;
                value = half4(src[0], src[1], src[2], src[3]);
            } else if (bits == 8u && (p.kvGroupSize & 3u) == 0u) {
                device const uchar* row_bytes = cache + phys * stride_bytes;
                device const half* scales =
                    reinterpret_cast<device const half*>(row_bytes + value_bytes);
                const uint group = flat / p.kvGroupSize;
                const float scale = float(scales[group]);
                const float bias = float(scales[groups + group]);
                const float4 q = float4(row_bytes[flat], row_bytes[flat + 1u],
                                        row_bytes[flat + 2u], row_bytes[flat + 3u]);
                value = half4(q * scale + bias);
            } else if (bits == 4u && (p.kvGroupSize & 3u) == 0u) {
                device const uchar* row_bytes = cache + phys * stride_bytes;
                device const half* scales =
                    reinterpret_cast<device const half*>(row_bytes + value_bytes);
                const uint group = flat / p.kvGroupSize;
                const float scale = float(scales[group]);
                const float bias = float(scales[groups + group]);
                const uchar b0 = row_bytes[flat >> 1];
                const uchar b1 = row_bytes[(flat >> 1) + 1u];
                const float4 q = float4(b0 & 0x0fu, b0 >> 4u, b1 & 0x0fu, b1 >> 4u);
                value = half4(q * scale + bias);
            } else {
                value = half4(prefill_load_kv_fmt(cache, phys, flat, bits, stride_bytes, value_bytes, p),
                              prefill_load_kv_fmt(cache, phys, flat + 1u, bits, stride_bytes, value_bytes, p),
                              prefill_load_kv_fmt(cache, phys, flat + 2u, bits, stride_bytes, value_bytes, p),
                              prefill_load_kv_fmt(cache, phys, flat + 3u, bits, stride_bytes, value_bytes, p));
            }
        }
        threadgroup half* dst = tile + row * HD + d;
        dst[0] = value.x; dst[1] = value.y; dst[2] = value.z; dst[3] = value.w;
    }
}

// BK keys per K/V tile: 16 for head dims up to 256; 8 for 512 (Gemma 4's
// full-attention layers), where two 16-key half tiles alone would fill the
// 32 KB of threadgroup memory. Each lane owns BK/4 columns of one query row of
// the 8 x BK score block, which is BK/8 8x8 matrices.
//
// MSG is the most simdgroups (query heads per KV head) a variant serves; the
// per-simdgroup scratch is sized by it. The default 8 covers Qwen's 16/2
// heads; Gemma 4's sliding layers (16/8, two simdgroups) take the MSG = 2
// variant, whose threadgroup memory drops from 24 to 18 KB so more
// threadgroups fit at once: 194 -> 153 ms a layer for a 3,924-token prompt
// with an 8-bit KV cache. Only the scratch size differs, so the output is
// bit-identical to the MSG = 8 variant.
template <uint HD, uint BK, uint MSG = kPrefillFlashMaxSimdGroups>
[[max_total_threads_per_threadgroup(256)]]
kernel void attention_prefill_causal_flash_sgmm(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    device const bfloat* softmax_offset [[buffer(5)]],
    constant uint& use_sink [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    constexpr uint NC = HD / 8u;
    constexpr uint SB = BK / 8u;     // 8x8 score blocks per key tile
    constexpr uint EPL = BK / 4u;    // score columns per lane
    threadgroup half k_tile[BK * HD];
    threadgroup half v_tile[BK * HD];
    // Per simdgroup: scores 8xBK (float), probabilities 8xBK (half), and an
    // 8x8 diagonal for rescaling the output rows.
    threadgroup float s_scratch[MSG][kPrefillFlashQ * BK];
    threadgroup half p_scratch[MSG][kPrefillFlashQ * BK];
    threadgroup float d_scratch[MSG][64];

    const uint tile_start = tg.x * kPrefillFlashQ;
    const uint kvh = tg.y;
    if (tile_start >= p.queryCount || kvh >= p.numKVHeads) return;
    const uint q_per_kv = p.numQHeads / p.numKVHeads;
    const uint nthreads = simdgroups * 32u;
    const uint qh = kvh * q_per_kv + sg;

    threadgroup float* s_mem = s_scratch[sg];
    threadgroup half* p_mem = p_scratch[sg];
    threadgroup float* d_mem = d_scratch[sg];
    d_mem[lane * 2u] = 0.0f;
    d_mem[lane * 2u + 1u] = 0.0f;

    const uint r = lane / 4u;
    const uint c0 = (lane % 4u) * EPL;
    const uint qi = tile_start + r;
    const bool row_valid = qi < p.queryCount;
    const uint abs_q = p.startPosition + qi;
    uint row_first = 0u;
    if (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow) {
        row_first = abs_q + 1u - p.slidingWindow;
    }
    const uint row_end = row_valid ? min(p.kvValidCount, prefill_causal_end(p, abs_q)) : 0u;

    // Key range for the whole tile: the first row sees the earliest keys, the
    // last valid row the latest.
    const uint last_q = min(tile_start + kPrefillFlashQ, p.queryCount) - 1u;
    const uint first_abs = p.startPosition + tile_start;
    uint key_begin = 0u;
    if (p.slidingWindow != 0u && first_abs + 1u > p.slidingWindow) {
        key_begin = first_abs + 1u - p.slidingWindow;
    }
    const uint key_end = min(p.kvValidCount, prefill_causal_end(p, p.startPosition + last_q));

    // Q for this head, 8 rows x HD, staged through p_mem SB chunks at a time
    // so partial tiles and unaligned strides never reach simdgroup_load.
    simdgroup_half8x8 qm[NC];
    device const half* q_row = Q + qi * p.qTokenStrideElements + qh * HD;
    for (uint c = 0u; c < NC; c += SB) {
        for (uint i = 0u; i < EPL; ++i) {
            p_mem[r * BK + c0 + i] = row_valid ? q_row[c * 8u + c0 + i] : 0.0h;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < SB; ++b) {
            simdgroup_load(qm[c + b], p_mem + 8u * b, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 om[NC];
    for (uint c = 0u; c < NC; ++c) {
        om[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float row_max = -INFINITY;
    float row_sum = 0.0f;

    for (uint block = key_begin; block < key_end; block += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefill_flash_load_tile<HD, BK>(K, k_tile, block, key_end, kvh, tid, nthreads,
                                        p.kvBits, p.kvTokenStrideBytes, p.kvValueBytes, p);
        prefill_flash_load_tile<HD, BK>(V, v_tile, block, key_end, kvh, tid, nthreads,
                                        p.vBits, p.vTokenStrideBytes, p.vValueBytes, p);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sm[SB];
        for (uint b = 0u; b < SB; ++b) {
            sm[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint c = 0u; c < NC; ++c) {
            for (uint b = 0u; b < SB; ++b) {
                simdgroup_half8x8 kb;
                simdgroup_load(kb, k_tile + 8u * b * HD + c * 8u, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sm[b], qm[c], kb, sm[b]);
            }
        }
        for (uint b = 0u; b < SB; ++b) {
            simdgroup_store(sm[b], s_mem + 8u * b, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float scores[EPL];
        float block_max = -INFINITY;
        for (uint i = 0u; i < EPL; ++i) {
            const uint key = block + c0 + i;
            const bool visible = key >= row_first && key < row_end;
            scores[i] = visible ? s_mem[r * BK + c0 + i] * p.scale : -INFINITY;
            block_max = max(block_max, scores[i]);
        }
        block_max = max(block_max, simd_shuffle_xor(block_max, 1u));
        block_max = max(block_max, simd_shuffle_xor(block_max, 2u));
        const float new_max = max(row_max, block_max);
        // A row that has seen no visible key yet keeps max -inf; its alpha is
        // irrelevant (the output is zero) but must not be NaN.
        const float alpha = new_max == -INFINITY ? 1.0f : fast::exp(row_max - new_max);
        float block_sum = 0.0f;
        for (uint i = 0u; i < EPL; ++i) {
            const float prob = scores[i] == -INFINITY ? 0.0f : fast::exp(scores[i] - new_max);
            p_mem[r * BK + c0 + i] = half(prob);
            block_sum += prob;
        }
        block_sum += simd_shuffle_xor(block_sum, 1u);
        block_sum += simd_shuffle_xor(block_sum, 2u);
        row_sum = row_sum * alpha + block_sum;
        row_max = new_max;
        const bool rescale = !simd_all(alpha == 1.0f);
        if (rescale && (lane % 4u) == 0u) {
            d_mem[r * 8u + r] = alpha;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 pm[SB];
        for (uint b = 0u; b < SB; ++b) {
            simdgroup_load(pm[b], p_mem + 8u * b, BK);
        }
        if (rescale) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, d_mem, 8u);
            for (uint c = 0u; c < NC; ++c) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, dm, om[c]);
                om[c] = scaled;
            }
        }
        for (uint c = 0u; c < NC; ++c) {
            for (uint b = 0u; b < SB; ++b) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, v_tile + 8u * b * HD + c * 8u, HD);
                simdgroup_multiply_accumulate(om[c], pm[b], vb, om[c]);
            }
        }
    }

    if (use_sink != 0 && softmax_offset != nullptr) {
        const float sink = float(softmax_offset[qh]);
        const float new_max = max(row_max, sink);
        const float alpha = new_max == -INFINITY ? 1.0f : fast::exp(row_max - new_max);
        row_sum = row_sum * alpha + fast::exp(sink - new_max);
        row_max = new_max;
        const bool rescale = !simd_all(alpha == 1.0f);
        if (rescale && (lane % 4u) == 0u) {
            d_mem[r * 8u + r] = alpha;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, d_mem, 8u);
            for (uint c = 0u; c < NC; ++c) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, dm, om[c]);
                om[c] = scaled;
            }
        }
    }

    // Unstage the output SB chunks at a time; each lane divides its own row.
    const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
    device half* o_row = O + qi * p.oTokenStrideElements + qh * HD;
    for (uint c = 0u; c < NC; c += SB) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < SB; ++b) {
            simdgroup_store(om[c + b], s_mem + 8u * b, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (row_valid) {
            for (uint i = 0u; i < EPL; ++i) {
                o_row[c * 8u + c0 + i] = half(s_mem[r * BK + c0 + i] * inv_sum);
            }
        }
    }
}

// Wide-head variant (head dim 512, Gemma 4's full attention; DS = 4): each
// query head is split across DS simdgroups, each owning HD/DS dims of Q and of the
// output, so neither the query fragments nor the output accumulators spill.
// The partial Q.K^T blocks are summed through threadgroup memory; every
// simdgroup of a head then runs the same online softmax over the same sums,
// so they agree on P, the running max and the running sum without talking.
// Grid as the plain kernel; threads: 32 * DS * (numQHeads / numKVHeads).
constant constexpr uint kPrefillFlashSplitMaxHeads = 8;

template <uint HD, uint BK, uint DS>
[[max_total_threads_per_threadgroup(1024)]]
kernel void attention_prefill_causal_flash_sgmm_split(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    device const bfloat* softmax_offset [[buffer(5)]],
    constant uint& use_sink [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    constexpr uint PD = HD / DS;        // dims per simdgroup
    constexpr uint NC = PD / 8u;
    constexpr uint SB = BK / 8u;
    constexpr uint EPL = BK / 4u;
    threadgroup half k_tile[BK * HD];
    threadgroup half v_tile[BK * HD];
    threadgroup float s_part[kPrefillFlashSplitMaxHeads * DS][kPrefillFlashQ * BK];
    threadgroup half p_head[kPrefillFlashSplitMaxHeads][kPrefillFlashQ * BK];
    threadgroup float d_head[kPrefillFlashSplitMaxHeads][64];
    threadgroup half q_stage[kPrefillFlashSplitMaxHeads * DS][kPrefillFlashQ * 8];

    const uint tile_start = tg.x * kPrefillFlashQ;
    const uint kvh = tg.y;
    if (tile_start >= p.queryCount || kvh >= p.numKVHeads) return;
    const uint q_per_kv = p.numQHeads / p.numKVHeads;
    const uint nthreads = simdgroups * 32u;
    const uint head_local = sg / DS;
    const uint part = sg % DS;
    const uint qh = kvh * q_per_kv + head_local;
    const uint dim0 = part * PD;

    threadgroup half* p_mem = p_head[head_local];
    threadgroup float* d_mem = d_head[head_local];
    if (part == 0u) {
        d_mem[lane * 2u] = 0.0f;
        d_mem[lane * 2u + 1u] = 0.0f;
    }

    const uint r = lane / 4u;
    const uint c0 = (lane % 4u) * EPL;
    const uint qi = tile_start + r;
    const bool row_valid = qi < p.queryCount;
    const uint abs_q = p.startPosition + qi;
    uint row_first = 0u;
    if (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow) {
        row_first = abs_q + 1u - p.slidingWindow;
    }
    const uint row_end = row_valid ? min(p.kvValidCount, prefill_causal_end(p, abs_q)) : 0u;
    const uint last_q = min(tile_start + kPrefillFlashQ, p.queryCount) - 1u;
    const uint first_abs = p.startPosition + tile_start;
    uint key_begin = 0u;
    if (p.slidingWindow != 0u && first_abs + 1u > p.slidingWindow) {
        key_begin = first_abs + 1u - p.slidingWindow;
    }
    const uint key_end = min(p.kvValidCount, prefill_causal_end(p, p.startPosition + last_q));

    // This simdgroup's slice of Q, staged 8 columns at a time.
    simdgroup_half8x8 qm[NC];
    threadgroup half* qs = q_stage[sg];
    for (uint c = 0u; c < NC; ++c) {
        for (uint i = lane; i < kPrefillFlashQ * 8u; i += 32u) {
            const uint rr = i / 8u, cc = i % 8u;
            const uint qq = tile_start + rr;
            qs[i] = qq < p.queryCount
                ? Q[qq * p.qTokenStrideElements + qh * HD + dim0 + c * 8u + cc] : 0.0h;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(qm[c], qs, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 om[NC];
    for (uint c = 0u; c < NC; ++c) {
        om[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float row_max = -INFINITY;
    float row_sum = 0.0f;

    for (uint block = key_begin; block < key_end; block += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefill_flash_load_tile<HD, BK>(K, k_tile, block, key_end, kvh, tid, nthreads,
                                        p.kvBits, p.kvTokenStrideBytes, p.kvValueBytes, p);
        prefill_flash_load_tile<HD, BK>(V, v_tile, block, key_end, kvh, tid, nthreads,
                                        p.vBits, p.vTokenStrideBytes, p.vValueBytes, p);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Partial scores over this simdgroup's dims.
        simdgroup_float8x8 sm[SB];
        for (uint b = 0u; b < SB; ++b) {
            sm[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint c = 0u; c < NC; ++c) {
            for (uint b = 0u; b < SB; ++b) {
                simdgroup_half8x8 kb;
                simdgroup_load(kb, k_tile + 8u * b * HD + dim0 + c * 8u, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sm[b], qm[c], kb, sm[b]);
            }
        }
        for (uint b = 0u; b < SB; ++b) {
            simdgroup_store(sm[b], s_part[sg] + 8u * b, BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scores[EPL];
        float block_max = -INFINITY;
        for (uint i = 0u; i < EPL; ++i) {
            const uint key = block + c0 + i;
            const bool visible = key >= row_first && key < row_end;
            float sum = 0.0f;
            for (uint d = 0u; d < DS; ++d) {
                sum += s_part[head_local * DS + d][r * BK + c0 + i];
            }
            scores[i] = visible ? sum * p.scale : -INFINITY;
            block_max = max(block_max, scores[i]);
        }
        block_max = max(block_max, simd_shuffle_xor(block_max, 1u));
        block_max = max(block_max, simd_shuffle_xor(block_max, 2u));
        const float new_max = max(row_max, block_max);
        const float alpha = new_max == -INFINITY ? 1.0f : fast::exp(row_max - new_max);
        float block_sum = 0.0f;
        float probs[EPL];
        for (uint i = 0u; i < EPL; ++i) {
            probs[i] = scores[i] == -INFINITY ? 0.0f : fast::exp(scores[i] - new_max);
            block_sum += probs[i];
        }
        block_sum += simd_shuffle_xor(block_sum, 1u);
        block_sum += simd_shuffle_xor(block_sum, 2u);
        row_sum = row_sum * alpha + block_sum;
        row_max = new_max;
        const bool rescale = !simd_all(alpha == 1.0f);
        // One simdgroup per head writes the shared P and diagonal; the
        // others computed the same values and only read them.
        if (part == 0u) {
            for (uint i = 0u; i < EPL; ++i) {
                p_mem[r * BK + c0 + i] = half(probs[i]);
            }
            if (rescale && (lane % 4u) == 0u) {
                d_mem[r * 8u + r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 pm[SB];
        for (uint b = 0u; b < SB; ++b) {
            simdgroup_load(pm[b], p_mem + 8u * b, BK);
        }
        if (rescale) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, d_mem, 8u);
            for (uint c = 0u; c < NC; ++c) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, dm, om[c]);
                om[c] = scaled;
            }
        }
        for (uint c = 0u; c < NC; ++c) {
            for (uint b = 0u; b < SB; ++b) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, v_tile + 8u * b * HD + dim0 + c * 8u, HD);
                simdgroup_multiply_accumulate(om[c], pm[b], vb, om[c]);
            }
        }
        // P and the diagonal are rewritten only after the next block's two
        // barriers, by which point every simdgroup has loaded them.
    }

    if (use_sink != 0 && softmax_offset != nullptr) {
        const uint h = sg / DS;
        const float sink = float(softmax_offset[qh]);
        const float new_max = max(row_max, sink);
        const float alpha = new_max == -INFINITY ? 1.0f : fast::exp(row_max - new_max);
        row_sum = row_sum * alpha + fast::exp(sink - new_max);
        row_max = new_max;
        const bool rescale = !simd_all(alpha == 1.0f);
        if (rescale && (lane % 4u) == 0u) {
            d_head[h][r * 8u + r] = alpha;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, d_head[h], 8u);
            for (uint c = 0u; c < NC; ++c) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, dm, om[c]);
                om[c] = scaled;
            }
        }
    }

    // Unstage this simdgroup's dims one 8-column chunk at a time.
    const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
    device half* o_row = O + qi * p.oTokenStrideElements + qh * HD + dim0;
    threadgroup float* stage = s_part[sg];
    const uint oc = (lane % 4u) * 2u;
    for (uint c = 0u; c < NC; ++c) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(om[c], stage, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (row_valid) {
            o_row[c * 8u + oc] = half(stage[r * 8u + oc] * inv_sum);
            o_row[c * 8u + oc + 1u] = half(stage[r * 8u + oc + 1u] * inv_sum);
        }
    }
}

typedef decltype(attention_prefill_causal_flash_sgmm_split<512, 8, 4>) prefill_flash_split4_t;
template [[host_name("attention_prefill_causal_flash_sgmm_512_split4")]]
kernel prefill_flash_split4_t attention_prefill_causal_flash_sgmm_split<512, 8, 4>;

typedef decltype(attention_prefill_causal_flash_sgmm<256, 16>) prefill_flash_sgmm_t;
template [[host_name("attention_prefill_causal_flash_sgmm_256")]]
kernel prefill_flash_sgmm_t attention_prefill_causal_flash_sgmm<256, 16>;
template [[host_name("attention_prefill_causal_flash_sgmm_128")]]
kernel prefill_flash_sgmm_t attention_prefill_causal_flash_sgmm<128, 16>;
template [[host_name("attention_prefill_causal_flash_sgmm_512")]]
kernel prefill_flash_sgmm_t attention_prefill_causal_flash_sgmm<512, 8>;
typedef decltype(attention_prefill_causal_flash_sgmm<256, 16, 2>) prefill_flash_sgmm_sg2_t;
template [[host_name("attention_prefill_causal_flash_sgmm_256_sg2")]]
kernel prefill_flash_sgmm_sg2_t attention_prefill_causal_flash_sgmm<256, 16, 2>;


#if defined(__HAVE_TENSOR__)

constant constexpr int kPrefillTensorOpsOutputs = 8;
constant constexpr int kPrefillTensorOpsKeys = 64;
constant constexpr int kPrefillTensorOpsHeadDim = 512;

static inline void attention_prefill_full_tensorops_2d_validity_v2_impl(
    device const half* Q,
    device half* K,
    device half* V,
    device half* O,
    constant PrefillAttentionParams& p,
    uint3 tg,
    uint lid,
    uint threads,
    threadgroup half* query_tile,
    threadgroup float* score_tile,
    threadgroup float* weight_tile,
    threadgroup float* row_max,
    threadgroup float* row_sum,
    threadgroup float* row_old_scale
) {
    constexpr auto qk_desc = matmul2d_descriptor(
        kPrefillTensorOpsOutputs,
        kPrefillTensorOpsKeys,
        kPrefillTensorOpsHeadDim,
        false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(
        kPrefillTensorOpsOutputs,
        kPrefillTensorOpsHeadDim,
        kPrefillTensorOpsKeys,
        false, false, false);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    using device_half_tensor =
        tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor =
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_float_tensor =
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

    const uint query_start = tg.x;
    const uint qh_start = tg.y * uint(kPrefillTensorOpsOutputs);
    const uint valid_query_rows =
        min(1u, p.queryCount - min(query_start, p.queryCount));
    const uint q_per_kv = p.numQHeads / p.numKVHeads;
    const uint kvh = qh_start / q_per_kv;

    for (uint linear = lid;
         linear < uint(kPrefillTensorOpsOutputs * kPrefillTensorOpsHeadDim);
         linear += threads) {
        const uint output_row =
            linear / uint(kPrefillTensorOpsHeadDim);
        const uint d = linear % uint(kPrefillTensorOpsHeadDim);
        if (valid_query_rows != 0u) {
            query_tile[linear] = Q[
                query_start * p.qTokenStrideElements
                + (qh_start + output_row) * p.headDim
                + d];
        } else {
            query_tile[linear] = half(0.0f);
        }
    }
    if (lid < uint(kPrefillTensorOpsOutputs)) {
        row_max[lid] = -INFINITY;
        row_sum[lid] = 0.0f;
        row_old_scale[lid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup_half_tensor query_tensor(
        query_tile,
        dextents<int32_t, 2>(
            kPrefillTensorOpsHeadDim,
            kPrefillTensorOpsOutputs),
        array<int32_t, 2>({1, kPrefillTensorOpsHeadDim}));
    threadgroup_float_tensor weight_tensor(
        weight_tile,
        dextents<int32_t, 2>(
            kPrefillTensorOpsKeys,
            kPrefillTensorOpsOutputs),
        array<int32_t, 2>({1, kPrefillTensorOpsKeys}));
    device_half_tensor key_tensor(
        K + kvh * p.headDim,
        dextents<int32_t, 2>(
            int32_t(p.headDim),
            int32_t(p.kvValidCount)),
        array<int32_t, 2>({1, int32_t(p.kvTokenStrideElements)}));
    device_half_tensor value_tensor(
        V + kvh * p.headDim,
        dextents<int32_t, 2>(
            int32_t(p.headDim),
            int32_t(p.kvValidCount)),
        array<int32_t, 2>({1, int32_t(p.kvTokenStrideElements)}));

    auto query_slice = query_tensor.slice(0, 0);
    auto first_value_slice = value_tensor.slice(0, 0);
    auto output_accumulator =
        pv_op.get_destination_cooperative_tensor<
            decltype(weight_tensor), decltype(first_value_slice), float>();
    #pragma clang loop unroll(full)
    for (int element = 0;
         element < output_accumulator.get_capacity();
         ++element) {
        if (output_accumulator.is_valid_element(element)) {
            output_accumulator[element] = 0.0f;
        }
    }

    // This full-attention kernel starts at key zero and ignores slidingWindow.
    // The Swift selector must dispatch it only when every prior key is visible.
    const uint last =
        min(p.kvValidCount, p.startPosition + query_start + valid_query_rows);
    for (uint key_start = 0u;
         key_start < last;
         key_start += uint(kPrefillTensorOpsKeys)) {
        auto key_slice = key_tensor.slice(0, int32_t(key_start));
        auto score_product =
            qk_op.get_destination_cooperative_tensor<
                decltype(query_slice), decltype(key_slice), float>();
        #pragma clang loop unroll(full)
        for (int element = 0;
             element < score_product.get_capacity();
             ++element) {
            if (score_product.is_valid_element(element)) {
                score_product[element] = 0.0f;
            }
        }
        qk_op.run(query_slice, key_slice, score_product);

        #pragma clang loop unroll(full)
        for (int element = 0;
             element < score_product.get_capacity();
             ++element) {
            if (!score_product.is_valid_element(element)) continue;
            const auto position =
                score_product.get_multidimensional_index(element);
            const uint key_column = uint(position[0]);
            const uint output_row = uint(position[1]);
            score_tile[
                output_row * uint(kPrefillTensorOpsKeys) + key_column] =
                score_product[element] * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < uint(kPrefillTensorOpsOutputs)) {
            const uint output_row = lid;
            const uint causal_last = valid_query_rows != 0u
                ? min(p.kvValidCount, p.startPosition + query_start + 1u)
                : 0u;
            const uint visible =
                causal_last > key_start
                    ? min(uint(kPrefillTensorOpsKeys), causal_last - key_start)
                    : 0u;

            float tile_max = -INFINITY;
            for (uint key = 0u; key < visible; ++key) {
                tile_max = max(
                    tile_max,
                    score_tile[
                        output_row * uint(kPrefillTensorOpsKeys) + key]);
            }
            const float next_max = max(row_max[output_row], tile_max);
            const float old_scale = row_sum[output_row] > 0.0f
                ? fast::exp(row_max[output_row] - next_max)
                : 0.0f;
            float tile_sum = 0.0f;
            for (uint key = 0u;
                 key < uint(kPrefillTensorOpsKeys);
                 ++key) {
                const float weight = key < visible
                    ? fast::exp(
                        score_tile[
                            output_row * uint(kPrefillTensorOpsKeys) + key]
                        - next_max)
                    : 0.0f;
                weight_tile[
                    output_row * uint(kPrefillTensorOpsKeys) + key] = weight;
                tile_sum += weight;
            }
            row_old_scale[output_row] = old_scale;
            row_sum[output_row] =
                row_sum[output_row] * old_scale + tile_sum;
            row_max[output_row] = next_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto value_slice = value_tensor.slice(0, int32_t(key_start));
        auto output_product =
            pv_op.get_destination_cooperative_tensor<
                decltype(weight_tensor), decltype(value_slice), float>();
        #pragma clang loop unroll(full)
        for (int element = 0;
             element < output_product.get_capacity();
             ++element) {
            if (output_product.is_valid_element(element)) {
                output_product[element] = 0.0f;
            }
        }
        pv_op.run(weight_tensor, value_slice, output_product);
        #pragma clang loop unroll(full)
        for (int element = 0;
             element < output_accumulator.get_capacity();
             ++element) {
            if (!output_accumulator.is_valid_element(element)
                || !output_product.is_valid_element(element)) {
                continue;
            }
            const auto position =
                output_accumulator.get_multidimensional_index(element);
            const uint output_row = uint(position[1]);
            output_accumulator[element] =
                fma(
                    1.0f,
                    output_product[element],
                    output_accumulator[element] * row_old_scale[output_row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int element = 0;
         element < output_accumulator.get_capacity();
         ++element) {
        if (!output_accumulator.is_valid_element(element)) continue;
        const auto position =
            output_accumulator.get_multidimensional_index(element);
        const uint d = uint(position[0]);
        const uint output_row = uint(position[1]);
        if (valid_query_rows != 0u) {
            const float denominator = row_sum[output_row];
            O[
                query_start * p.oTokenStrideElements
                + (qh_start + output_row) * p.headDim
                + d] = denominator > 0.0f
                    ? half(output_accumulator[element] / denominator)
                    : half(0.0f);
        }
    }
}

kernel void attention_prefill_full_tensorops_2d_validity_v2(
    device const half* Q [[buffer(0)]],
    device half* K [[buffer(1)]],
    device half* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint3 threads3 [[threads_per_threadgroup]]
) {
    threadgroup half query_tile[
        kPrefillTensorOpsOutputs * kPrefillTensorOpsHeadDim];
    threadgroup float score_tile[
        kPrefillTensorOpsOutputs * kPrefillTensorOpsKeys];
    threadgroup float weight_tile[
        kPrefillTensorOpsOutputs * kPrefillTensorOpsKeys];
    threadgroup float row_max[kPrefillTensorOpsOutputs];
    threadgroup float row_sum[kPrefillTensorOpsOutputs];
    threadgroup float row_old_scale[kPrefillTensorOpsOutputs];
    attention_prefill_full_tensorops_2d_validity_v2_impl(
        Q, K, V, O, p, tg, lid, threads3.x,
        query_tile, score_tile, weight_tile,
        row_max, row_sum, row_old_scale);
}

#endif


// Gemma 4 sandwich-norm prefill epilogues (ArchConfig.ffnSandwichNorms),
// ported from TurboFieldfare: the per-row forms of fused_post_attn_setup and
// fused_layer_tail. One threadgroup per chunk row.
constant constexpr uint kPrefillPostMaxD = 4096;

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_post_attn_setup_block(
    device       half*   hidden                [[buffer(0)]],
    device const half*   attn                  [[buffer(1)]],
    device       half*   dense_x               [[buffer(2)]],
    device       half*   routed_x              [[buffer(3)]],
    device       half*   router_x              [[buffer(4)]],
    device const bfloat* w_post_attn           [[buffer(5)]],
    device const bfloat* w_pre_ffn             [[buffer(6)]],
    device const bfloat* w_pre_ffn2            [[buffer(7)]],
    constant uint&       T                     [[buffer(8)]],
    constant uint&       D                     [[buffer(9)]],
    constant uint&       hidden_stride_elems   [[buffer(10)]],
    constant uint&       attn_stride_elems     [[buffer(11)]],
    constant uint&       dense_stride_elems    [[buffer(12)]],
    constant uint&       routed_stride_elems   [[buffer(13)]],
    constant uint&       router_stride_elems   [[buffer(14)]],
    constant float&      rms_eps               [[buffer(15)]],
    uint                 row                   [[threadgroup_position_in_grid]],
    uint                 lid                   [[thread_position_in_threadgroup]],
    uint                 lsize                 [[threads_per_threadgroup]],
    uint                 lane                  [[thread_index_in_simdgroup]],
    uint                 sg                    [[simdgroup_index_in_threadgroup]],
    uint                 sgs                   [[simdgroups_per_threadgroup]]
) {
    if (row >= T || D > kPrefillPostMaxD) return;

    threadgroup half attn_norm_tg[kPrefillPostMaxD];
    threadgroup half hidden_tg[kPrefillPostMaxD];
    threadgroup float partial[kPrefillRmsMaxSimdGroups];

    device half* hidden_row = hidden + row * hidden_stride_elems;
    device const half* attn_row = attn + row * attn_stride_elems;
    device half* dense_row = dense_x + row * dense_stride_elems;
    device half* routed_row = routed_x + row * routed_stride_elems;
    device half* router_row = router_x + row * router_stride_elems;

    const float attn_inv = prefill_rms_block_inv(attn_row, D, rms_eps,
                                                 lid, lsize, lane, sg, sgs,
                                                 partial);
    for (uint i = lid; i < D; i += lsize) {
        attn_norm_tg[i] = half(float(attn_row[i]) * attn_inv * float(w_post_attn[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        half h = half(float(hidden_row[i]) + float(attn_norm_tg[i]));
        hidden_tg[i] = h;
        hidden_row[i] = h;
        float hf = float(h);
        acc = fma(hf, hf, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        partial[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float sum = (lane < sgs) ? partial[lane] : 0.0f;
        sum = simd_sum(sum);
        if (lane == 0) {
            partial[0] = rsqrt(sum / float(D) + rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float hidden_inv = partial[0];
    for (uint i = lid; i < D; i += lsize) {
        const float h = float(hidden_tg[i]) * hidden_inv;
        dense_row[i] = half(h * float(w_pre_ffn[i]));
        routed_row[i] = half(h * float(w_pre_ffn2[i]));
        router_row[i] = half(h);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_layer_tail_block(
    device const half*   h2                    [[buffer(0)]],
    device const half*   h1                    [[buffer(1)]],
    device       half*   hidden                [[buffer(2)]],
    device const bfloat* w_postffn2            [[buffer(3)]],
    device const bfloat* w_postffn             [[buffer(4)]],
    constant uint&       T                     [[buffer(5)]],
    constant uint&       D                     [[buffer(6)]],
    constant uint&       h2_stride_elems       [[buffer(7)]],
    constant uint&       h1_stride_elems       [[buffer(8)]],
    constant uint&       hidden_stride_elems   [[buffer(9)]],
    constant float&      rms_eps               [[buffer(10)]],
    constant float&      layer_scalar          [[buffer(11)]],
    uint                 row                   [[threadgroup_position_in_grid]],
    uint                 lid                   [[thread_position_in_threadgroup]],
    uint                 lsize                 [[threads_per_threadgroup]],
    uint                 lane                  [[thread_index_in_simdgroup]],
    uint                 sg                    [[simdgroup_index_in_threadgroup]],
    uint                 sgs                   [[simdgroups_per_threadgroup]]
) {
    if (row >= T || D > kPrefillPostMaxD) return;

    threadgroup half tmp_tg[kPrefillPostMaxD];
    threadgroup half h12_tg[kPrefillPostMaxD];
    threadgroup float partial[kPrefillRmsMaxSimdGroups];

    device const half* h2_row = h2 + row * h2_stride_elems;
    device const half* h1_row = h1 + row * h1_stride_elems;
    device half* hidden_row = hidden + row * hidden_stride_elems;

    const float inv_h2 = prefill_rms_block_inv(h2_row, D, rms_eps,
                                               lid, lsize, lane, sg, sgs,
                                               partial);
    for (uint i = lid; i < D; i += lsize) {
        tmp_tg[i] = half(float(h2_row[i]) * inv_h2 * float(w_postffn2[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < D; i += lsize) {
        h12_tg[i] = h1_row[i] + tmp_tg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        float v = float(h12_tg[i]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        partial[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float sum = (lane < sgs) ? partial[lane] : 0.0f;
        sum = simd_sum(sum);
        if (lane == 0) {
            partial[0] = rsqrt(sum / float(D) + rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_h12 = partial[0];
    for (uint i = lid; i < D; i += lsize) {
        tmp_tg[i] = half(float(h12_tg[i]) * inv_h12 * float(w_postffn[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < D; i += lsize) {
        hidden_row[i] = hidden_row[i] + tmp_tg[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    const half h_scale = half(layer_scalar);
    for (uint i = lid; i < D; i += lsize) {
        hidden_row[i] = hidden_row[i] * h_scale;
    }
}
