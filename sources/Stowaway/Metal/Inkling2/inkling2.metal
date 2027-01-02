#include <metal_stdlib>
using namespace metal;

// K/V cache storage for the attention kernels. A row is one token across the
// 8 KV heads x 128 = 1,024 values. 16-bit (the default, and what every
// pipeline built without the constant reads): 1,024 halfs. 8-bit:
// KVCacheManager's affine layout with groups of 64 -- 1,024 uint8 values,
// then 16 half scales and 16 half biases, 1,088 bytes a row.
// K and V widths are independent function constants so asymmetric K16/V8
// keeps un-normed keys in FP16 while quantizing values to 8-bit.
constant uint FC_INKLING_K_BITS [[function_constant(130)]];
constant uint FC_INKLING_V_BITS [[function_constant(131)]];
constant constexpr uint kInklingKVRowElements = 1024u;
constant constexpr uint kInklingKVGroup = 64u;
constant constexpr uint kInklingKVGroups = kInklingKVRowElements / kInklingKVGroup;
constant constexpr uint kInklingKVRowBytes8 = kInklingKVRowElements + kInklingKVGroups * 4u;

static inline bool inkling2_k_is_8bit() {
    return is_function_constant_defined(FC_INKLING_K_BITS) && FC_INKLING_K_BITS == 8u;
}

static inline bool inkling2_v_is_8bit() {
    return is_function_constant_defined(FC_INKLING_V_BITS) && FC_INKLING_V_BITS == 8u;
}

// Value `elem` (0..<1024) of physical row `phys`, as attn_load_kv dequantizes.
static inline float inkling2_kv_load_bits(device const uchar* cache, uint phys, uint elem, bool is_8bit) {
    if (is_8bit) {
        device const uchar* row = cache + phys * kInklingKVRowBytes8;
        device const half* scales = reinterpret_cast<device const half*>(row + kInklingKVRowElements);
        const uint group = elem / kInklingKVGroup;
        return float(row[elem]) * float(scales[group]) + float(scales[kInklingKVGroups + group]);
    }
    return float(reinterpret_cast<device const half*>(cache)[phys * kInklingKVRowElements + elem]);
}

static inline float inkling2_k_load(device const uchar* cache, uint phys, uint elem) {
    return inkling2_kv_load_bits(cache, phys, elem, inkling2_k_is_8bit());
}

static inline float inkling2_v_load(device const uchar* cache, uint phys, uint elem) {
    return inkling2_kv_load_bits(cache, phys, elem, inkling2_v_is_8bit());
}

// AttnRes (block attention residual) single-token decode kernel.
// Each threadgroup handles one query vector in `queries`.
// Candidates are `num_blocks` completed block vectors plus the running `cur` vector (total K = num_blocks + 1 <= 8).
// All candidate vectors are normalized with RMSNorm (eps=1e-6).
// Scores are dot(norm_candidate_k, query_q) / sqrt(D).
// Softmax is computed across K.
// Output for query_q is sum_k (alpha_k * norm_candidate_k).
kernel void inkling2_attn_res_decode(
    device const half*   cur        [[buffer(0)]],
    device const half*   blocks     [[buffer(1)]],
    device const bfloat* queries    [[buffer(2)]],
    device half*         out        [[buffer(3)]],
    constant uint&       num_blocks [[buffer(4)]],
    constant uint&       D          [[buffer(5)]],
    uint qid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint kMaxCandidates = 8;
    const uint K = num_blocks + 1u;
    if (K > kMaxCandidates) return;

    threadgroup float tg_r[kMaxCandidates];
    threadgroup float tg_score[kMaxCandidates];
    threadgroup float tg_alpha[kMaxCandidates];
    threadgroup float tg_scratch[8];

    device const bfloat* q_vec = queries + qid * D;

    // Step 1 & 2: for each candidate, compute RMSNorm scale and dot product with query
    for (uint k = 0; k < K; ++k) {
        device const half* cand = (k < num_blocks) ? (blocks + k * D) : cur;

        float sum_sq = 0.0f;
        for (uint i = lid; i < D; i += 256u) {
            float v = float(cand[i]);
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0) {
            tg_scratch[sg] = sum_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0) {
            float total_sq = 0.0f;
            for (uint s = 0; s < 8u; ++s) {
                total_sq += tg_scratch[s];
            }
            tg_r[k] = rsqrt(total_sq / float(D) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float r_scale = tg_r[k];
        float dot_acc = 0.0f;
        for (uint i = lid; i < D; i += 256u) {
            float cand_normed = float(cand[i]) * r_scale;
            dot_acc = fma(cand_normed, float(q_vec[i]), dot_acc);
        }
        dot_acc = simd_sum(dot_acc);
        if (lane == 0) {
            tg_scratch[sg] = dot_acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0) {
            float total_dot = 0.0f;
            for (uint s = 0; s < 8u; ++s) {
                total_dot += tg_scratch[s];
            }
            tg_score[k] = total_dot * rsqrt(float(D));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 3: Softmax across the K candidates
    if (lid == 0) {
        float max_s = tg_score[0];
        for (uint k = 1; k < K; ++k) {
            max_s = max(max_s, tg_score[k]);
        }
        float sum_exp = 0.0f;
        for (uint k = 0; k < K; ++k) {
            float e = exp(tg_score[k] - max_s);
            tg_alpha[k] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;
        for (uint k = 0; k < K; ++k) {
            tg_alpha[k] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: Weighted sum of normalized candidate vectors
    device half* out_vec = out + qid * D;
    for (uint i = lid; i < D; i += 256u) {
        float out_val = 0.0f;
        for (uint k = 0; k < K; ++k) {
            device const half* cand = (k < num_blocks) ? (blocks + k * D) : cur;
            float cand_normed = float(cand[i]) * tg_r[k];
            out_val = fma(cand_normed, tg_alpha[k], out_val);
        }
        out_vec[i] = half(out_val);
    }
}

// Controller preparation: RMSNorm cur and RMSNorm message into gate_in [2 * D]
kernel void inkling2_controller_prep(
    device const half* cur     [[buffer(0)]],
    device const half* message [[buffer(1)]],
    device half*       gate_in [[buffer(2)]],
    constant uint&     D       [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_r[2];
    threadgroup float tg_scratch[8];

    // Compute RMS of cur
    float sum_cur = 0.0f;
    for (uint i = lid; i < D; i += 256u) {
        float v = float(cur[i]);
        sum_cur = fma(v, v, sum_cur);
    }
    sum_cur = simd_sum(sum_cur);
    if (lane == 0) tg_scratch[sg] = sum_cur;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += tg_scratch[s];
        tg_r[0] = rsqrt(total / float(D) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute RMS of message
    float sum_msg = 0.0f;
    for (uint i = lid; i < D; i += 256u) {
        float v = float(message[i]);
        sum_msg = fma(v, v, sum_msg);
    }
    sum_msg = simd_sum(sum_msg);
    if (lane == 0) tg_scratch[sg] = sum_msg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += tg_scratch[s];
        tg_r[1] = rsqrt(total / float(D) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float r_cur = tg_r[0];
    float r_msg = tg_r[1];
    for (uint i = lid; i < D; i += 256u) {
        gate_in[i]     = half(float(cur[i]) * r_cur);
        gate_in[D + i] = half(float(message[i]) * r_msg);
    }
}

// Controller prep + down projection in one dispatch:
// gate_out [64] = down [64, 2*D] @ [RMSNorm(cur), RMSNorm(message)].
// Bit-identical to inkling2_controller_prep followed by bf16_gemv_simd
// (m = 64, n = 2*D): every threadgroup recomputes the two RMS factors with
// prep's exact 256-thread reduction, rounds each normalised input to half as
// prep stored it, and accumulates its rows in bf16_gemv_simd's order (one
// simdgroup per row, two adjacent columns per lane, 64 columns a step).
// Dispatch: 8 threadgroups of 256 threads (8 rows each).
kernel void inkling2_controller_down_fused(
    device const half*   cur      [[buffer(0)]],
    device const half*   message  [[buffer(1)]],
    device const bfloat* weights  [[buffer(2)]],
    device half*         gate_out [[buffer(3)]],
    constant uint&       D        [[buffer(4)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_r[2];
    threadgroup float tg_scratch[8];

    // RMS of cur and of message, exactly as inkling2_controller_prep.
    float sum_cur = 0.0f;
    for (uint i = lid; i < D; i += 256u) {
        float v = float(cur[i]);
        sum_cur = fma(v, v, sum_cur);
    }
    sum_cur = simd_sum(sum_cur);
    if (lane == 0) tg_scratch[sg] = sum_cur;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += tg_scratch[s];
        tg_r[0] = rsqrt(total / float(D) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_msg = 0.0f;
    for (uint i = lid; i < D; i += 256u) {
        float v = float(message[i]);
        sum_msg = fma(v, v, sum_msg);
    }
    sum_msg = simd_sum(sum_msg);
    if (lane == 0) tg_scratch[sg] = sum_msg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += tg_scratch[s];
        tg_r[1] = rsqrt(total / float(D) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r_cur = tg_r[0];
    const float r_msg = tg_r[1];

    // The down projection, exactly as bf16_gemv_simd over gate_in.
    const uint row = tg_idx * 8u + sg;
    if (row >= 64u) return;
    const uint columns = 2u * D;
    device const bfloat* row_weights = weights + row * columns;
    float accumulator = 0.0f;
    for (uint base = 0; base < columns; base += 64u) {
        const uint first = base + lane * 2u;
        const uint second = first + 1u;
        const half x0 = first < D ? half(float(cur[first]) * r_cur)
                                  : half(float(message[first - D]) * r_msg);
        const half x1 = second < D ? half(float(cur[second]) * r_cur)
                                   : half(float(message[second - D]) * r_msg);
        accumulator = fma(float(row_weights[first]), float(x0), accumulator);
        accumulator = fma(float(row_weights[second]), float(x1), accumulator);
    }
    accumulator = simd_sum(accumulator);
    if (lane == 0u) gate_out[row] = half(accumulator);
}

// Controller gain, forget and blend in one dispatch, in place on cur:
// cur = (1 - tanh(forget)) * cur + tanh(gain) * message, gain = gainW [D, 64]
// @ gate, forget = forgetW [D, 64] @ gate. Bit-identical to two
// bf16_gemv_simd calls (m = D, n = 64) and inkling2_controller_blend: each
// projection is reduced in bf16_gemv_simd's order and rounded to half before
// the tanh, as the separate kernels pass it through memory.
// Dispatch: ceil(D / 8) threadgroups of 256 threads (one simdgroup per row).
kernel void inkling2_controller_gain_forget_blend(
    device half*         cur      [[buffer(0)]],
    device const half*   message  [[buffer(1)]],
    device const bfloat* gain_w   [[buffer(2)]],
    device const bfloat* forget_w [[buffer(3)]],
    device const half*   gate     [[buffer(4)]],
    constant uint&       D        [[buffer(5)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint row = tg_idx * 8u + sg;
    if (row >= D) return;
    const uint first = lane * 2u;
    device const bfloat* gw = gain_w + row * 64u;
    device const bfloat* fw = forget_w + row * 64u;
    float g = 0.0f;
    g = fma(float(gw[first]), float(gate[first]), g);
    g = fma(float(gw[first + 1u]), float(gate[first + 1u]), g);
    float f = 0.0f;
    f = fma(float(fw[first]), float(gate[first]), f);
    f = fma(float(fw[first + 1u]), float(gate[first + 1u]), f);
    g = simd_sum(g);
    f = simd_sum(f);
    if (lane == 0u) {
        const float gt = tanh(float(half(g)));
        const float ft = tanh(float(half(f)));
        const float c = float(cur[row]);
        const float m = float(message[row]);
        // Spelled as the compiler contracts inkling2_controller_blend's
        // `(1 - f) * c + g * m`; the plain expression contracted the other
        // way here and moved 1 value in 2,304 by one half ulp.
        cur[row] = half(fma(1.0f - ft, c, gt * m));
    }
}

// Precompute RMS factors for 3 attention-side controllers (sliding: 4 TGs for
// cur[0] + msg[0..2]; full: 6 TGs for cur[0..2] + msg[0..2]) or 1 MLP
// controller (2 TGs for cur[0] + msg[0]). Exact 256-thread reduction of
// `inkling2_controller_prep`.
kernel void inkling2_controller_rms_prep(
    device const half* cur     [[buffer(0)]],
    device const half* message [[buffer(1)]],
    device float*      r_out   [[buffer(2)]],
    constant uint&     D       [[buffer(3)]],
    constant uint&     mode    [[buffer(4)]], // 0 = 1-role, 1 = 3-role sliding, 2 = 3-role full
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_scratch[8];
    device const half* src;
    uint out_slot;
    if (mode == 0u) {
        src = (tg_idx == 0u) ? cur : message;
        out_slot = tg_idx;
    } else if (mode == 1u) {
        if (tg_idx == 0u) {
            src = cur;
            out_slot = 0u;
        } else {
            src = message + (tg_idx - 1u) * D;
            out_slot = 2u + tg_idx; // slots 3, 4, 5
        }
    } else {
        if (tg_idx < 3u) {
            src = cur + tg_idx * D;
            out_slot = tg_idx;
        } else {
            src = message + (tg_idx - 3u) * D;
            out_slot = tg_idx;
        }
    }
    float sum = 0.0f;
    for (uint i = lid; i < D; i += 256u) {
        float v = float(src[i]);
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) tg_scratch[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) total += tg_scratch[s];
        r_out[out_slot] = rsqrt(total / float(D) + 1e-6f);
    }
}

// High-occupancy batched 3-role controller down projection: 2 rows per TG
// (64 threads/TG), 96 TGs total across roles (0=attn, 1=k, 2=v). Bit-identical
// to three `inkling2_controller_down_fused` dispatches when D % 64 == 0.
kernel void inkling2_controller_down_batch3(
    device const half*   cur      [[buffer(0)]],
    device const half*   message  [[buffer(1)]],
    device const bfloat* down0    [[buffer(2)]],
    device const bfloat* down1    [[buffer(3)]],
    device const bfloat* down2    [[buffer(4)]],
    device const float*  r_vals   [[buffer(5)]],
    device half*         gate_all [[buffer(6)]],
    constant uint&       D        [[buffer(7)]],
    constant uint&       is_full  [[buffer(8)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint role = tg_idx / 32u;
    const uint row = (tg_idx % 32u) * 2u + sg;
    if (role >= 3u || row >= 64u) return;
    device const bfloat* down_w = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
    device const half* cur_ptr = (is_full != 0u) ? (cur + role * D) : cur;
    device const half* msg_ptr = message + role * D;
    const float r_cur = r_vals[(is_full != 0u) ? role : 0u];
    const float r_msg = r_vals[3u + role];

    device const bfloat* rw_cur = down_w + row * (2u * D);
    device const bfloat* rw_msg = rw_cur + D;
    float acc = 0.0f;
    for (uint base = 0u; base < D; base += 64u) {
        const uint first = base + lane * 2u;
        const half2 c2 = *((device const half2*)(cur_ptr + first));
        acc = fma(float(rw_cur[first]), float(half(float(c2.x) * r_cur)), acc);
        acc = fma(float(rw_cur[first + 1u]), float(half(float(c2.y) * r_cur)), acc);
    }
    for (uint base = 0u; base < D; base += 64u) {
        const uint first = base + lane * 2u;
        const half2 m2 = *((device const half2*)(msg_ptr + first));
        acc = fma(float(rw_msg[first]), float(half(float(m2.x) * r_msg)), acc);
        acc = fma(float(rw_msg[first + 1u]), float(half(float(m2.y) * r_msg)), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) gate_all[role * 64u + row] = half(acc);
}

// High-occupancy single-role controller down projection (32 TGs of 64 threads).
kernel void inkling2_controller_down_fast(
    device const half*   cur      [[buffer(0)]],
    device const half*   message  [[buffer(1)]],
    device const bfloat* down_w   [[buffer(2)]],
    device const float*  r_vals   [[buffer(3)]],
    device half*         gate_out [[buffer(4)]],
    constant uint&       D        [[buffer(5)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint row = tg_idx * 2u + sg;
    if (row >= 64u) return;
    const float r_cur = r_vals[0];
    const float r_msg = r_vals[1];
    device const bfloat* rw_cur = down_w + row * (2u * D);
    device const bfloat* rw_msg = rw_cur + D;
    float acc = 0.0f;
    for (uint base = 0u; base < D; base += 64u) {
        const uint first = base + lane * 2u;
        const half2 c2 = *((device const half2*)(cur + first));
        acc = fma(float(rw_cur[first]), float(half(float(c2.x) * r_cur)), acc);
        acc = fma(float(rw_cur[first + 1u]), float(half(float(c2.y) * r_cur)), acc);
    }
    for (uint base = 0u; base < D; base += 64u) {
        const uint first = base + lane * 2u;
        const half2 m2 = *((device const half2*)(message + first));
        acc = fma(float(rw_msg[first]), float(half(float(m2.x) * r_msg)), acc);
        acc = fma(float(rw_msg[first + 1u]), float(half(float(m2.y) * r_msg)), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) gate_out[row] = half(acc);
}

// Batched 3-role gain + forget + blend writing directly into qIn / kIn / vIn
// (zero blitCopy on sliding layers, bit-identical to three
// `inkling2_controller_gain_forget_blend` calls).
kernel void inkling2_controller_gfb_batch3(
    device const half*   cur      [[buffer(0)]],
    device const half*   message  [[buffer(1)]],
    device const bfloat* gain0    [[buffer(2)]],
    device const bfloat* gain1    [[buffer(3)]],
    device const bfloat* gain2    [[buffer(4)]],
    device const bfloat* forget0  [[buffer(5)]],
    device const bfloat* forget1  [[buffer(6)]],
    device const bfloat* forget2  [[buffer(7)]],
    device const half*   gate_all [[buffer(8)]],
    device half*         out0     [[buffer(9)]],
    device half*         out1     [[buffer(10)]],
    device half*         out2     [[buffer(11)]],
    constant uint&       D        [[buffer(12)]],
    constant uint&       is_full  [[buffer(13)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg      [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    const uint row = tg_pos.x * 8u + sg;
    const uint role = tg_pos.y;
    if (row >= D || role >= 3u) return;
    device const bfloat* gain_w = (role == 0u) ? gain0 : ((role == 1u) ? gain1 : gain2);
    device const bfloat* forget_w = (role == 0u) ? forget0 : ((role == 1u) ? forget1 : forget2);
    device const half* gate = gate_all + role * 64u;
    device const half* cur_ptr = (is_full != 0u) ? (cur + role * D) : cur;
    device const half* msg_ptr = message + role * D;
    device half* out_ptr = (role == 0u) ? out0 : ((role == 1u) ? out1 : out2);
    const uint first = lane * 2u;
    device const bfloat* gw = gain_w + row * 64u;
    device const bfloat* fw = forget_w + row * 64u;
    float g = 0.0f;
    g = fma(float(gw[first]), float(gate[first]), g);
    g = fma(float(gw[first + 1u]), float(gate[first + 1u]), g);
    float f = 0.0f;
    f = fma(float(fw[first]), float(gate[first]), f);
    f = fma(float(fw[first + 1u]), float(gate[first + 1u]), f);
    g = simd_sum(g);
    f = simd_sum(f);
    if (lane == 0u) {
        const float gt = tanh(float(half(g)));
        const float ft = tanh(float(half(f)));
        const float c = float(cur_ptr[row]);
        const float m = float(msg_ptr[row]);
        out_ptr[row] = half(fma(1.0f - ft, c, gt * m));
    }
}

// Controller blend: cur = (1 - tanh(forget_raw)) * cur + tanh(gain_raw) * message
kernel void inkling2_controller_blend(
    device half*         cur        [[buffer(0)]],
    device const half*   message    [[buffer(1)]],
    device const half*   gain_raw   [[buffer(2)]],
    device const half*   forget_raw [[buffer(3)]],
    constant uint&       D          [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= D) return;
    float c = float(cur[tid]);
    float m = float(message[tid]);
    float g = tanh(float(gain_raw[tid]));
    float f = tanh(float(forget_raw[tid]));
    cur[tid] = half((1.0f - f) * c + g * m);
}

// 1D Causal Short Convolution step with residual and 1/sqrt(5) scaling
kernel void inkling2_sconv_static(
    device half*         x     [[buffer(0)]], // inout: [C]
    device const bfloat* w     [[buffer(1)]], // [C, 4]
    device float*        state [[buffer(2)]], // inout: [3, C]
    constant uint&       C     [[buffer(3)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= C) return;
    float x_val = float(x[c]);
    float h0 = state[0 * C + c];
    float h1 = state[1 * C + c];
    float h2 = state[2 * C + c];
    device const bfloat* wc = w + c * 4u;
    float acc = float(wc[0]) * h0 + float(wc[1]) * h1 + float(wc[2]) * h2 + float(wc[3]) * x_val;
    state[0 * C + c] = h1;
    state[1 * C + c] = h2;
    state[2 * C + c] = x_val;
    constexpr float inv_sqrt_5 = 0.44721359549995793928f;
    x[c] = half((x_val + acc) * inv_sqrt_5);
}

// Fused gated 1D static ShortConv + residual add into `hidden`. Skips state
// update and residual add when `io_status[0] == 2u` (GPU fast-path fallback).
// Bit-identical to `inkling2_sconv_static` followed by `residual_add_fp16`.
kernel void inkling2_sconv_static_add_gated(
    device const half*   x         [[buffer(0)]], // [C] (h2Buf)
    device const bfloat* w         [[buffer(1)]], // [C, 4]
    device float*        state     [[buffer(2)]], // inout: [3, C]
    device half*         hidden    [[buffer(3)]], // inout: [C]
    device const uint*   io_status [[buffer(4)]], // [1]: skip when == 2u
    constant uint&       C         [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (io_status[0] == 2u || c >= C) return;
    float x_val = float(x[c]);
    float h0 = state[0 * C + c];
    float h1 = state[1 * C + c];
    float h2 = state[2 * C + c];
    device const bfloat* wc = w + c * 4u;
    float acc = float(wc[0]) * h0 + float(wc[1]) * h1 + float(wc[2]) * h2 + float(wc[3]) * x_val;
    state[0 * C + c] = h1;
    state[1 * C + c] = h2;
    state[2 * C + c] = x_val;
    constexpr float inv_sqrt_5 = 0.44721359549995793928f;
    // Preserve the exact fp16 rounding boundary between sconv_static and
    // residual_add_fp16 so fast-math cannot contract `* inv_sqrt_5` + `+ hidden`.
    thread volatile half rounded = half((x_val + acc) * inv_sqrt_5);
    hidden[c] = half(float(hidden[c]) + float(half(rounded)));
}

// Fused attention-exit static ShortConv + either residual add (`save_block == 0`)
// or block save + hidden replace (`save_block != 0`, for `L % 6 == 0`).
// Bit-identical to `inkling2_sconv_static` + residualAdd / two blitCopy calls,
// allowing the whole MLP-prep stage to stay inside one compute encoder.
kernel void inkling2_sconv_attn_exit(
    device const half*   x          [[buffer(0)]], // [C] (oOut)
    device const bfloat* w          [[buffer(1)]], // [C, 4]
    device float*        state      [[buffer(2)]], // inout: [3, C]
    device half*         hidden     [[buffer(3)]], // inout: [C]
    device half*         block_dst  [[buffer(4)]], // [C] (blocksBuf + blockIdx * D)
    constant uint&       C          [[buffer(5)]],
    constant uint&       save_block [[buffer(6)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= C) return;
    float x_val = float(x[c]);
    float h0 = state[0 * C + c];
    float h1 = state[1 * C + c];
    float h2 = state[2 * C + c];
    device const bfloat* wc = w + c * 4u;
    float acc = float(wc[0]) * h0 + float(wc[1]) * h1 + float(wc[2]) * h2 + float(wc[3]) * x_val;
    state[0 * C + c] = h1;
    state[1 * C + c] = h2;
    state[2 * C + c] = x_val;
    constexpr float inv_sqrt_5 = 0.44721359549995793928f;
    thread volatile half rounded = half((x_val + acc) * inv_sqrt_5);
    half conv_out = half(rounded);
    if (save_block != 0u) {
        block_dst[c] = hidden[c];
        hidden[c] = conv_out;
    } else {
        hidden[c] = half(float(hidden[c]) + float(conv_out));
    }
}

// 1D Causal Short Convolution step with dynamic projected taps and residual (1/3 scaling)
// static_w: [4, C] bfloat (k * C + c)
// dynamic_taps: [32] half (head * 4 + lag)
kernel void inkling2_sconv_dynamic(
    device half*         x            [[buffer(0)]], // inout: [C]
    device const bfloat* static_w     [[buffer(1)]], // [4, C]
    device const half*   dynamic_taps [[buffer(2)]], // [32] (8 heads * 4 taps)
    device float*        state        [[buffer(3)]], // inout: [3, C]
    constant uint&       C            [[buffer(4)]], // 1024
    uint c [[thread_position_in_grid]]
) {
    if (c >= C) return;
    const uint head = c / 128u;
    float x_val = float(x[c]);
    float h0 = state[0 * C + c]; // oldest
    float h1 = state[1 * C + c];
    float h2 = state[2 * C + c]; // newest past

    // Static convolution: static_w is [4, C], where row 0 is lag 0 (current x_val), row 1 is lag 1 (h2), etc.
    float w0 = float(static_w[0 * C + c]);
    float w1 = float(static_w[1 * C + c]);
    float w2 = float(static_w[2 * C + c]);
    float w3 = float(static_w[3 * C + c]);
    float acc_static = w0 * x_val + w1 * h2 + w2 * h1 + w3 * h0;

    // Dynamic convolution: tap at lag 0 is cur (x_val), lag 1 is h2, lag 2 is h1, lag 3 is h0
    device const half* dt = dynamic_taps + head * 4u;
    float d0 = float(dt[0]); // lag 0 -> x_val
    float d1 = float(dt[1]); // lag 1 -> h2
    float d2 = float(dt[2]); // lag 2 -> h1
    float d3 = float(dt[3]); // lag 3 -> h0
    float acc_dyn = d3 * h0 + d2 * h1 + d1 * h2 + d0 * x_val;

    // Update history
    state[0 * C + c] = h1;
    state[1 * C + c] = h2;
    state[2 * C + c] = x_val;

    // Scale by 1/sqrt(2 * 4 + 1) = 1/3
    constexpr float inv_3 = 0.3333333333333333f;
    x[c] = half((x_val + acc_static + acc_dyn) * inv_3);
}

// Log-length attention scaling of full-attention layers (log_scaling_n_floor
// 8192, log_scaling_alpha 0.1): q and r are multiplied by
// tau = 1 + alpha * ln(max(1, (pos + 1) / floor)) after their L2 clip, as
// llama.cpp's inkling2 graph does. tau is exactly 1 below 8192 tokens, where
// the multiply is skipped so short-context output is unchanged.
static inline float inkling2_log_tau(uint pos) {
    const float n = float(pos + 1u) / 8192.0f;
    return n > 1.0f ? 1.0f + 0.1f * log(n) : 1.0f;
}

// Per-head Q L2 clipping with scale
kernel void inkling2_q_clip(
    device half*        q     [[buffer(0)]], // inout: [24, 128]
    device const float* scale [[buffer(1)]], // [24, 128]
    constant uint&      position  [[buffer(2)]],
    constant uint&      apply_tau [[buffer(3)]], // 1 on full-attention layers
    uint h [[thread_position_in_grid]]
) {
    if (h >= 24u) return;
    device half* qh = q + h * 128u;
    device const float* sh = scale + h * 128u;
    float sum_sq = 0.0f;
    for (uint d = 0; d < 128u; ++d) {
        float val = float(qh[d]) * sh[d];
        qh[d] = half(val);
        sum_sq += val * val;
    }
    float norm = sqrt(sum_sq);
    constexpr float threshold = 22.627416997969522f; // f_qk_clip = 16*sqrt(2)
    if (norm > threshold) {
        float factor = threshold / norm;
        for (uint d = 0; d < 128u; ++d) {
            qh[d] = half(float(qh[d]) * factor);
        }
    }
    if (apply_tau != 0u) {
        const float tau = inkling2_log_tau(position);
        if (tau != 1.0f) {
            for (uint d = 0; d < 128u; ++d) {
                qh[d] = half(float(qh[d]) * tau);
            }
        }
    }
}

// Per-head R L2 clipping with scale
kernel void inkling2_r_clip(
    device half*        r     [[buffer(0)]], // inout: [24, 16]
    device const float* scale [[buffer(1)]], // [24, 16]
    constant uint&      position  [[buffer(2)]],
    constant uint&      apply_tau [[buffer(3)]], // 1 on full-attention layers
    uint h [[thread_position_in_grid]]
) {
    if (h >= 24u) return;
    device half* rh = r + h * 16u;
    device const float* sh = scale + h * 16u;
    float sum_sq = 0.0f;
    for (uint d = 0; d < 16u; ++d) {
        float val = float(rh[d]) * sh[d];
        rh[d] = half(val);
        sum_sq += val * val;
    }
    float norm = sqrt(sum_sq);
    constexpr float threshold = 8.0f; // f_relative_clip
    if (norm > threshold) {
        float factor = threshold / norm;
        for (uint d = 0; d < 16u; ++d) {
            rh[d] = half(float(rh[d]) * factor);
        }
    }
    if (apply_tau != 0u) {
        const float tau = inkling2_log_tau(position);
        if (tau != 1.0f) {
            for (uint d = 0; d < 16u; ++d) {
                rh[d] = half(float(rh[d]) * tau);
            }
        }
    }
}

// Per-head K L2 clipping and V RMSNorm
kernel void inkling2_kv_prep(
    device half* k [[buffer(0)]], // inout: [8, 128]
    device half* v [[buffer(1)]], // inout: [8, 128]
    uint kv [[thread_position_in_grid]]
) {
    if (kv >= 8u) return;
    // 1. K L2 clip (threshold 22.627416997969522f)
    device half* kh = k + kv * 128u;
    float k_sum_sq = 0.0f;
    for (uint d = 0; d < 128u; ++d) {
        float val = float(kh[d]);
        k_sum_sq += val * val;
    }
    float k_norm = sqrt(k_sum_sq);
    constexpr float k_threshold = 22.627416997969522f; // f_qk_clip
    if (k_norm > k_threshold) {
        float k_factor = k_threshold / k_norm;
        for (uint d = 0; d < 128u; ++d) {
            kh[d] = half(float(kh[d]) * k_factor);
        }
    }
    // 2. V RMSNorm (unit scale, eps 1e-6)
    device half* vh = v + kv * 128u;
    float v_sum_sq = 0.0f;
    for (uint d = 0; d < 128u; ++d) {
        float val = float(vh[d]);
        v_sum_sq += val * val;
    }
    float v_rms = rsqrt(v_sum_sq / 128.0f + 1e-6f);
    for (uint d = 0; d < 128u; ++d) {
        vh[d] = half(float(vh[d]) * v_rms);
    }
}

// Attention Sinks GEMV projection
kernel void inkling2_sink_proj(
    device const half*   x       [[buffer(0)]], // [2304]
    device const bfloat* weights [[buffer(1)]], // [24, 2304]
    device half*         sinks   [[buffer(2)]], // [24]
    uint h [[thread_position_in_grid]]
) {
    if (h >= 24u) return;
    device const bfloat* wh = weights + h * 2304u;
    float sum = 0.0f;
    for (uint d = 0; d < 2304u; ++d) {
        sum += float(wh[d]) * float(x[d]);
    }
    sinks[h] = half(sum);
}

// Complete fused relative attention decode with relative bias table, attention sinks, online softmax, and sigmoid gating
kernel void inkling2_attn_rel_decode(
    device const half*   q         [[buffer(0)]], // [24, 128]
    device const uchar*  k_cache   [[buffer(1)]], // [N, 8, 128], FC_INKLING_KV_BITS layout
    device const uchar*  v_cache   [[buffer(2)]], // [N, 8, 128]
    device const half*   r         [[buffer(3)]], // [24, 16]
    device const bfloat* rel_proj  [[buffer(4)]], // [16, 1024]
    device const half*   sinks     [[buffer(5)]], // [24]
    device const half*   gate      [[buffer(6)]], // [24, 128]
    device half*         out       [[buffer(7)]], // [24, 128]
    constant uint&       position  [[buffer(8)]], // 0-based token index (N = position + 1)
    constant uint&       window    [[buffer(9)]], // 1024 for SWA, or N for full
    constant uint&       ring_cap  [[buffer(10)]], // ring capacity (0 for full linear)
    uint tid [[thread_position_in_threadgroup]], // 0...127
    uint h   [[threadgroup_position_in_grid]]    // 0...23 (Q head)
) {
    const uint kv_head = h / 3u;
    const uint N = position + 1u;
    const uint j_start = N > window ? (N - window) : 0u;
    const uint cnt = N - j_start;

    threadgroup float shared_r[16];
    threadgroup float shared_rel_bias[1024];
    threadgroup float shared_dot[4];

    float q_val = float(q[h * 128u + tid]);
    if (tid < 16u) {
        shared_r[tid] = float(r[h * 16u + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute relative logit biases for all active relative distances (up to 1024)
    const uint rel_limit = min(cnt, 1024u);
    for (uint delta = tid; delta < rel_limit; delta += 128u) {
        float b = 0.0f;
        for (uint m = 0; m < 16u; ++m) {
            b += shared_r[m] * float(rel_proj[m * 1024u + delta]);
        }
        shared_rel_bias[delta] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single-pass online softmax and V accumulation with learned attention sinks
    float m_run = float(sinks[h]);
    float d_run = 1.0f;
    float acc = 0.0f;

    for (uint j = j_start; j < N; ++j) {
        const uint phys_j = (ring_cap != 0u) ? (j % ring_cap) : j;
        float elem = q_val * inkling2_k_load(k_cache, phys_j, kv_head * 128u + tid);
        float ssum = simd_sum(elem);
        uint sg = tid / 32u;
        uint lane = tid % 32u;
        if (lane == 0) shared_dot[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot = shared_dot[0] + shared_dot[1] + shared_dot[2] + shared_dot[3];
        uint delta = (N - 1u) - j;
        float rel_b = delta < 1024u ? shared_rel_bias[delta] : 0.0f;
        float score = dot * 0.08838834764831845f + rel_b;

        float new_m = max(m_run, score);
        float factor_old = exp(m_run - new_m);
        float factor_new = exp(score - new_m);
        d_run = fma(d_run, factor_old, factor_new);
        acc = fma(acc, factor_old,
                  factor_new * inkling2_v_load(v_cache, phys_j, kv_head * 128u + tid));
        m_run = new_m;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc = acc / d_run;

    // Apply sigmoid gate
    float g = float(gate[h * 128u + tid]);
    float sigmoid_g = 1.0f / (1.0f + exp(-g));
    out[h * 128u + tid] = half(acc * sigmoid_g);
}

// ---------------------------------------------------------------------------
// Inkling 2 Chunked Prefill Kernels
// ---------------------------------------------------------------------------

// AttnRes (block attention residual) batched prefill kernel.
// Grid: (num_queries * T, 1, 1), threadgroup: (256, 1, 1).
kernel void inkling2_attn_res_prefill(
    device const half*   cur        [[buffer(0)]], // [T, D]
    device const half*   blocks     [[buffer(1)]], // [num_blocks, T, D]
    device const bfloat* queries    [[buffer(2)]], // [num_queries, D]
    device half*         out        [[buffer(3)]], // [num_queries, T, D]
    constant uint&       num_blocks [[buffer(4)]],
    constant uint&       D          [[buffer(5)]],
    constant uint&       T          [[buffer(6)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint qid = tg_idx / T;
    const uint t = tg_idx % T;
    if (t >= T) return;
    constexpr uint kMaxCandidates = 8;
    const uint K = num_blocks + 1u;
    if (K > kMaxCandidates) return;

    threadgroup float tg_r[kMaxCandidates];
    threadgroup float tg_score[kMaxCandidates];
    threadgroup float tg_alpha[kMaxCandidates];
    threadgroup float tg_scratch[8];

    device const bfloat* q_vec = queries + qid * D;

    // Step 1 & 2: for each candidate, compute RMSNorm scale and dot product with query
    for (uint k = 0; k < K; ++k) {
        device const half* cand = (k < num_blocks)
            ? (blocks + (k * T + t) * D)
            : (cur + t * D);

        float sum_sq = 0.0f;
        for (uint i = lid; i < D; i += 256u) {
            float v = float(cand[i]);
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0) {
            tg_scratch[sg] = sum_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0) {
            float total_sq = 0.0f;
            for (uint s = 0; s < 8u; ++s) {
                total_sq += tg_scratch[s];
            }
            tg_r[k] = rsqrt(total_sq / float(D) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float r_scale = tg_r[k];
        float dot_acc = 0.0f;
        for (uint i = lid; i < D; i += 256u) {
            float cand_normed = float(cand[i]) * r_scale;
            dot_acc = fma(cand_normed, float(q_vec[i]), dot_acc);
        }
        dot_acc = simd_sum(dot_acc);
        if (lane == 0) {
            tg_scratch[sg] = dot_acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0) {
            float total_dot = 0.0f;
            for (uint s = 0; s < 8u; ++s) {
                total_dot += tg_scratch[s];
            }
            tg_score[k] = total_dot * rsqrt(float(D));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 3: Softmax across the K candidates
    if (lid == 0) {
        float max_s = tg_score[0];
        for (uint k = 1; k < K; ++k) {
            max_s = max(max_s, tg_score[k]);
        }
        float sum_exp = 0.0f;
        for (uint k = 0; k < K; ++k) {
            float e = exp(tg_score[k] - max_s);
            tg_alpha[k] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;
        for (uint k = 0; k < K; ++k) {
            tg_alpha[k] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: Weighted sum of normalized candidate vectors
    device half* out_vec = out + (qid * T + t) * D;
    for (uint i = lid; i < D; i += 256u) {
        float out_val = 0.0f;
        for (uint k = 0; k < K; ++k) {
            device const half* cand = (k < num_blocks)
                ? (blocks + (k * T + t) * D)
                : (cur + t * D);
            float cand_normed = float(cand[i]) * tg_r[k];
            out_val = fma(cand_normed, tg_alpha[k], out_val);
        }
        out_vec[i] = half(out_val);
    }
}

// 1D Causal Short Convolution batched prefill across T tokens
kernel void inkling2_sconv_static_prefill(
    device half*         x     [[buffer(0)]], // inout: [T, C]
    device const bfloat* w     [[buffer(1)]], // [C, 4]
    device float*        state [[buffer(2)]], // inout: [3, C]
    constant uint&       C     [[buffer(3)]],
    constant uint&       T     [[buffer(4)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= C) return;
    float h0 = state[0 * C + c];
    float h1 = state[1 * C + c];
    float h2 = state[2 * C + c];
    device const bfloat* wc = w + c * 4u;
    float w0 = float(wc[0]);
    float w1 = float(wc[1]);
    float w2 = float(wc[2]);
    float w3 = float(wc[3]);
    constexpr float inv_sqrt_5 = 0.44721359549995793928f;

    for (uint t = 0; t < T; ++t) {
        float x_val = float(x[t * C + c]);
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_val;
        h0 = h1;
        h1 = h2;
        h2 = x_val;
        x[t * C + c] = half((x_val + acc) * inv_sqrt_5);
    }

    state[0 * C + c] = h0;
    state[1 * C + c] = h1;
    state[2 * C + c] = h2;
}

// 1D Causal Short Convolution dynamic batched prefill across T tokens
kernel void inkling2_sconv_dynamic_prefill(
    device half*         x            [[buffer(0)]], // inout: [T, C]
    device const bfloat* static_w     [[buffer(1)]], // [4, C]
    device const half*   dynamic_taps [[buffer(2)]], // [T, 32]
    device float*        state        [[buffer(3)]], // inout: [3, C]
    constant uint&       C            [[buffer(4)]], // 1024
    constant uint&       T            [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= C) return;
    const uint head = c / 128u;
    float h0 = state[0 * C + c];
    float h1 = state[1 * C + c];
    float h2 = state[2 * C + c];

    float w0 = float(static_w[0 * C + c]);
    float w1 = float(static_w[1 * C + c]);
    float w2 = float(static_w[2 * C + c]);
    float w3 = float(static_w[3 * C + c]);
    constexpr float inv_3 = 0.3333333333333333f;

    for (uint t = 0; t < T; ++t) {
        float x_val = float(x[t * C + c]);
        float acc_static = w0 * x_val + w1 * h2 + w2 * h1 + w3 * h0;

        device const half* dt = dynamic_taps + (t * 32u + head * 4u);
        float d0 = float(dt[0]);
        float d1 = float(dt[1]);
        float d2 = float(dt[2]);
        float d3 = float(dt[3]);
        float acc_dyn = d3 * h0 + d2 * h1 + d1 * h2 + d0 * x_val;

        h0 = h1;
        h1 = h2;
        h2 = x_val;
        x[t * C + c] = half((x_val + acc_static + acc_dyn) * inv_3);
    }

    state[0 * C + c] = h0;
    state[1 * C + c] = h1;
    state[2 * C + c] = h2;
}

// Per-head Q L2 clipping with scale for T tokens
kernel void inkling2_q_clip_prefill(
    device half*        q     [[buffer(0)]], // inout: [T, 24, 128]
    device const float* scale [[buffer(1)]], // [24, 128]
    constant uint&      T     [[buffer(2)]],
    constant uint&      start_pos [[buffer(3)]],
    constant uint&      apply_tau [[buffer(4)]], // 1 on full-attention layers
    uint tg_idx [[thread_position_in_grid]] // one (token, head) per thread
) {
    const uint h = tg_idx % 24u;
    const uint t = tg_idx / 24u;
    if (h >= 24u || t >= T) return;
    device half* qh = q + (t * 24u + h) * 128u;
    device const float* sh = scale + h * 128u;
    float sum_sq = 0.0f;
    for (uint d = 0; d < 128u; ++d) {
        float val = float(qh[d]) * sh[d];
        qh[d] = half(val);
        sum_sq += val * val;
    }
    float norm = sqrt(sum_sq);
    constexpr float threshold = 22.627416997969522f; // f_qk_clip = 16*sqrt(2)
    if (norm > threshold) {
        float factor = threshold / norm;
        for (uint d = 0; d < 128u; ++d) {
            qh[d] = half(float(qh[d]) * factor);
        }
    }
    if (apply_tau != 0u) {
        const float tau = inkling2_log_tau(start_pos + t);
        if (tau != 1.0f) {
            for (uint d = 0; d < 128u; ++d) {
                qh[d] = half(float(qh[d]) * tau);
            }
        }
    }
}

// Per-head R L2 clipping with scale for T tokens
kernel void inkling2_r_clip_prefill(
    device half*        r     [[buffer(0)]], // inout: [T, 24, 16]
    device const float* scale [[buffer(1)]], // [24, 16]
    constant uint&      T     [[buffer(2)]],
    constant uint&      start_pos [[buffer(3)]],
    constant uint&      apply_tau [[buffer(4)]], // 1 on full-attention layers
    uint tg_idx [[thread_position_in_grid]] // one (token, head) per thread
) {
    const uint h = tg_idx % 24u;
    const uint t = tg_idx / 24u;
    if (h >= 24u || t >= T) return;
    device half* rh = r + (t * 24u + h) * 16u;
    device const float* sh = scale + h * 16u;
    float sum_sq = 0.0f;
    for (uint d = 0; d < 16u; ++d) {
        float val = float(rh[d]) * sh[d];
        rh[d] = half(val);
        sum_sq += val * val;
    }
    float norm = sqrt(sum_sq);
    constexpr float threshold = 8.0f; // f_relative_clip
    if (norm > threshold) {
        float factor = threshold / norm;
        for (uint d = 0; d < 16u; ++d) {
            rh[d] = half(float(rh[d]) * factor);
        }
    }
    if (apply_tau != 0u) {
        const float tau = inkling2_log_tau(start_pos + t);
        if (tau != 1.0f) {
            for (uint d = 0; d < 16u; ++d) {
                rh[d] = half(float(rh[d]) * tau);
            }
        }
    }
}

// Per-head K L2 clipping and V RMSNorm for T tokens
kernel void inkling2_kv_prep_prefill(
    device half*   k [[buffer(0)]], // inout: [T, 8, 128]
    device half*   v [[buffer(1)]], // inout: [T, 8, 128]
    constant uint& T [[buffer(2)]],
    uint tg_idx [[thread_position_in_grid]] // one (token, head) per thread
) {
    const uint kv = tg_idx % 8u;
    const uint t = tg_idx / 8u;
    if (kv >= 8u || t >= T) return;
    device half* kh = k + (t * 8u + kv) * 128u;
    float k_sum_sq = 0.0f;
    for (uint d = 0; d < 128u; ++d) {
        float val = float(kh[d]);
        k_sum_sq += val * val;
    }
    float k_norm = sqrt(k_sum_sq);
    constexpr float k_threshold = 22.627416997969522f; // f_qk_clip
    if (k_norm > k_threshold) {
        float k_factor = k_threshold / k_norm;
        for (uint d = 0; d < 128u; ++d) {
            kh[d] = half(float(kh[d]) * k_factor);
        }
    }
    device half* vh = v + (t * 8u + kv) * 128u;
    float v_sum_sq = 0.0f;
    for (uint d = 0; d < 128u; ++d) {
        float val = float(vh[d]);
        v_sum_sq += val * val;
    }
    float v_rms = rsqrt(v_sum_sq / 128.0f + 1e-6f);
    for (uint d = 0; d < 128u; ++d) {
        vh[d] = half(float(vh[d]) * v_rms);
    }
}

// Attention Sinks GEMV projection for T tokens
kernel void inkling2_sink_proj_prefill(
    device const half*   x       [[buffer(0)]], // [T, 2304]
    device const bfloat* weights [[buffer(1)]], // [24, 2304]
    device half*         sinks   [[buffer(2)]], // [T, 24]
    constant uint&       T       [[buffer(3)]],
    uint tg_idx [[thread_position_in_grid]] // one (token, head) per thread
) {
    const uint h = tg_idx % 24u;
    const uint t = tg_idx / 24u;
    if (h >= 24u || t >= T) return;
    device const half* xt = x + t * 2304u;
    device const bfloat* wh = weights + h * 2304u;
    float sum = 0.0f;
    for (uint d = 0; d < 2304u; ++d) {
        sum += float(wh[d]) * float(xt[d]);
    }
    sinks[t * 24u + h] = half(sum);
}

// Complete fused relative attention prefill with relative bias table, attention sinks, online softmax, and sigmoid gating
kernel void inkling2_attn_rel_prefill(
    device const half*   q         [[buffer(0)]], // [T, 24, 128]
    device const uchar*  k_cache   [[buffer(1)]], // [validKeys, 8, 128], FC_INKLING_KV_BITS layout
    device const uchar*  v_cache   [[buffer(2)]], // [validKeys, 8, 128]
    device const half*   r         [[buffer(3)]], // [T, 24, 16]
    device const bfloat* rel_proj  [[buffer(4)]], // [16, 1024]
    device const half*   sinks     [[buffer(5)]], // [T, 24]
    device const half*   gate      [[buffer(6)]], // [T, 24, 128]
    device half*         out       [[buffer(7)]], // [T, 24, 128]
    constant uint&       start_pos [[buffer(8)]],
    constant uint&       window    [[buffer(9)]],
    constant uint&       T         [[buffer(10)]],
    constant uint&       ring_cap  [[buffer(11)]], // ring capacity (0 for full linear)
    uint tid    [[thread_position_in_threadgroup]], // 0...127
    uint tg_idx [[threadgroup_position_in_grid]]
) {
    const uint h = tg_idx % 24u;
    const uint t = tg_idx / 24u;
    if (h >= 24u || t >= T) return;
    const uint kv_head = h / 3u;
    const uint position = start_pos + t;
    const uint N = position + 1u;
    const uint j_start = N > window ? (N - window) : 0u;
    const uint cnt = N - j_start;

    threadgroup float shared_r[16];
    threadgroup float shared_rel_bias[1024];
    threadgroup float shared_dot[4];

    const uint q_offset = (t * 24u + h) * 128u;
    float q_val = float(q[q_offset + tid]);
    if (tid < 16u) {
        shared_r[tid] = float(r[(t * 24u + h) * 16u + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute relative logit biases for all active relative distances (up to 1024)
    const uint rel_limit = min(cnt, 1024u);
    for (uint delta = tid; delta < rel_limit; delta += 128u) {
        float b = 0.0f;
        for (uint m = 0; m < 16u; ++m) {
            b += shared_r[m] * float(rel_proj[m * 1024u + delta]);
        }
        shared_rel_bias[delta] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single-pass online softmax and V accumulation with learned attention sinks
    float m_run = float(sinks[t * 24u + h]);
    float d_run = 1.0f;
    float acc = 0.0f;

    for (uint j = j_start; j < N; ++j) {
        const uint phys_j = (ring_cap != 0u) ? (j % ring_cap) : j;
        float elem = q_val * inkling2_k_load(k_cache, phys_j, kv_head * 128u + tid);
        float ssum = simd_sum(elem);
        uint sg = tid / 32u;
        uint lane = tid % 32u;
        if (lane == 0) shared_dot[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot = shared_dot[0] + shared_dot[1] + shared_dot[2] + shared_dot[3];
        uint delta = (N - 1u) - j;
        float rel_b = delta < 1024u ? shared_rel_bias[delta] : 0.0f;
        float score = dot * 0.08838834764831845f + rel_b;

        float new_m = max(m_run, score);
        float factor_old = exp(m_run - new_m);
        float factor_new = exp(score - new_m);
        d_run = fma(d_run, factor_old, factor_new);
        acc = fma(acc, factor_old,
                  factor_new * inkling2_v_load(v_cache, phys_j, kv_head * 128u + tid));
        m_run = new_m;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc = acc / d_run;

    // Apply sigmoid gate
    float g = float(gate[q_offset + tid]);
    float sigmoid_g = 1.0f / (1.0f + exp(-g));
    out[q_offset + tid] = half(acc * sigmoid_g);
}

// Controller preparation prefill: RMSNorm cur and RMSNorm message into gate_in [T, 2 * D]
kernel void inkling2_controller_prep_prefill(
    device const half* cur     [[buffer(0)]], // [T, D]
    device const half* message [[buffer(1)]], // [T, D]
    device half*       gate_in [[buffer(2)]], // [T, 2 * D]
    constant uint&     D       [[buffer(3)]],
    constant uint&     T       [[buffer(4)]],
    uint t   [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= T) return;
    threadgroup float tg_r[2];
    threadgroup float tg_scratch[8];

    device const half* cur_t = cur + t * D;
    device const half* msg_t = message + t * D;
    device half* gate_in_t = gate_in + t * (2u * D);

    // Compute RMS of cur
    float sum_cur = 0.0f;
    for (uint i = lid; i < D; i += 256u) {
        float v = float(cur_t[i]);
        sum_cur = fma(v, v, sum_cur);
    }
    sum_cur = simd_sum(sum_cur);
    if (lane == 0) tg_scratch[sg] = sum_cur;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += tg_scratch[s];
        tg_r[0] = rsqrt(total / float(D) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute RMS of message
    float sum_msg = 0.0f;
    for (uint i = lid; i < D; i += 256u) {
        float v = float(msg_t[i]);
        sum_msg = fma(v, v, sum_msg);
    }
    sum_msg = simd_sum(sum_msg);
    if (lane == 0) tg_scratch[sg] = sum_msg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += tg_scratch[s];
        tg_r[1] = rsqrt(total / float(D) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float r_cur = tg_r[0];
    float r_msg = tg_r[1];
    for (uint i = lid; i < D; i += 256u) {
        gate_in_t[i]     = half(float(cur_t[i]) * r_cur);
        gate_in_t[D + i] = half(float(msg_t[i]) * r_msg);
    }
}

// Controller down projection: gate_out [T, 64] = gate_in [T, 2*D] @ down_weight^T [2*D, 64]
// One threadgroup computes all 64 outputs of kCtrlDownTokens tokens, so each
// weight row is read once per group instead of once per (token, output). Each
// output keeps the original reduction exactly: thread lid accumulates columns
// lid, lid + 256, ... with fma, simd_sum within each simdgroup, then the eight
// simdgroup partials summed in order. Grid: ceil(T / kCtrlDownTokens), 256 threads.
constant constexpr uint kCtrlDownTokens = 4u;
kernel void inkling2_controller_down_prefill(
    device const half*   gate_in     [[buffer(0)]], // [T, 2 * D]
    device const bfloat* down_weight [[buffer(1)]], // [64, 2 * D]
    device half*         gate_out    [[buffer(2)]], // [T, 64]
    constant uint&       D           [[buffer(3)]],
    constant uint&       T           [[buffer(4)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint t0 = tg_idx * kCtrlDownTokens;
    if (t0 >= T) return;
    const uint two_d = 2u * D;
    const uint tokens = min(kCtrlDownTokens, T - t0);
    threadgroup float tg_sum[kCtrlDownTokens][64][8];

    for (uint m = 0u; m < 64u; ++m) {
        device const bfloat* w_m = down_weight + m * two_d;
        float dot[kCtrlDownTokens];
        for (uint k = 0u; k < kCtrlDownTokens; ++k) dot[k] = 0.0f;
        for (uint i = lid; i < two_d; i += 256u) {
            const float w = float(w_m[i]);
            // A constant trip count keeps dot[] in registers; rows past T
            // re-read the last token and are never stored.
            for (uint k = 0u; k < kCtrlDownTokens; ++k) {
                const uint row = min(t0 + k, T - 1u);
                dot[k] = fma(float(gate_in[row * two_d + i]), w, dot[k]);
            }
        }
        for (uint k = 0u; k < kCtrlDownTokens; ++k) {
            const float sum = simd_sum(dot[k]);
            if (lane == 0) tg_sum[k][m][sg] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lid; idx < tokens * 64u; idx += 256u) {
        const uint k = idx / 64u;
        const uint m = idx % 64u;
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += tg_sum[k][m][s];
        gate_out[(t0 + k) * 64u + m] = half(total);
    }
}

// Controller gain & forget: out [T, D] = gate_out [T, 64] @ weight^T [64, D]
kernel void inkling2_controller_gain_forget_prefill(
    device const half*   gate_out [[buffer(0)]], // [T, 64]
    device const bfloat* weight   [[buffer(1)]], // [D, 64]
    device half*         raw_out  [[buffer(2)]], // [T, D]
    constant uint&       D        [[buffer(3)]],
    constant uint&       T        [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= T * D) return;
    const uint t = tid / D;
    const uint d = tid % D;
    device const half* go = gate_out + t * 64u;
    device const bfloat* wd = weight + d * 64u;
    float sum = 0.0f;
    for (uint k = 0; k < 64u; ++k) {
        sum = fma(float(go[k]), float(wd[k]), sum);
    }
    raw_out[tid] = half(sum);
}

// Controller blend: cur = (1 - tanh(forget_raw)) * cur + tanh(gain_raw) * message
kernel void inkling2_controller_blend_prefill(
    device half*         cur        [[buffer(0)]], // [T, D]
    device const half*   message    [[buffer(1)]], // [T, D]
    device const half*   gain_raw   [[buffer(2)]], // [T, D]
    device const half*   forget_raw [[buffer(3)]], // [T, D]
    constant uint&       D          [[buffer(4)]],
    constant uint&       T          [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= T * D) return;
    float c = float(cur[tid]);
    float m = float(message[tid]);
    float g = tanh(float(gain_raw[tid]));
    float f = tanh(float(forget_raw[tid]));
    cur[tid] = half((1.0f - f) * c + g * m);
}

// ---------------------------------------------------------------------------
// Tiled (flash) relative attention prefill
// ---------------------------------------------------------------------------
//
// Same result as `inkling2_attn_rel_prefill` (scores q.k / sqrt(128) plus the
// relative bias r . rel_proj[:, delta] for delta < 1024, a learned per-token
// sink in the softmax denominator, and the sigmoid gate), computed the way
// `attention_prefill_causal_flash_sgmm` does: 8 query rows x 16 keys per step
// with simdgroup matrices, one simdgroup per query head of a KV head, so the
// three query heads share each K/V tile. The per-key kernel walked every key
// serially with two threadgroup barriers per key.
//
// The softmax starts from the sink (max = sink, sum = 1, output 0), which is
// the per-key kernel's algebra; the reduction order differs, so results agree
// to rounding, not bit for bit.
//
// Grid: (ceil(T / 8), 8 KV heads). Threads: 96 (3 simdgroups).
constant constexpr uint kInklingFlashQ = 8u;
constant constexpr uint kInklingFlashBK = 16u;
constant constexpr uint kInklingHD = 128u;

static inline void inkling2_flash_load_tile(device const uchar* cache,
                                            threadgroup half* tile,
                                            uint block_start, uint key_end,
                                            uint kvh, uint ring_cap,
                                            uint tid, uint nthreads,
                                            bool is_8bit) {
    constexpr uint QUADS_PER_ROW = kInklingHD / 4u;
    for (uint quad = tid; quad < kInklingFlashBK * QUADS_PER_ROW; quad += nthreads) {
        const uint row = quad / QUADS_PER_ROW;
        const uint d = (quad % QUADS_PER_ROW) * 4u;
        const uint key = block_start + row;
        half4 value = half4(0.0h);
        // Keys past the visible range are zero, not whatever the cache holds:
        // their P is zero, and 0 * NaN would still poison the row.
        if (key < key_end) {
            const uint phys = ring_cap != 0u ? key % ring_cap : key;
            if (is_8bit) {
                const uint e = kvh * kInklingHD + d;
                value = half4(half(inkling2_kv_load_bits(cache, phys, e, true)),
                              half(inkling2_kv_load_bits(cache, phys, e + 1u, true)),
                              half(inkling2_kv_load_bits(cache, phys, e + 2u, true)),
                              half(inkling2_kv_load_bits(cache, phys, e + 3u, true)));
            } else {
                device const half* src = reinterpret_cast<device const half*>(cache)
                    + phys * 1024u + kvh * kInklingHD + d;
                value = half4(src[0], src[1], src[2], src[3]);
            }
        }
        threadgroup half* dst = tile + row * kInklingHD + d;
        dst[0] = value.x; dst[1] = value.y; dst[2] = value.z; dst[3] = value.w;
    }
}

[[max_total_threads_per_threadgroup(96)]]
kernel void inkling2_attn_rel_prefill_flash(
    device const half*   q         [[buffer(0)]], // [T, 24, 128]
    device const uchar*  k_cache   [[buffer(1)]], // [keys, 8, 128] (ring when ring_cap != 0), FC_INKLING_KV_BITS layout
    device const uchar*  v_cache   [[buffer(2)]], // [keys, 8, 128]
    device const half*   r         [[buffer(3)]], // [T, 24, 16]
    device const bfloat* rel_proj  [[buffer(4)]], // [16, 1024]
    device const half*   sinks     [[buffer(5)]], // [T, 24]
    device const half*   gate      [[buffer(6)]], // [T, 24, 128]
    device half*         out       [[buffer(7)]], // [T, 24, 128]
    constant uint&       start_pos [[buffer(8)]],
    constant uint&       window    [[buffer(9)]], // 1024 for SWA, >= every N for full
    constant uint&       T         [[buffer(10)]],
    constant uint&       ring_cap  [[buffer(11)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint HD = kInklingHD;
    constexpr uint BK = kInklingFlashBK;
    constexpr uint NC = HD / 8u;      // 16 column blocks of Q / O
    constexpr uint SB = BK / 8u;      // 2 score blocks per key tile
    constexpr uint EPL = BK / 4u;     // 4 score columns per lane
    constexpr float kScale = 0.08838834764831845f;
    threadgroup half k_tile[BK * HD];
    threadgroup half v_tile[BK * HD];
    threadgroup float s_scratch[3][kInklingFlashQ * BK];
    threadgroup half p_scratch[3][kInklingFlashQ * BK];
    threadgroup float d_scratch[3][64];

    const uint tile_start = tg.x * kInklingFlashQ;
    const uint kvh = tg.y;
    if (tile_start >= T || kvh >= 8u || sg >= 3u) return;
    const uint nthreads = 96u;
    const uint qh = kvh * 3u + sg;

    threadgroup float* s_mem = s_scratch[sg];
    threadgroup half* p_mem = p_scratch[sg];
    threadgroup float* d_mem = d_scratch[sg];
    d_mem[lane * 2u] = 0.0f;
    d_mem[lane * 2u + 1u] = 0.0f;

    const uint rr = lane / 4u;
    const uint c0 = (lane % 4u) * EPL;
    const uint qi = tile_start + rr;
    const bool row_valid = qi < T;
    const uint abs_q = start_pos + qi;
    const uint row_first = (abs_q + 1u > window) ? (abs_q + 1u - window) : 0u;
    const uint row_end = row_valid ? abs_q + 1u : 0u;

    const uint last_q = min(tile_start + kInklingFlashQ, T) - 1u;
    const uint first_abs = start_pos + tile_start;
    const uint key_begin = (first_abs + 1u > window) ? (first_abs + 1u - window) : 0u;
    const uint key_end = start_pos + last_q + 1u;

    // This lane's row of r (16 floats) for the relative bias.
    float r_row[16];
    for (uint m = 0u; m < 16u; ++m) {
        r_row[m] = row_valid ? float(r[(qi * 24u + qh) * 16u + m]) : 0.0f;
    }

    // Q for this head, 8 rows x HD, staged through p_mem SB chunks at a time.
    simdgroup_half8x8 qm[NC];
    device const half* q_row = q + (qi * 24u + qh) * HD;
    for (uint c = 0u; c < NC; c += SB) {
        for (uint i = 0u; i < EPL; ++i) {
            p_mem[rr * BK + c0 + i] = row_valid ? q_row[c * 8u + c0 + i] : 0.0h;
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
    // The sink is one extra logit with no value: max = sink, sum = exp(0).
    float row_max = row_valid ? float(sinks[qi * 24u + qh]) : 0.0f;
    float row_sum = 1.0f;

    for (uint block = key_begin; block < key_end; block += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inkling2_flash_load_tile(k_cache, k_tile, block, key_end, kvh, ring_cap, tid, nthreads, inkling2_k_is_8bit());
        inkling2_flash_load_tile(v_cache, v_tile, block, key_end, kvh, ring_cap, tid, nthreads, inkling2_v_is_8bit());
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
            float s = -INFINITY;
            if (visible) {
                const uint delta = abs_q - key;
                float rel_b = 0.0f;
                if (delta < 1024u) {
                    for (uint m = 0u; m < 16u; ++m) {
                        rel_b = fma(r_row[m], float(rel_proj[m * 1024u + delta]), rel_b);
                    }
                }
                s = s_mem[rr * BK + c0 + i] * kScale + rel_b;
            }
            scores[i] = s;
            block_max = max(block_max, s);
        }
        block_max = max(block_max, simd_shuffle_xor(block_max, 1u));
        block_max = max(block_max, simd_shuffle_xor(block_max, 2u));
        const float new_max = max(row_max, block_max);
        const float alpha = exp(row_max - new_max);
        float block_sum = 0.0f;
        for (uint i = 0u; i < EPL; ++i) {
            const float prob = scores[i] == -INFINITY ? 0.0f : exp(scores[i] - new_max);
            p_mem[rr * BK + c0 + i] = half(prob);
            block_sum += prob;
        }
        block_sum += simd_shuffle_xor(block_sum, 1u);
        block_sum += simd_shuffle_xor(block_sum, 2u);
        row_sum = row_sum * alpha + block_sum;
        row_max = new_max;
        const bool rescale = !simd_all(alpha == 1.0f);
        if (rescale && (lane % 4u) == 0u) {
            d_mem[rr * 8u + rr] = alpha;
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

    // Unstage the output SB chunks at a time; each lane divides its own row
    // and applies the sigmoid gate.
    const float inv_sum = 1.0f / row_sum;
    device half* o_row = out + (qi * 24u + qh) * HD;
    device const half* g_row = gate + (qi * 24u + qh) * HD;
    for (uint c = 0u; c < NC; c += SB) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < SB; ++b) {
            simdgroup_store(om[c + b], s_mem + 8u * b, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (row_valid) {
            for (uint i = 0u; i < EPL; ++i) {
                const uint col = c * 8u + c0 + i;
                const float g = float(g_row[col]);
                const float sig = 1.0f / (1.0f + exp(-g));
                o_row[col] = half(s_mem[rr * BK + c0 + i] * inv_sum * sig);
            }
        }
    }
}

// Controller gain, forget and blend in one pass for T tokens:
// cur = (1 - tanh(forget)) * cur + tanh(gain) * message, where gain and forget
// are the 64-wide projections of gate_out. Each projection is rounded to half
// exactly as the separate kernels stored it, so the result is bit-identical to
// gain_forget_prefill x2 followed by blend_prefill.
kernel void inkling2_controller_gain_forget_blend_prefill(
    device half*         cur      [[buffer(0)]], // [T, D] in place
    device const half*   message  [[buffer(1)]], // [T, D]
    device const half*   gate_out [[buffer(2)]], // [T, 64]
    device const bfloat* gain_w   [[buffer(3)]], // [D, 64]
    device const bfloat* forget_w [[buffer(4)]], // [D, 64]
    constant uint&       D        [[buffer(5)]],
    constant uint&       T        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= T * D) return;
    const uint t = tid / D;
    const uint d = tid % D;
    device const half* go = gate_out + t * 64u;
    device const bfloat* wg = gain_w + d * 64u;
    device const bfloat* wf = forget_w + d * 64u;
    float sum_g = 0.0f;
    float sum_f = 0.0f;
    for (uint k = 0; k < 64u; ++k) {
        const float x = float(go[k]);
        sum_g = fma(x, float(wg[k]), sum_g);
        sum_f = fma(x, float(wf[k]), sum_f);
    }
    const float g = tanh(float(half(sum_g)));
    const float f = tanh(float(half(sum_f)));
    const float c = float(cur[tid]);
    const float m = float(message[tid]);
    cur[tid] = half((1.0f - f) * c + g * m);
}

// ---------------------------------------------------------------------------
// Split-K relative attention decode
// ---------------------------------------------------------------------------
//
// Same result as `inkling2_attn_rel_decode` (scores q.k / sqrt(128) plus the
// relative bias r . rel_proj[:, delta] for delta < 1024, the learned sink in
// the denominator, the sigmoid gate), computed flash-decoding style. The
// per-key kernel ran one threadgroup per head over every visible key with two
// threadgroup barriers per key, so decode slowed with context (attention GPU
// 49 -> 145 ms/token from a 20- to a 12k-token prompt).
//
// Pass 1 (grid: splits x 24 heads, 128 threads): each threadgroup takes
// `chunk` consecutive keys of one head; its four simdgroups take every fourth
// key, each lane four of the 128 dims, so a key's dot product is one
// simd_sum with no threadgroup barrier. It writes the chunk's softmax state:
// partials[(h * kInklingMaxSplits + split) * 130] = { max, sum, acc[128] }.
// Pass 2 (grid: 24 heads, 128 threads) merges the splits with the sink and
// applies the gate. The reduction order differs from the per-key kernel, so
// the two agree to rounding, not bit for bit.
constant constexpr uint kInklingMaxSplits = 1024u;
constant constexpr uint kInklingSplitStride = 130u;
constant constexpr uint kInklingMaxChunk = 256u;

kernel void inkling2_attn_rel_decode_split(
    device const half*   q         [[buffer(0)]], // [24, 128]
    device const uchar*  k_cache   [[buffer(1)]], // [keys, 8, 128], FC_INKLING_KV_BITS layout
    device const uchar*  v_cache   [[buffer(2)]], // [keys, 8, 128]
    device const half*   r         [[buffer(3)]], // [24, 16]
    device const bfloat* rel_proj  [[buffer(4)]], // [16, 1024]
    device float*        partials  [[buffer(5)]], // [24, kInklingMaxSplits, 130]
    constant uint&       position  [[buffer(6)]], // 0-based token index (N = position + 1)
    constant uint&       window    [[buffer(7)]], // 1024 for SWA, or N for full
    constant uint&       ring_cap  [[buffer(8)]], // ring capacity (0 for a linear cache)
    constant uint&       chunk     [[buffer(9)]], // keys per split (<= kInklingMaxChunk)
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint split = tg.x;
    const uint h = tg.y;
    const uint kv_head = h / 3u;
    const uint N = position + 1u;
    const uint j_start = N > window ? (N - window) : 0u;
    const uint c0 = j_start + split * chunk;
    const uint c1 = min(c0 + chunk, N);

    threadgroup float shared_r[16];
    threadgroup float bias[kInklingMaxChunk];
    threadgroup float s_max[4];
    threadgroup float s_sum[4];
    threadgroup float s_acc[4][128];

    if (tid < 16u) shared_r[tid] = float(r[h * 16u + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint jj = tid; jj < c1 - c0 && jj < kInklingMaxChunk; jj += 128u) {
        const uint delta = (N - 1u) - (c0 + jj);
        float b = 0.0f;
        if (delta < 1024u) {
            for (uint m = 0; m < 16u; ++m) b += shared_r[m] * float(rel_proj[m * 1024u + delta]);
        }
        bias[jj] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d0 = lane * 4u;
    device const half* qh = q + h * 128u + d0;
    const float4 qv = float4(float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3]));
    float m_run = -INFINITY;
    float d_run = 0.0f;
    float4 acc = float4(0.0f);
    for (uint j = c0 + sg; j < c1; j += 4u) {
        const uint phys = ring_cap != 0u ? j % ring_cap : j;
        const uint e = kv_head * 128u + d0;
        const float4 kv = float4(inkling2_k_load(k_cache, phys, e),
                                 inkling2_k_load(k_cache, phys, e + 1u),
                                 inkling2_k_load(k_cache, phys, e + 2u),
                                 inkling2_k_load(k_cache, phys, e + 3u));
        const float dot = simd_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);
        const float score = dot * 0.08838834764831845f + bias[j - c0];
        const float new_m = max(m_run, score);
        const float f_old = exp(m_run - new_m);   // 0 on the first key (m_run = -inf)
        const float f_new = exp(score - new_m);
        const float4 vv = float4(inkling2_v_load(v_cache, phys, e),
                                 inkling2_v_load(v_cache, phys, e + 1u),
                                 inkling2_v_load(v_cache, phys, e + 2u),
                                 inkling2_v_load(v_cache, phys, e + 3u));
        d_run = d_run * f_old + f_new;
        acc = acc * f_old + f_new * vv;
        m_run = new_m;
    }
    s_acc[sg][d0 + 0u] = acc.x;
    s_acc[sg][d0 + 1u] = acc.y;
    s_acc[sg][d0 + 2u] = acc.z;
    s_acc[sg][d0 + 3u] = acc.w;
    if (lane == 0u) { s_max[sg] = m_run; s_sum[sg] = d_run; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Merge the four simdgroups; a simdgroup that saw no key has max -inf.
    float M = -INFINITY;
    for (uint s = 0; s < 4u; ++s) M = max(M, s_max[s]);
    float D = 0.0f;
    float A = 0.0f;
    if (M != -INFINITY) {
        for (uint s = 0; s < 4u; ++s) {
            const float w = s_max[s] == -INFINITY ? 0.0f : exp(s_max[s] - M);
            D += w * s_sum[s];
            A += w * s_acc[s][tid];
        }
    }
    device float* part = partials + (h * kInklingMaxSplits + split) * kInklingSplitStride;
    part[2u + tid] = A;
    if (tid == 0u) { part[0] = M; part[1] = D; }
}

/// Four consecutive 8-bit values of one row, from `elem`, a multiple of four:
/// they share a group, so its scale and bias are read once. Bytes become
/// floats two at a time (see `gguf_scale_bytes16`); each value is the same
/// number `inkling2_kv_load` gives.
static inline float4 inkling2_kv8_load4(device const uchar* cache, uint phys, uint elem) {
    device const uchar* row = cache + phys * kInklingKVRowBytes8;
    device const half* scales = reinterpret_cast<device const half*>(row + kInklingKVRowElements);
    const uint group = elem / kInklingKVGroup;
    const uint bytes = *reinterpret_cast<device const uint*>(row + elem);
    const half2 even = as_type<half2>(bytes & 0x00FF00FFu);
    const half2 odd = as_type<half2>((bytes >> 8) & 0x00FF00FFu);
    const float scale = float(scales[group]) * 16777216.0f;
    return fma(float4(float(even.x), float(odd.x), float(even.y), float(odd.y)),
               float4(scale), float4(float(scales[kInklingKVGroups + group])));
}

static inline float4 inkling2_kv_load4_bits(device const uchar* cache, uint phys, uint elem, bool is_8bit) {
    if (is_8bit) {
        return inkling2_kv8_load4(cache, phys, elem);
    }
    device const half* src = reinterpret_cast<device const half*>(cache)
        + phys * kInklingKVRowElements + elem;
    return float4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
}

/// `inkling2_attn_rel_decode_split` for an 8-bit V cache (K8/V8 or K16/V8),
/// one threadgroup per split and KV head instead of one per query head (grid:
/// splits x 8): the three query heads of a KV head share each key and value
/// load. Per head the operations, their order and their rounding are the
/// per-head kernel's, with the fused steps written out, so every partial is
/// bit-identical; pass 2 is the same kernel.
kernel void inkling2_attn_rel_decode_split_shared(
    device const half*   q         [[buffer(0)]], // [24, 128]
    device const uchar*  k_cache   [[buffer(1)]], // [keys, 1088], 8-bit rows
    device const uchar*  v_cache   [[buffer(2)]], // [keys, 1088]
    device const half*   r         [[buffer(3)]], // [24, 16]
    device const bfloat* rel_proj  [[buffer(4)]], // [16, 1024]
    device float*        partials  [[buffer(5)]], // [24, kInklingMaxSplits, 130]
    constant uint&       position  [[buffer(6)]],
    constant uint&       window    [[buffer(7)]],
    constant uint&       ring_cap  [[buffer(8)]],
    constant uint&       chunk     [[buffer(9)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint H = 3u;
    const uint split = tg.x;
    const uint kv_head = tg.y;
    const uint N = position + 1u;
    const uint j_start = N > window ? (N - window) : 0u;
    const uint c0 = j_start + split * chunk;
    const uint c1 = min(c0 + chunk, N);

    threadgroup float shared_r[H * 16u];
    threadgroup float bias[H][kInklingMaxChunk];
    threadgroup float s_max[4][H];
    threadgroup float s_sum[4][H];
    threadgroup float s_acc[4][H][128];

    if (tid < H * 16u) shared_r[tid] = float(r[kv_head * H * 16u + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint jj = tid; jj < c1 - c0 && jj < kInklingMaxChunk; jj += 128u) {
        const uint delta = (N - 1u) - (c0 + jj);
        for (uint h = 0u; h < H; ++h) {
            float b = 0.0f;
            if (delta < 1024u) {
                for (uint m = 0u; m < 16u; ++m) b += shared_r[h * 16u + m] * float(rel_proj[m * 1024u + delta]);
            }
            bias[h][jj] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d0 = lane * 4u;
    const uint e = kv_head * 128u + d0;
    float4 qv[H];
    float m_run[H];
    float d_run[H];
    float4 acc[H];
    for (uint h = 0u; h < H; ++h) {
        device const half* qh = q + (kv_head * H + h) * 128u + d0;
        qv[h] = float4(float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3]));
        m_run[h] = -INFINITY;
        d_run[h] = 0.0f;
        acc[h] = float4(0.0f);
    }
    for (uint j = c0 + sg; j < c1; j += 4u) {
        const uint phys = ring_cap != 0u ? j % ring_cap : j;
        const float4 kv = inkling2_kv_load4_bits(k_cache, phys, e, inkling2_k_is_8bit());
        const float4 vv = inkling2_kv_load4_bits(v_cache, phys, e, inkling2_v_is_8bit());
        for (uint h = 0u; h < H; ++h) {
            const float4 qq = qv[h];
            const float dot = simd_sum(fma(qq.w, kv.w, fma(qq.z, kv.z, fma(qq.y, kv.y, qq.x * kv.x))));
            const float score = fma(dot, 0.08838834764831845f, bias[h][j - c0]);
            const float new_m = max(m_run[h], score);
            const float f_old = exp(m_run[h] - new_m);   // 0 on the first key (m_run = -inf)
            const float f_new = exp(score - new_m);
            d_run[h] = fma(d_run[h], f_old, f_new);
            acc[h] = fma(float4(f_new), vv, acc[h] * f_old);
            m_run[h] = new_m;
        }
    }
    for (uint h = 0u; h < H; ++h) {
        for (uint i = 0u; i < 4u; ++i) s_acc[sg][h][d0 + i] = acc[h][i];
        if (lane == 0u) { s_max[sg][h] = m_run[h]; s_sum[sg][h] = d_run[h]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Merge the four simdgroups; a simdgroup that saw no key has max -inf.
    for (uint h = 0u; h < H; ++h) {
        float M = -INFINITY;
        for (uint s = 0u; s < 4u; ++s) M = max(M, s_max[s][h]);
        float D = 0.0f;
        float A = 0.0f;
        if (M != -INFINITY) {
            for (uint s = 0u; s < 4u; ++s) {
                const float w = s_max[s][h] == -INFINITY ? 0.0f : exp(s_max[s][h] - M);
                D = fma(w, s_sum[s][h], D);
                A = fma(w, s_acc[s][h][tid], A);
            }
        }
        device float* part = partials + ((kv_head * H + h) * kInklingMaxSplits + split) * kInklingSplitStride;
        part[2u + tid] = A;
        if (tid == 0u) { part[0] = M; part[1] = D; }
    }
}

kernel void inkling2_attn_rel_decode_combine(
    device const float* partials [[buffer(0)]], // [24, kInklingMaxSplits, 130]
    device const half*  sinks    [[buffer(1)]], // [24]
    device const half*  gate     [[buffer(2)]], // [24, 128]
    device half*        out      [[buffer(3)]], // [24, 128]
    constant uint&      splits   [[buffer(4)]],
    uint h   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    device const float* base = partials + h * kInklingMaxSplits * kInklingSplitStride;
    // The sink is one more logit with no value: it starts the merge at
    // max = sink, sum = exp(0), acc = 0, as the per-key kernel does.
    const float sink = float(sinks[h]);
    float M = sink;
    for (uint s = 0; s < splits; ++s) M = max(M, base[s * kInklingSplitStride]);
    float D = exp(sink - M);
    float A = 0.0f;
    for (uint s = 0; s < splits; ++s) {
        device const float* p = base + s * kInklingSplitStride;
        const float w = p[0] == -INFINITY ? 0.0f : exp(p[0] - M);
        D += w * p[1];
        A += w * p[2u + tid];
    }
    const float g = float(gate[h * 128u + tid]);
    out[h * 128u + tid] = half((A / D) * (1.0f / (1.0f + exp(-g))));
}
