#include <metal_stdlib>
using namespace metal;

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
    device const half*   k_cache   [[buffer(1)]], // [N, 8, 128]
    device const half*   v_cache   [[buffer(2)]], // [N, 8, 128]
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
        device const half* kj = k_cache + phys_j * 1024u + kv_head * 128u;
        float elem = q_val * float(kj[tid]);
        float ssum = simd_sum(elem);
        uint sg = tid / 32u;
        uint lane = tid % 32u;
        if (lane == 0) shared_dot[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot = shared_dot[0] + shared_dot[1] + shared_dot[2] + shared_dot[3];
        uint delta = (N - 1u) - j;
        float rel_b = delta < 1024u ? shared_rel_bias[delta] : 0.0f;
        float score = dot * 0.08838834764831845f + rel_b;

        device const half* vj = v_cache + phys_j * 1024u + kv_head * 128u;
        float new_m = max(m_run, score);
        float factor_old = exp(m_run - new_m);
        float factor_new = exp(score - new_m);
        d_run = fma(d_run, factor_old, factor_new);
        acc = fma(acc, factor_old, factor_new * float(vj[tid]));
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
    uint tg_idx [[threadgroup_position_in_grid]]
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
    uint tg_idx [[threadgroup_position_in_grid]]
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
    uint tg_idx [[threadgroup_position_in_grid]]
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
    uint tg_idx [[threadgroup_position_in_grid]]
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
    device const half*   k_cache   [[buffer(1)]], // [validKeys, 8, 128]
    device const half*   v_cache   [[buffer(2)]], // [validKeys, 8, 128]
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
        device const half* kj = k_cache + phys_j * 1024u + kv_head * 128u;
        float elem = q_val * float(kj[tid]);
        float ssum = simd_sum(elem);
        uint sg = tid / 32u;
        uint lane = tid % 32u;
        if (lane == 0) shared_dot[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot = shared_dot[0] + shared_dot[1] + shared_dot[2] + shared_dot[3];
        uint delta = (N - 1u) - j;
        float rel_b = delta < 1024u ? shared_rel_bias[delta] : 0.0f;
        float score = dot * 0.08838834764831845f + rel_b;

        device const half* vj = v_cache + phys_j * 1024u + kv_head * 128u;
        float new_m = max(m_run, score);
        float factor_old = exp(m_run - new_m);
        float factor_new = exp(score - new_m);
        d_run = fma(d_run, factor_old, factor_new);
        acc = fma(acc, factor_old, factor_new * float(vj[tid]));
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
    const uint m = tg_idx % 64u;
    const uint t = tg_idx / 64u;
    if (m >= 64u || t >= T) return;
    const uint two_d = 2u * D;
    device const half* in_t = gate_in + t * two_d;
    device const bfloat* w_m = down_weight + m * two_d;

    threadgroup float tg_sum[8];
    float dot = 0.0f;
    for (uint i = lid; i < two_d; i += 256u) {
        dot = fma(float(in_t[i]), float(w_m[i]), dot);
    }
    dot = simd_sum(dot);
    if (lane == 0) tg_sum[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += tg_sum[s];
        gate_out[t * 64u + m] = half(total);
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
