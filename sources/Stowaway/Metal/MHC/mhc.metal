#include <metal_stdlib>
using namespace metal;

constant constexpr uint kMHCStreams = 4;
constant constexpr uint kMHCDim = 2048;
constant constexpr uint kMHCWide = kMHCStreams * kMHCDim; // 8192
constant constexpr uint kMHCMixDim = 24;

template<typename WeightT>
static inline void mhc_compute_mappings_impl(
    device const half*    x,
    device const WeightT* mapping_proj,
    device const float*   alpha,
    device const float*   bias,
    device half*          out_h_pre,
    device half*          out_h_post,
    device half*          out_h_res,
    uint                  t,
    uint                  sinkhorn_iterations,
    float                 eps,
    uint                  lid,
    uint                  sg,
    uint                  lane,
    threadgroup float*    tg_partials,
    threadgroup float&    tg_r,
    threadgroup float*    tg_h
) {
    device const half* x_tok = x + t * kMHCWide;

    // Step 1: Compute Euclidean norm of x_tok (8192 elements)
    float sum_sq = 0.0f;
    for (uint i = lid; i < kMHCWide; i += 256) {
        float v = float(x_tok[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) {
        tg_partials[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v = (lane < 8) ? tg_partials[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) {
            float norm = sqrt(v);
            tg_r = 1.0f / (norm / sqrt(float(kMHCWide)) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = tg_r;

    // Step 2: 24 dot products. 8 simdgroups, so 3 rows per simdgroup.
    for (uint row_sub = 0; row_sub < 3; ++row_sub) {
        const uint row = sg * 3 + row_sub;
        device const WeightT* w_row = mapping_proj + row * kMHCWide;
        float acc = 0.0f;
        for (uint i = lane; i < kMHCWide; i += 32) {
            acc = fma(float(w_row[i]), float(x_tok[i]), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            tg_h[row] = r * acc * alpha[row] + bias[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Nonlinearities and Sinkhorn iterations
    if (lid == 0) {
        // h_pre: sigmoid(h[0..3]) + eps
        for (uint s = 0; s < kMHCStreams; ++s) {
            float h_val = tg_h[s];
            float sig = 1.0f / (1.0f + exp(-h_val));
            out_h_pre[t * kMHCStreams + s] = half(sig + eps);
        }

        // h_post: sigmoid(h[4..7]) * 2
        for (uint s = 0; s < kMHCStreams; ++s) {
            float h_val = tg_h[kMHCStreams + s];
            float sig = 1.0f / (1.0f + exp(-h_val));
            out_h_post[t * kMHCStreams + s] = half(sig * 2.0f);
        }

        // h_res logits: rows 0..3 of 4x4 matrix
        float M[4][4];
        for (uint i = 0; i < 4; ++i) {
            float max_v = -INFINITY;
            for (uint j = 0; j < 4; ++j) {
                float v = tg_h[8 + i * 4 + j];
                if (v > max_v) max_v = v;
            }
            float sum_exp = 0.0f;
            for (uint j = 0; j < 4; ++j) {
                float ev = exp(tg_h[8 + i * 4 + j] - max_v);
                M[i][j] = ev;
                sum_exp += ev;
            }
            float inv_sum = 1.0f / (sum_exp + 1e-12f);
            for (uint j = 0; j < 4; ++j) {
                M[i][j] *= inv_sum;
            }
        }

        // Sinkhorn iterations:
        // 1. M = M + eps
        for (uint i = 0; i < 4; ++i) {
            for (uint j = 0; j < 4; ++j) {
                M[i][j] += eps;
            }
        }

        // 2. Initial column normalization
        for (uint j = 0; j < 4; ++j) {
            float csum = M[0][j] + M[1][j] + M[2][j] + M[3][j] + eps;
            float inv = 1.0f / csum;
            for (uint i = 0; i < 4; ++i) {
                M[i][j] *= inv;
            }
        }

        // 3. (sinkhorn_iterations - 1) times: row norm, then col norm
        for (uint iter = 1; iter < sinkhorn_iterations; ++iter) {
            // Row norm
            for (uint i = 0; i < 4; ++i) {
                float rsum = M[i][0] + M[i][1] + M[i][2] + M[i][3] + eps;
                float inv = 1.0f / rsum;
                for (uint j = 0; j < 4; ++j) {
                    M[i][j] *= inv;
                }
            }
            // Col norm
            for (uint j = 0; j < 4; ++j) {
                float csum = M[0][j] + M[1][j] + M[2][j] + M[3][j] + eps;
                float inv = 1.0f / csum;
                for (uint i = 0; i < 4; ++i) {
                    M[i][j] *= inv;
                }
            }
        }

        // Write out h_res
        for (uint i = 0; i < 4; ++i) {
            for (uint j = 0; j < 4; ++j) {
                out_h_res[t * 16 + i * 4 + j] = half(M[i][j]);
            }
        }
    }
}

kernel void mhc_compute_mappings_bf16(
    device const half*    x                   [[buffer(0)]],
    device const bfloat*  mapping_proj        [[buffer(1)]],
    device const float*   alpha               [[buffer(2)]],
    device const float*   bias                [[buffer(3)]],
    device half*          out_h_pre           [[buffer(4)]],
    device half*          out_h_post          [[buffer(5)]],
    device half*          out_h_res           [[buffer(6)]],
    constant uint&        sinkhorn_iterations [[buffer(7)]],
    constant float&       eps                 [[buffer(8)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_partials[8];
    threadgroup float tg_r;
    threadgroup float tg_h[kMHCMixDim];

    mhc_compute_mappings_impl(
        x, mapping_proj, alpha, bias,
        out_h_pre, out_h_post, out_h_res,
        tg_idx, sinkhorn_iterations, eps,
        lid, sg, lane, tg_partials, tg_r, tg_h);
}

kernel void mhc_compute_mappings_fp16(
    device const half*   x                   [[buffer(0)]],
    device const half*   mapping_proj        [[buffer(1)]],
    device const float*  alpha               [[buffer(2)]],
    device const float*  bias                [[buffer(3)]],
    device half*         out_h_pre           [[buffer(4)]],
    device half*         out_h_post          [[buffer(5)]],
    device half*         out_h_res           [[buffer(6)]],
    constant uint&       sinkhorn_iterations [[buffer(7)]],
    constant float&      eps                 [[buffer(8)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_partials[8];
    threadgroup float tg_r;
    threadgroup float tg_h[kMHCMixDim];

    mhc_compute_mappings_impl(
        x, mapping_proj, alpha, bias,
        out_h_pre, out_h_post, out_h_res,
        tg_idx, sinkhorn_iterations, eps,
        lid, sg, lane, tg_partials, tg_r, tg_h);
}

kernel void mhc_aggregate(
    device const half* x       [[buffer(0)]], // [T, 8192]
    device const half* h_pre   [[buffer(1)]], // [T, 4]
    device half*       out     [[buffer(2)]], // [T, 2048]
    constant uint&     T       [[buffer(3)]],
    uint               tid     [[thread_position_in_grid]]
) {
    if (tid >= T * kMHCDim) return;
    const uint t = tid / kMHCDim;
    const uint d = tid % kMHCDim;

    device const half* x_tok = x + t * kMHCWide;
    device const half* hp = h_pre + t * kMHCStreams;

    const float sum = fma(float(x_tok[d]), float(hp[0]),
                      fma(float(x_tok[kMHCDim + d]), float(hp[1]),
                      fma(float(x_tok[2u * kMHCDim + d]), float(hp[2]),
                          float(x_tok[3u * kMHCDim + d]) * float(hp[3]))));
    out[tid] = half(sum);
}

kernel void mhc_expand_and_mix(
    device const half* layer_out    [[buffer(0)]], // [T, 2048]
    device const half* residual_in  [[buffer(1)]], // [T, 8192]
    device const half* h_post       [[buffer(2)]], // [T, 4]
    device const half* h_res        [[buffer(3)]], // [T, 4, 4]
    device half*       residual_out [[buffer(4)]], // [T, 8192]
    constant uint&     T            [[buffer(5)]],
    uint               tid          [[thread_position_in_grid]]
) {
    if (tid >= T * kMHCDim) return;
    const uint t = tid / kMHCDim;
    const uint d = tid % kMHCDim;

    device const half* lout = layer_out + t * kMHCDim;
    device const half* rin = residual_in + t * kMHCWide;
    device const half* hp = h_post + t * kMHCStreams;
    device const half* hr = h_res + t * (kMHCStreams * kMHCStreams);
    device half* rout = residual_out + t * kMHCWide;

    const float l = float(lout[d]);
    const float r0 = float(rin[d]);
    const float r1 = float(rin[kMHCDim + d]);
    const float r2 = float(rin[2u * kMHCDim + d]);
    const float r3 = float(rin[3u * kMHCDim + d]);

    // mixed = bmm(h_res.transpose(-1, -2), residual)
    // row s of mixed is sum_j hr[j, s] * r_j
    const float m0 = float(hr[0]) * r0 + float(hr[4]) * r1 + float(hr[8])  * r2 + float(hr[12]) * r3;
    const float m1 = float(hr[1]) * r0 + float(hr[5]) * r1 + float(hr[9])  * r2 + float(hr[13]) * r3;
    const float m2 = float(hr[2]) * r0 + float(hr[6]) * r1 + float(hr[10]) * r2 + float(hr[14]) * r3;
    const float m3 = float(hr[3]) * r0 + float(hr[7]) * r1 + float(hr[11]) * r2 + float(hr[15]) * r3;

    rout[d]                  = half(m0 + float(hp[0]) * l);
    rout[kMHCDim + d]        = half(m1 + float(hp[1]) * l);
    rout[2u * kMHCDim + d]   = half(m2 + float(hp[2]) * l);
    rout[3u * kMHCDim + d]   = half(m3 + float(hp[3]) * l);
}

template<typename WeightT>
static inline void mhc_hc_head_weights_impl(
    device const half*    x,
    device const WeightT* head_fn,
    device const float*   head_base,
    constant float&       head_scale,
    device half*          out_weights,
    uint                  t,
    float                 eps,
    uint                  lid,
    uint                  sg,
    uint                  lane,
    threadgroup float*    tg_partials,
    threadgroup float&    tg_rsqrt
) {
    device const half* x_tok = x + t * kMHCWide;

    // Step 1: Compute mean square of x_tok (8192 elements)
    float sum_sq = 0.0f;
    for (uint i = lid; i < kMHCWide; i += 256) {
        float v = float(x_tok[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) {
        tg_partials[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v = (lane < 8) ? tg_partials[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) {
            float mean_sq = v / float(kMHCWide);
            tg_rsqrt = rsqrt(mean_sq + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rsqrt_val = tg_rsqrt;

    // Step 2: 4 dot products with head_fn rows.
    // Simdgroups 0, 1, 2, 3 each compute one stream weight
    if (sg < 4) {
        device const WeightT* fn_row = head_fn + sg * kMHCWide;
        float acc = 0.0f;
        for (uint i = lane; i < kMHCWide; i += 32) {
            acc = fma(float(fn_row[i]), float(x_tok[i]), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float mix = acc * rsqrt_val;
            float w = 1.0f / (1.0f + exp(-(mix * head_scale + head_base[sg])));
            out_weights[t * 4 + sg] = half(w + eps);
        }
    }
}

kernel void mhc_hc_head_weights_bf16(
    device const half*    x          [[buffer(0)]], // [T, 8192]
    device const bfloat*  head_fn    [[buffer(1)]], // [4, 8192]
    device const float*   head_base  [[buffer(2)]], // [4]
    constant float&       head_scale [[buffer(3)]],
    device half*          out_weights[[buffer(4)]], // [T, 4]
    constant float&       eps        [[buffer(5)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_partials[8];
    threadgroup float tg_rsqrt;

    mhc_hc_head_weights_impl(
        x, head_fn, head_base, head_scale, out_weights,
        tg_idx, eps, lid, sg, lane, tg_partials, tg_rsqrt);
}

kernel void mhc_hc_head_weights_fp16(
    device const half*   x          [[buffer(0)]], // [T, 8192]
    device const half*   head_fn    [[buffer(1)]], // [4, 8192]
    device const float*  head_base  [[buffer(2)]], // [4]
    constant float&      head_scale [[buffer(3)]],
    device half*         out_weights[[buffer(4)]], // [T, 4]
    constant float&      eps        [[buffer(5)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_partials[8];
    threadgroup float tg_rsqrt;

    mhc_hc_head_weights_impl(
        x, head_fn, head_base, head_scale, out_weights,
        tg_idx, eps, lid, sg, lane, tg_partials, tg_rsqrt);
}
