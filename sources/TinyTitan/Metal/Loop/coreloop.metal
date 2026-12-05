#include <metal_stdlib>
using namespace metal;

// Looped-Qwen4's pass entry and cross-pass mixer (see CoreLoopAdapter.swift
// for the math and its reference). One threadgroup per token row; the row is
// the full hyper-connection residual, `streams` streams of `stream_dim`.
// Everything is float32 until the half result is stored.

struct CoreLoopParams {
    uint width;       // streams * stream_dim
    uint stream_dim;
    uint streams;
    uint rank;
    float eps;
};

constexpr constant uint kMaxStreams = 8;
constexpr constant uint kMaxPerThread = 32;   // width / threads
constexpr constant uint kMaxSimdgroups = 32;

static inline float bf16_to_float(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Sums one value per stream over the threadgroup; the result is in out[s].
static inline void stream_sums(thread const float *acc, uint streams,
                               threadgroup float *scratch, threadgroup float *out,
                               uint tid, uint lane, uint simd_group, uint simd_count) {
    for (uint s = 0; s < streams; ++s) {
        float v = simd_sum(acc[s]);
        if (lane == 0) { scratch[simd_group * kMaxStreams + s] = v; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < streams) {
        float total = 0.0f;
        for (uint g = 0; g < simd_count; ++g) { total += scratch[g * kMaxStreams + tid]; }
        out[tid] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// h = input . A over `inputs` values, where input k is
// `src[k] * inv_rms[stream(k)] * norm[k]` for the first `width` values and,
// when `src2` is set, the same over src2 for the next `width`. A is
// row-major [inputs, rank] bfloat16. Threads split into rank columns x
// (threads / rank) slices of the inputs; the slices are summed in order.
static inline void down_projection(device const half *src, device const half *src2,
                                   threadgroup const float *inv_rms, threadgroup const float *inv_rms2,
                                   device const float *norm, device const float *norm2,
                                   device const ushort *A, uint inputs,
                                   constant CoreLoopParams &p,
                                   threadgroup float *partial, threadgroup float *h,
                                   uint tid, uint threads) {
    const uint column = tid % p.rank;
    const uint slices = threads / p.rank;
    const uint slice = tid / p.rank;
    const uint per_slice = inputs / slices;
    float acc = 0.0f;
    for (uint k = slice * per_slice; k < (slice + 1) * per_slice; ++k) {
        float input;
        if (k < p.width) {
            input = float(src[k]) * inv_rms[k / p.stream_dim] * norm[k];
        } else {
            const uint k2 = k - p.width;
            input = float(src2[k2]) * inv_rms2[k2 / p.stream_dim] * norm2[k2];
        }
        acc = fma(input, bf16_to_float(A[k * p.rank + column]), acc);
    }
    partial[slice * p.rank + column] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.rank) {
        float total = 0.0f;
        for (uint s = 0; s < slices; ++s) { total += partial[s * p.rank + tid]; }
        h[tid] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// d = h . B, B row-major [rank, width] bfloat16; this thread's elements are
// tid + e * threads. Also returns each stream's sum of d^2 in sum_d.
static inline void up_projection(threadgroup const float *h, device const ushort *B,
                                 constant CoreLoopParams &p, thread float *d,
                                 threadgroup float *scratch, threadgroup float *sum_d,
                                 uint tid, uint threads, uint lane, uint simd_group, uint simd_count) {
    const uint per_thread = p.width / threads;
    float acc[kMaxStreams] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint e = 0; e < per_thread; ++e) {
        const uint i = tid + e * threads;
        float v = 0.0f;
        for (uint j = 0; j < p.rank; ++j) {
            v = fma(h[j], bf16_to_float(B[j * p.width + i]), v);
        }
        d[e] = v;
        acc[i / p.stream_dim] += v * v;
    }
    stream_sums(acc, p.streams, scratch, sum_d, tid, lane, simd_group, simd_count);
}

// Each stream's sum of squares of one row.
static inline void row_sums(device const half *x, constant CoreLoopParams &p,
                            threadgroup float *scratch, threadgroup float *out,
                            uint tid, uint threads, uint lane, uint simd_group, uint simd_count) {
    float acc[kMaxStreams] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = tid; i < p.width; i += threads) {
        const float v = float(x[i]);
        acc[i / p.stream_dim] += v * v;
    }
    stream_sums(acc, p.streams, scratch, out, tid, lane, simd_group, simd_count);
}

// Pass entry: out = A + gs * (norm_s(M) * rms(A) - A) + gm * d * rms(A) / rms(d),
// d = [norm_s(M), norm_a(A)] . entry_a . entry_b.
kernel void core_loop_entry(device const half *anchor [[buffer(0)]],
                            device const half *mprev [[buffer(1)]],
                            device half *out [[buffer(2)]],
                            device const float *norm_s [[buffer(3)]],
                            device const float *norm_a [[buffer(4)]],
                            device const ushort *entry_a [[buffer(5)]],
                            device const ushort *entry_b [[buffer(6)]],
                            device const float *gs [[buffer(7)]],
                            device const float *gm [[buffer(8)]],
                            constant CoreLoopParams &p [[buffer(9)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint simd_count [[simdgroups_per_threadgroup]]) {
    threadgroup float scratch[kMaxSimdgroups * kMaxStreams];
    threadgroup float sum_a[kMaxStreams], sum_m[kMaxStreams], sum_d[kMaxStreams];
    threadgroup float rms_a[kMaxStreams], inv_a[kMaxStreams], inv_m[kMaxStreams];
    threadgroup float partial[1024];
    threadgroup float h[256];

    device const half *a = anchor + row * p.width;
    device const half *m = mprev + row * p.width;
    device half *o = out + row * p.width;

    row_sums(a, p, scratch, sum_a, tid, threads, lane, simd_group, simd_count);
    row_sums(m, p, scratch, sum_m, tid, threads, lane, simd_group, simd_count);
    if (tid < p.streams) {
        const float mean_a = sum_a[tid] / float(p.stream_dim);
        const float mean_m = sum_m[tid] / float(p.stream_dim);
        rms_a[tid] = sqrt(mean_a + p.eps);
        inv_a[tid] = rsqrt(mean_a + p.eps);
        inv_m[tid] = rsqrt(mean_m + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    down_projection(m, a, inv_m, inv_a, norm_s, norm_a, entry_a, 2 * p.width, p,
                    partial, h, tid, threads);
    float d[kMaxPerThread];
    up_projection(h, entry_b, p, d, scratch, sum_d, tid, threads, lane, simd_group, simd_count);

    const uint per_thread = p.width / threads;
    for (uint e = 0; e < per_thread; ++e) {
        const uint i = tid + e * threads;
        const uint s = i / p.stream_dim;
        const float rms_d = sqrt(sum_d[s] / float(p.stream_dim) + p.eps);
        const float af = float(a[i]);
        const float ns = float(m[i]) * inv_m[s] * norm_s[i];
        const float s_hat = ns * rms_a[s];
        const float delta = d[e] * (rms_a[s] / rms_d);
        o[i] = half(af + gs[i] * (s_hat - af) + gm[i] * delta);
    }
}

// Cross-pass mixer, in place on x: x = opd * x + gamma * d * rms(x) / rms(d),
// d = norm(M) . mix_a . mix_b.
kernel void core_loop_mixer(device half *x [[buffer(0)]],
                            device const half *mprev [[buffer(1)]],
                            device const float *norm [[buffer(2)]],
                            device const ushort *mix_a [[buffer(3)]],
                            device const ushort *mix_b [[buffer(4)]],
                            device const float *gamma [[buffer(5)]],
                            device const float *opd [[buffer(6)]],
                            constant CoreLoopParams &p [[buffer(7)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint simd_count [[simdgroups_per_threadgroup]]) {
    threadgroup float scratch[kMaxSimdgroups * kMaxStreams];
    threadgroup float sum_x[kMaxStreams], sum_m[kMaxStreams], sum_d[kMaxStreams];
    threadgroup float rms_x[kMaxStreams], inv_m[kMaxStreams];
    threadgroup float partial[1024];
    threadgroup float h[256];

    device half *xr = x + row * p.width;
    device const half *m = mprev + row * p.width;

    row_sums(xr, p, scratch, sum_x, tid, threads, lane, simd_group, simd_count);
    row_sums(m, p, scratch, sum_m, tid, threads, lane, simd_group, simd_count);
    if (tid < p.streams) {
        rms_x[tid] = sqrt(sum_x[tid] / float(p.stream_dim) + p.eps);
        inv_m[tid] = rsqrt(sum_m[tid] / float(p.stream_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    down_projection(m, m, inv_m, inv_m, norm, norm, mix_a, p.width, p,
                    partial, h, tid, threads);
    float d[kMaxPerThread];
    up_projection(h, mix_b, p, d, scratch, sum_d, tid, threads, lane, simd_group, simd_count);

    const uint per_thread = p.width / threads;
    for (uint e = 0; e < per_thread; ++e) {
        const uint i = tid + e * threads;
        const uint s = i / p.stream_dim;
        const float rms_d = sqrt(sum_d[s] / float(p.stream_dim) + p.eps);
        const float xf = float(xr[i]);
        const float delta = d[e] * (rms_x[s] / rms_d);
        xr[i] = half(opd[i] * xf + gamma[i] * delta);
    }
}
