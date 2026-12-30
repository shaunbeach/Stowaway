// shortconv.metal -- LFM2's double-gated short convolution (mask-3 layers).
//
//   [B | C | x] = in_proj(h)                 (the GEMV before this kernel)
//   Bx          = B * x
//   conv[t]     = sum_k w[c, k] * Bx[t - (K-1) + k]     depthwise, causal
//   y           = C * conv                    (out_proj follows this kernel)
//
// The state is the last K-1 values of Bx per channel, fp32, oldest first:
// state[j * D + c] for j in [0, K-1). Tap k of the kernel is w[c * K + k]
// (MLX's [channels, K, 1] layout), so tap K-1 multiplies the current token.

#include <metal_stdlib>
using namespace metal;

// One token of one sequence: one thread per channel.
kernel void shortconv_decode(
    device const half*   bcx    [[buffer(0)]],   // [3 * D]: B, C, x
    device const bfloat* w      [[buffer(1)]],   // [D, K]
    device float*        state  [[buffer(2)]],   // [K - 1, D]
    device half*         y      [[buffer(3)]],   // [D]
    constant uint&       D      [[buffer(4)]],
    constant uint&       K      [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= D) return;
    const float bx = float(bcx[c]) * float(bcx[2u * D + c]);
    device const bfloat* wc = w + c * K;
    float acc = float(wc[K - 1u]) * bx;
    for (uint j = 0; j + 1u < K; ++j) {
        acc = fma(float(wc[j]), state[j * D + c], acc);
    }
    for (uint j = 0; j + 2u < K; ++j) {
        state[j * D + c] = state[(j + 1u) * D + c];
    }
    if (K > 1u) {
        state[(K - 2u) * D + c] = bx;
    }
    y[c] = half(float(bcx[D + c]) * acc);
}

// A prefill chunk of T tokens for one sequence: one thread per channel walks
// the chunk in order, carrying the state in registers, and stores it back at
// the end. `y` rows are `y_stride` apart.
kernel void shortconv_prefill(
    device const half*   bcx      [[buffer(0)]],   // [T, 3 * D]
    device const bfloat* w        [[buffer(1)]],   // [D, K]
    device float*        state    [[buffer(2)]],   // [K - 1, D]
    device half*         y        [[buffer(3)]],   // [T, y_stride]
    constant uint&       D        [[buffer(4)]],
    constant uint&       K        [[buffer(5)]],
    constant uint&       T        [[buffer(6)]],
    constant uint&       y_stride [[buffer(7)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= D || K > 8u || K == 0u) return;
    float taps[8];
    float window[8];
    for (uint k = 0; k < K; ++k) taps[k] = float(w[c * K + k]);
    for (uint j = 0; j + 1u < K; ++j) window[j] = state[j * D + c];
    for (uint t = 0; t < T; ++t) {
        device const half* row = bcx + t * 3u * D;
        const float bx = float(row[c]) * float(row[2u * D + c]);
        float acc = taps[K - 1u] * bx;
        for (uint j = 0; j + 1u < K; ++j) acc = fma(taps[j], window[j], acc);
        for (uint j = 0; j + 2u < K; ++j) window[j] = window[j + 1u];
        if (K > 1u) window[K - 2u] = bx;
        y[t * y_stride + c] = half(float(row[D + c]) * acc);
    }
    for (uint j = 0; j + 1u < K; ++j) state[j * D + c] = window[j];
}
