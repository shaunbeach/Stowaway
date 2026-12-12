// DFlash2 drafter kernels (docs/plan-dflash.md, "The forward pass").
//
// Compiled as its own module (`MetalContext.moduleLibrary(module: "dflash")`)
// the first time a drafter is loaded, so a server without one never pays for
// it. Activations between kernels are fp16 except the block residual, which
// stays fp32 across the five layers; every reduction accumulates in fp32.
// Matrices are the drafter's 8-bit affine group-64 rows (bf16 scale and bias
// per group), and the target's 8-bit embedding and head use the same layout.

#include <metal_stdlib>
using namespace metal;

constant uint kDFlashGroup = 64;

// ---------------------------------------------------------------------------
// Taps

/// Copies the target's block input for one tap layer (`src`, `rows` x `D`,
/// positions `start…start+rows-1`) into the tap ring at column `tap * D` of
/// slot `position % ring`. A row a later row of the same call would overwrite
/// is skipped, so a chunk longer than the ring leaves its last `ring` rows.
kernel void dflash_tap_copy(
    device const half* src       [[buffer(0)]],
    device half*       taps      [[buffer(1)]],
    constant uint&     D         [[buffer(2)]],
    constant uint&     tap       [[buffer(3)]],
    constant uint&     tapCount  [[buffer(4)]],
    constant uint&     start     [[buffer(5)]],
    constant uint&     ring      [[buffer(6)]],
    constant uint&     rows      [[buffer(7)]],
    uint2              gid       [[thread_position_in_grid]])
{
    const uint d = gid.x, r = gid.y;
    if (d >= D || r >= rows || r + ring < rows) return;
    const uint slot = (start + r) % ring;
    taps[(ulong)slot * tapCount * D + tap * D + d] = src[(ulong)r * D + d];
}

// ---------------------------------------------------------------------------
// Matrices: up to 8 rows against an 8-bit affine matrix

/// `Y[t][n] = Σ_k X[t][k] · (q[n][k] · scale[n][k/64] + bias[n][k/64])` for
/// `T <= 8` rows. One simdgroup an output row; each lane reads 8 consecutive
/// weights a step, so a group of 64 is 8 lanes. `X` rows are `xStride`
/// halves apart and `Y` rows `yStride` elements apart.
template <typename OutT>
inline void dflash_gemv8_body(
    device const uchar*  W, device const bfloat* scales, device const bfloat* biases,
    device const half* X, device OutT* Y,
    uint T, uint N, uint K, uint xStride, uint yStride,
    uint n, uint lane)
{
    if (n >= N) return;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint groups = K / kDFlashGroup;
    device const uchar* row = W + (ulong)n * K;
    for (uint k0 = lane * 8; k0 < K; k0 += 256) {
        const uint g = k0 / kDFlashGroup;
        const float s = float(scales[(ulong)n * groups + g]);
        const float b = float(biases[(ulong)n * groups + g]);
        const uchar4 qa = *(device const uchar4*)(row + k0);
        const uchar4 qb = *(device const uchar4*)(row + k0 + 4);
        float w[8] = {float(qa.x) * s + b, float(qa.y) * s + b, float(qa.z) * s + b, float(qa.w) * s + b,
                      float(qb.x) * s + b, float(qb.y) * s + b, float(qb.z) * s + b, float(qb.w) * s + b};
        for (uint t = 0; t < 8; ++t) {
            if (t >= T) break;
            device const half* x = X + (ulong)t * xStride + k0;
            const half4 xa = *(device const half4*)x;
            const half4 xb = *(device const half4*)(x + 4);
            acc[t] += w[0] * float(xa.x) + w[1] * float(xa.y) + w[2] * float(xa.z) + w[3] * float(xa.w)
                    + w[4] * float(xb.x) + w[5] * float(xb.y) + w[6] * float(xb.z) + w[7] * float(xb.w);
        }
    }
    for (uint t = 0; t < 8; ++t) {
        if (t >= T) break;
        const float total = simd_sum(acc[t]);
        if (lane == 0) Y[(ulong)t * yStride + n] = OutT(total);
    }
}

kernel void dflash_gemv8_f16(
    device const uchar*  W [[buffer(0)]], device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]], device const half* X [[buffer(3)]],
    device half* Y [[buffer(4)]], constant uint& T [[buffer(5)]], constant uint& N [[buffer(6)]],
    constant uint& K [[buffer(7)]], constant uint& xStride [[buffer(8)]], constant uint& yStride [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]])
{
    dflash_gemv8_body<half>(W, scales, biases, X, Y, T, N, K, xStride, yStride, tg * sgs + sg, lane);
}

kernel void dflash_gemv8_f32(
    device const uchar*  W [[buffer(0)]], device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]], device const half* X [[buffer(3)]],
    device float* Y [[buffer(4)]], constant uint& T [[buffer(5)]], constant uint& N [[buffer(6)]],
    constant uint& K [[buffer(7)]], constant uint& xStride [[buffer(8)]], constant uint& yStride [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]])
{
    dflash_gemv8_body<float>(W, scales, biases, X, Y, T, N, K, xStride, yStride, tg * sgs + sg, lane);
}

/// The target's 8-bit embedding rows for `tokens`, dequantized to fp32.
kernel void dflash_embed8_f32(
    device const uchar*  table  [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const uint*   tokens [[buffer(3)]],
    device float*        out    [[buffer(4)]],
    constant uint&       D      [[buffer(5)]],
    uint2                gid    [[thread_position_in_grid]])
{
    const uint d = gid.x, t = gid.y;
    if (d >= D) return;
    const ulong id = tokens[t];
    const uint groups = D / kDFlashGroup;
    const float s = float(scales[id * groups + d / kDFlashGroup]);
    const float b = float(biases[id * groups + d / kDFlashGroup]);
    out[(ulong)t * D + d] = float(table[id * D + d]) * s + b;
}

// ---------------------------------------------------------------------------
// Norms, conv, activation

/// RMSNorm of fp32 rows (the residual) with an fp32 weight, to fp16.
/// One threadgroup a row. `rowOffset` skips leading rows of `x` and `out`
/// (the final norm runs on block rows 1…B-1 only).
template <typename InT>
inline void dflash_rmsnorm_body(device const InT* x, device const float* w, device half* out,
                                uint D, float eps, uint row, uint tid, uint threads,
                                threadgroup float* partial)
{
    device const InT* xr = x + (ulong)row * D;
    float sum = 0;
    for (uint d = tid; d < D; d += threads) { const float v = float(xr[d]); sum += v * v; }
    sum = simd_sum(sum);
    if ((tid & 31u) == 0) partial[tid / 32u] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = tid < (threads + 31u) / 32u ? partial[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(partial[0] / float(D) + eps);
    for (uint d = tid; d < D; d += threads) out[(ulong)row * D + d] = half(float(xr[d]) * scale * w[d]);
}

kernel void dflash_rmsnorm_f32in(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device half* out [[buffer(2)]],
    constant uint& D [[buffer(3)]], constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    threadgroup float partial[32];
    dflash_rmsnorm_body<float>(x, w, out, D, eps, row, tid, threads, partial);
}

kernel void dflash_rmsnorm_f16in(
    device const half* x [[buffer(0)]], device const float* w [[buffer(1)]], device half* out [[buffer(2)]],
    constant uint& D [[buffer(3)]], constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    threadgroup float partial[32];
    dflash_rmsnorm_body<half>(x, w, out, D, eps, row, tid, threads, partial);
}

/// Per-head RMSNorm (`w` over the head's `hd` values) then NeoX rope at
/// position `posBase + row`, in place on `x` (`rows` x `heads` x `hd`).
/// One threadgroup a (row, head); thread `i` owns the pair `(i, i + hd/2)`.
kernel void dflash_head_norm_rope(
    device half*        x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    constant uint&      heads   [[buffer(2)]],
    constant uint&      hd      [[buffer(3)]],
    constant uint&      posBase [[buffer(4)]],
    constant float&     theta   [[buffer(5)]],
    constant float&     eps     [[buffer(6)]],
    uint2               tg      [[threadgroup_position_in_grid]],
    uint                i       [[thread_index_in_threadgroup]])
{
    threadgroup float partial[32];
    const uint head = tg.x, row = tg.y, half_d = hd / 2u;
    device half* v = x + ((ulong)row * heads + head) * hd;
    const float a = i < half_d ? float(v[i]) : 0.0f;
    const float b = i < half_d ? float(v[i + half_d]) : 0.0f;
    float sum = simd_sum(a * a + b * b);
    if ((i & 31u) == 0) partial[i / 32u] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0) {
        float total = 0;
        for (uint s = 0; s < (hd / 2u + 31u) / 32u; ++s) total += partial[s];
        partial[31] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= half_d) return;
    const float scale = rsqrt(partial[31] / float(hd) + eps);
    const float x1 = a * scale * w[i], x2 = b * scale * w[i + half_d];
    const float inv_freq = precise::pow(theta, -float(2u * i) / float(hd));
    const float angle = float(posBase + row) * inv_freq;
    const float c = precise::cos(angle), s = precise::sin(angle);
    v[i] = half(x1 * c - x2 * s);
    v[i + half_d] = half(x2 * c + x1 * s);
}

/// The drafter's grouped dynamic conv along block positions, one side:
/// `out[t][d] = Σ_tap (base[side][tap][d] + dyn[t][side][tap][d / group]) · x[t - tap][d]`
/// with nothing read across the block start. `dyn` rows are
/// `2 · taps · (D / group)` wide. `ADD` adds into the fp32 residual instead
/// of writing fp16; its input is a sublayer output, which is fp32 because it
/// does not fit fp16 (the MLP's reaches 9e4, the residual 7e6).
template <bool ADD, typename InT>
inline void dflash_conv_body(device const InT* x, device const float* base, device const half* dyn,
                             device half* outH, device float* outF,
                             uint D, uint group, uint taps, uint side, uint t, uint d)
{
    const uint G = D / group, g = d / group;
    device const half* dr = dyn + (ulong)t * 2u * taps * G + side * taps * G;
    float acc = 0;
    for (uint tap = 0; tap < taps; ++tap) {
        if (tap > t) break;
        const float coef = base[(side * taps + tap) * D + d] + float(dr[tap * G + g]);
        acc += coef * float(x[(ulong)(t - tap) * D + d]);
    }
    if (ADD) outF[(ulong)t * D + d] += acc; else outH[(ulong)t * D + d] = half(acc);
}

kernel void dflash_conv_f16(
    device const half* x [[buffer(0)]], device const float* base [[buffer(1)]], device const half* dyn [[buffer(2)]],
    device half* out [[buffer(3)]], constant uint& D [[buffer(4)]], constant uint& group [[buffer(5)]],
    constant uint& taps [[buffer(6)]], constant uint& side [[buffer(7)]], uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= D) return;
    dflash_conv_body<false, half>(x, base, dyn, out, nullptr, D, group, taps, side, gid.y, gid.x);
}

kernel void dflash_conv_add_f32(
    device const float* x [[buffer(0)]], device const float* base [[buffer(1)]], device const half* dyn [[buffer(2)]],
    device float* residual [[buffer(3)]], constant uint& D [[buffer(4)]], constant uint& group [[buffer(5)]],
    constant uint& taps [[buffer(6)]], constant uint& side [[buffer(7)]], uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= D) return;
    dflash_conv_body<true, float>(x, base, dyn, nullptr, residual, D, group, taps, side, gid.y, gid.x);
}

kernel void dflash_swiglu(
    device const half* gate [[buffer(0)]], device const half* up [[buffer(1)]], device half* out [[buffer(2)]],
    constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    const float g = float(gate[i]);
    out[i] = half(g / (1.0f + exp(-g)) * float(up[i]));
}

// ---------------------------------------------------------------------------
// Block attention

/// Block query `i` (position `p + i`, head `h`) over the context ring's keys
/// at positions `[max(0, p + i - (window - 1)), p)` and the block's own keys
/// `p…p+i` (causal). GQA: query head `h` reads key head `h / (H / KV)`.
/// `hd` is 128: each of a simdgroup's 32 lanes owns 4 dimensions, and the 8
/// simdgroups of the threadgroup take every 8th key, merged at the end.
kernel void dflash_block_attention(
    device const half* q       [[buffer(0)]],
    device const half* kb      [[buffer(1)]],
    device const half* vb      [[buffer(2)]],
    device const half* ringK   [[buffer(3)]],
    device const half* ringV   [[buffer(4)]],
    device half*       out     [[buffer(5)]],
    constant uint&     p       [[buffer(6)]],
    constant uint&     window  [[buffer(7)]],
    constant uint&     ring    [[buffer(8)]],
    constant uint&     H       [[buffer(9)]],
    constant uint&     KV      [[buffer(10)]],
    uint2              tg      [[threadgroup_position_in_grid]],
    uint               sg      [[simdgroup_index_in_threadgroup]],
    uint               lane    [[thread_index_in_simdgroup]],
    uint               tid     [[thread_index_in_threadgroup]])
{
    constexpr uint hd = 128, SG = 8;
    threadgroup float tm[SG], tl[SG];
    threadgroup float tacc[SG][hd];
    const uint h = tg.x, i = tg.y, kvh = h / (H / KV);
    const float scale = rsqrt(float(hd));
    device const half* qr = q + ((ulong)i * H + h) * hd + lane * 4;
    const float4 qv = float4(*(device const half4*)qr) * scale;
    const uint qpos = p + i;
    const uint lo = qpos + 1 > window ? qpos + 1 - window : 0;
    const uint ctx = p - min(lo, p);
    const uint total = ctx + i + 1;
    float m = -INFINITY, l = 0;
    float4 acc = 0;
    for (uint j = sg; j < total; j += SG) {
        device const half* kr;
        device const half* vr;
        if (j < ctx) {
            const ulong slot = (lo + j) % ring;
            kr = ringK + (slot * KV + kvh) * hd;
            vr = ringV + (slot * KV + kvh) * hd;
        } else {
            const ulong b = j - ctx;
            kr = kb + (b * KV + kvh) * hd;
            vr = vb + (b * KV + kvh) * hd;
        }
        const float4 kv4 = float4(*(device const half4*)(kr + lane * 4));
        const float s = simd_sum(dot(qv, kv4));
        const float mNew = max(m, s);
        const float corr = exp(m - mNew);
        const float e = exp(s - mNew);
        l = l * corr + e;
        acc = acc * corr + e * float4(*(device const half4*)(vr + lane * 4));
        m = mNew;
    }
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    for (uint c = 0; c < 4; ++c) tacc[sg][lane * 4 + c] = acc[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < hd) {
        float M = -INFINITY;
        for (uint s = 0; s < SG; ++s) M = max(M, tm[s]);
        float L = 0, A = 0;
        for (uint s = 0; s < SG; ++s) {
            if (tl[s] == 0) continue;
            const float f = exp(tm[s] - M);
            L += tl[s] * f;
            A += tacc[s][tid] * f;
        }
        out[((ulong)i * H + h) * hd + tid] = half(A / L);
    }
}

// ---------------------------------------------------------------------------
// Candidates

inline bool dflash_better(float av, uint ai, float bv, uint bi) {
    return av > bv || (av == bv && ai < bi);
}

/// The 16 largest of each fp32 row of `logits` (`rows` x `V`), sorted
/// descending, ties to the lower id. One threadgroup of 128 a row: each
/// thread keeps a sorted list of its stride's best 16, and thread 0 merges.
kernel void dflash_top16(
    device const float* logits [[buffer(0)]],
    device uint*        ids    [[buffer(1)]],
    device float*       vals   [[buffer(2)]],
    constant uint&      V      [[buffer(3)]],
    uint                row    [[threadgroup_position_in_grid]],
    uint                tid    [[thread_index_in_threadgroup]])
{
    constexpr uint K = 16, T = 128;
    threadgroup float tv[T * K];
    threadgroup uint  ti[T * K];
    threadgroup uchar head[T];
    float v[K]; uint id[K];
    for (uint k = 0; k < K; ++k) { v[k] = -INFINITY; id[k] = 0xFFFFFFFFu; }
    device const float* r = logits + (ulong)row * V;
    for (uint j = tid; j < V; j += T) {
        const float x = r[j];
        if (!dflash_better(x, j, v[K - 1], id[K - 1])) continue;
        uint k = K - 1;
        while (k > 0 && dflash_better(x, j, v[k - 1], id[k - 1])) { v[k] = v[k - 1]; id[k] = id[k - 1]; --k; }
        v[k] = x; id[k] = j;
    }
    for (uint k = 0; k < K; ++k) { tv[tid * K + k] = v[k]; ti[tid * K + k] = id[k]; }
    head[tid] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    for (uint out = 0; out < K; ++out) {
        uint best = 0;
        float bv = -INFINITY; uint bi = 0xFFFFFFFFu;
        for (uint t = 0; t < T; ++t) {
            if (head[t] >= K) continue;
            const float cv = tv[t * K + head[t]];
            const uint ci = ti[t * K + head[t]];
            if (dflash_better(cv, ci, bv, bi)) { bv = cv; bi = ci; best = t; }
        }
        head[best] += 1;
        ids[(ulong)row * K + out] = bi;
        vals[(ulong)row * K + out] = bv;
    }
}
