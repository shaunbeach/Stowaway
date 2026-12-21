# Plan: RecursiveSI Flint 40B-A2.5B

**Status: implemented in November 2026, not supported.** The kernels, the
runtime family (`FlintFamily.swift`), the tool-call parser and the converter
(`tools/prepare_flint.py`) are in the tree. The model has no golden baseline and
no published quality or speed measurements, so it is not in the README's list of
supported models. The text below is the plan as it was written; the checklist at
the end was not kept up to date.

This document details the step-by-step engineering plan to add **RecursiveSI/flint** (`model_type: "flint"`, `FlintForCausalLM`, ~39.8B total / ~2.5B active parameters) as a first-class supported model family in Stowaway.

It covers the architecture's requirements, the kernel and runtime changes, the tokenizer, and the conversion pipeline.

---

## 1. Architectural Overview & Technical Specifications

### 1.1 Model Identity & Hyperparameters
- **Hugging Face Repository:** `RecursiveSI/flint`
- **Total Parameters:** ~39.8 Billion
- **Active Parameters per Token:** ~2.5 Billion
- **Model Type:** `"flint"` (`FlintForCausalLM`)
- **Layers ($L$):** 49 total
  - **Dense SwiGLU MLP Layers:** 2 leading layers (`mlp_only_layers: [0, 1]`) with intermediate size $6144$.
  - **MoE Layers:** 47 layers ($2 \le L \le 48$) with 256 routed experts (intermediate size $512$, top-6 routing) **plus** 1 ungated shared expert (intermediate size $1024$).
- **Hidden Dimension ($D$):** $2048$
- **Attention Configuration:**
  - Query heads: $32$ ($q_{\text{dim}} = 32 \times 128 = 4096$)
  - Key/Value heads: $4$ ($kv_{\text{dim}} = 4 \times 128 = 512$)
  - Head dimension: $128$
  - Query projection: Ungated ($4096 \times 2048$, unlike Qwen's $2 \times q_{\text{dim}}$ gated Q)
  - Attention Output Gate: None (`attnOutputGate = false`)
  - Normalization: Per-head Q-RMSNorm and K-RMSNorm (`q_norm`, `k_norm` dimension $128$, $\epsilon = 10^{-6}$).
  - V-Normalization: **None** (`attentionLeavesVUnnormalized = true`, V passes unnormalized).
- **Hybrid Attention Pattern:**
  - **Sliding-Window Attention (SWA):** 35 layers with `sliding_window: 513` (current token + 512 preceding tokens). Layer mask value `0`.
  - **Full Attention:** 14 layers (`[0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48]`). Layer mask value `1`.
- **Positional Encoding (RoPE vs. NoPE):**
  - **SWA Layers (35 layers):** Full NeoX RoPE ($\theta = 10,000.0$, all 64 pairs rotated).
  - **Full Attention Layers (14 layers):** **NoPE** (No Positional Encoding). Rotated pairs = 0 (`no_rope_layer_indices: [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48]`).
- **Attention Softmax Mechanism:**
  - **Learned Attention Sinks:** Every attention layer ($0 \le L \le 48$) carries `self_attn.softmax_offset` of shape `[32]` (BF16, one scalar per query head). The sink logit is added to the softmax denominator without contributing a value vector:
    $$\text{out}_h = \frac{\sum_{p} \exp(s_p - m_h) V_p}{\exp(\text{sink}_h - m_h) + \sum_{p} \exp(s_p - m_h)} \quad \text{where } m_h = \max\left(\text{sink}_h, \max_{p} s_p\right)$$
- **MoE Routing & Activation:**
  - **Router Scoring:** Sigmoid scoring: $\text{scores} = \sigma(\text{logits})$.
  - **Expert Selection:** Top-6 selection on $\text{scores} + \text{expert\_bias}$.
  - **Probability Normalization:** Top-6 probabilities renormalized:
    $$w_i = \frac{\text{scores}_i}{\sum_{j \in \text{top-}6} \text{scores}_j + \epsilon}$$
  - **Router Bias Tensor:** Checkpoint omits `mlp.gate.expert_bias` (defaults to zeros).
- **Vocabulary & Head:**
  - Vocab size: $150,144$
  - LM Head: **Untied** (`lm_head.weight` is separate from `model.embed_tokens.weight`).
- **RMSNorm Formulation:**
  - Standard RMSNorm weights initialized around $1.0$ (standard Hugging Face format), **not** zero-centered $(1 + w)$.

---

### 1.2 Comparison Matrix: Flint vs. Qwen 3.5/3.6 35B-A3B vs. LFM2 MoE

| Architectural Feature | Qwen 3.5 / 3.6 35B-A3B (`qwen36`) | LiquidAI LFM2 MoE (`lfm2moe`) | RecursiveSI Flint (`flint`) | Stowaway Engine Status |
| :--- | :--- | :--- | :--- | :--- |
| **Total Layers** | 40 | 32 | **49** | Mask values `0` (SWA) and `1` (Full) exist |
| **Layer Mixing** | 30 GDN + 10 Full Attn | 24 Short-Conv + 8 Full Attn | **35 SWA + 14 Full Attn** (No linear/conv) | Pure attention hybrid |
| **Leading Dense Layers** | 0 | 2 (`intermediate: 11,776`) | **2** (`intermediate: 6144`) | `numDenseLayers: 2` exists; needs dual FFN width |
| **MoE Routing** | Top-8 Softmax over 256 | Top-4 Sigmoid over 64 | **Top-6 Sigmoid over 256** | `routerSigmoidBias` & top-k kernels exist |
| **Shared Expert** | Interm $512$, **Gated** | None on MoE layers | **Interm $1024$, Ungated** (summed) | `sharedExpertGated = false` exists |
| **Attention Projections** | 16 Q / 2 KV, $d_h=256$, gated Q ($2 \times q_{\text{dim}}$) | 32 Q / 8 KV, $d_h=64$, ungated | **32 Q / 4 KV, $d_h=128$, ungated** | Ungated Q exists (`attnOutputGate = false`) |
| **Positional Encoding** | Partial RoPE ($0.25$) on Full | RoPE on Full, conv on rest | **RoPE on SWA, NoPE on Full** | Needs $RP=0$ support in epilogues |
| **Attention Sinks** | None | None | **Learned per-head `softmax_offset`** | **New kernel feature required** |
| **Sliding Window** | None | None | **$513$ tokens** | SWA ring buffer exists |
| **V-Normalization** | Unnormalized | Unnormalized | **Unnormalized** | Supported |
| **RMSNorm Offset** | Zero-centered $(1+w)$ | Standard $w$ | **Standard $w$** | Supported (bypass $1.0$ addition) |
| **Token Protocol** | ChatML | ChatML + Pythonic tools | **Flint custom roles + GLM-4.7 XML tools** | **New dialect & parser required** |

---

### 1.3 Memory Fit on 16 GB MacBook Air M4 (Fanless)

- **Resident Weights (4-bit Affine Quantization, Group Size 64):**
  - `embed_tokens` ($150,144 \times 2048$): ~165 MB
  - `lm_head` ($150,144 \times 2048$): ~165 MB
  - 49 Attention blocks ($q: 4096 \times 2048$, $k,v: 512 \times 2048$, $o: 2048 \times 4096$): ~480 MB
  - 2 Leading Dense MLPs ($6144 \times 2048 \times 3 \times 2$): ~40 MB
  - 47 Shared Experts ($1024 \times 2048 \times 3 \times 47$): ~155 MB
  - 47 Routers in BF16 ($256 \times 2048 \times 47$): ~48 MB
  - Norms and `softmax_offset` in BF16: ~1 MB
  - **Total Resident Model Footprint:** **~1.1 to 1.3 GB**
- **KV Cache Footprint:**
  - 35 SWA layers: Fixed ring buffer of $641$ tokens ($513 + 128$) $\times 4 \text{ heads} \times 128 \times 2 \text{ bytes (FP16)} \times 2 (\text{K,V}) \approx 45 \text{ MB}$.
  - 14 Full Attention layers: $14 \times 4 \times 128 \times 2 \times 2 = 28 \text{ KiB per token}$.
  - At $32\text{k}$ context: $14 \text{ layers} \times 32,768 \times 28 \text{ KiB} \approx 917 \text{ MB}$.
- **Routed Expert Storage (SSD Streaming):**
  - Expert dimensions: $512 \times 2048 \times 3$ weights = $3.145 \times 10^6$ parameters.
  - 4-bit quantized size per expert: $\approx 1.69\text{ MB}$ (padded to $1.70\text{ MB}$ 16-page alignment).
  - Total packed routed experts (47 layers $\times 256$ experts): **$\approx 20.4\text{ GB}$ on disk**.
  - Top-6 demand: $47 \times 6 = 282$ expert evaluations per token (compared to $40 \times 8 = 320$ on Qwen 3.6 35B), reducing SSD read volume by **~12%** per token.

---

## 2. Phase 1: Metal Shader Kernels

### 2.1 Decode Attention Combine Kernel (`attention.metal`)
**File:** `sources/TinyTitan/Metal/Attention/attention.metal`

In the two-pass decode attention implementation, Pass 1 computes un-normalized partial sums $(m_c, d_c, o_c)$ across sequence chunks. Pass 2 (`attention_decode_combine`) merges these partial sums.

Because Flint's learned attention sink is a logit added only to the softmax denominator without contributing to the value accumulator, **Pass 1 kernels (`attention_decode_partial`, `attention_decode_partial_simd`, `attention_decode_partial_gqa`) do not need modification**. The sink logit is integrated entirely inside `attention_decode_combine`.

#### Mathematical Formulation:
$$m_{\text{glob}} = \max\left(\max_{c} m_c, \text{sink}_{q}\right)$$
$$D = \exp\left(\text{sink}_{q} - m_{\text{glob}}\right) + \sum_{c} d_c \exp\left(m_c - m_{\text{glob}}\right)$$
$$\text{out}_{q}[i] = \frac{1}{D} \sum_{c} o_c[i] \exp\left(m_c - m_{\text{glob}}\right)$$

#### Kernel Modification:
In `attention.metal`, update `attention_decode_combine` signature and implementation:

```metal
[[kernel, max_total_threads_per_threadgroup(kAttnThreads)]]
void attention_decode_combine(
    device const float* m_in           [[buffer(0)]],    // [num_q_heads * num_chunks]
    device const float* d_in           [[buffer(1)]],
    device const float* o_in           [[buffer(2)]],    // [num_q_heads * num_chunks * head_dim]
    device       half*  out            [[buffer(3)]],    // [num_q_heads * head_dim]
    constant     uint&  head_dim       [[buffer(4)]],
    constant     uint&  num_chunks     [[buffer(5)]],
    device const bfloat* softmax_offset [[buffer(6)]],   // [num_q_heads] or nullable
    constant     uint&  use_sink       [[buffer(7)]],    // 1 if softmax_offset is valid, 0 otherwise
    uint tg_id           [[threadgroup_position_in_grid]],
    uint lid             [[thread_position_in_threadgroup]],
    uint lsize           [[threads_per_threadgroup]]
) {
    const uint HD = attn_fc_head_dim(head_dim);
    const uint NC = attn_fc_num_chunks(num_chunks);
    const uint q_head = tg_id;
    device const float* m_row  = m_in + uint(q_head) * NC;
    device const float* d_row  = d_in + uint(q_head) * NC;
    device const float* o_base = o_in + uint(q_head) * NC * HD;

    float m_glob = -INFINITY;
    for (uint c = 0; c < NC; ++c) { m_glob = max(m_glob, m_row[c]); }

    float sink_val = -INFINITY;
    if (use_sink != 0 && softmax_offset != nullptr) {
        sink_val = float(softmax_offset[q_head]);
        m_glob = max(m_glob, sink_val);
    }

    if (m_glob == -INFINITY) {
        device half* out_row = out + uint(q_head) * HD;
        for (uint i = lid; i < HD; i += lsize) { out_row[i] = 0.0h; }
        return;
    }

    float D = 0.0f;
    if (use_sink != 0 && sink_val != -INFINITY) {
        D = attn_softmax_exp(sink_val - m_glob);
    }
    for (uint c = 0; c < NC; ++c) {
        D += d_row[c] * attn_softmax_exp(m_row[c] - m_glob);
    }
    const float inv_d = (D > 0.0f) ? (1.0f / D) : 0.0f;

    device half* out_row = out + uint(q_head) * HD;
    for (uint i = lid; i < HD; i += lsize) {
        float acc = 0.0f;
        for (uint c = 0; c < NC; ++c) {
            acc += o_base[c * HD + i] * attn_softmax_exp(m_row[c] - m_glob);
        }
        out_row[i] = half(acc * inv_d);
    }
}
```

---

### 2.2 Prefill Attention Kernels (`prefill.metal`)
**File:** `sources/TinyTitan/Metal/Prefill/prefill.metal`

Flint's prefill attention requires incorporating the learned sink into:
1. `attention_prefill_causal_flash_sgmm<128, 16>`
2. `attention_prefill_causal_tiled`
3. `attention_prefill_causal_flash_sgmm_split`

In these kernels, online softmax maintains `row_max` and `row_sum` across key blocks. At the end of the key block loop (or initialized upfront), the sink logit `sink = float(softmax_offset[qh])` must update `row_max` and `row_sum` before dividing accumulators by `row_sum`.

#### Code Modification in `attention_prefill_causal_flash_sgmm`:
```metal
    // After the block loop completes over all causal key tiles:
    if (use_sink != 0 && softmax_offset != nullptr) {
        const float sink = float(softmax_offset[qh]);
        const float new_max = max(row_max, sink);
        const float alpha = (new_max == -INFINITY) ? 1.0f : fast::exp(row_max - new_max);
        row_sum = row_sum * alpha + fast::exp(sink - new_max);
        #pragma unroll
        for (short d = 0; d < 8; ++d) {
            om[d] = om[d] * alpha;
        }
        row_max = new_max;
    }

    const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
    #pragma unroll
    for (short d = 0; d < 8; ++d) {
        out_ptr[d] = half(om[d] * inv_sum);
    }
```

#### Code Modification in `attention_prefill_causal_tiled`:
```metal
    // At line 1505 in prefill.metal, fold sink into online softmax:
    if (use_sink != 0 && softmax_offset != nullptr) {
        const float sink = float(softmax_offset[qh]);
        const float new_max = max(row_max, sink);
        const float old_scale = (row_sum > 0.0f) ? fast::exp(row_max - new_max) : 0.0f;
        row_sum = row_sum * old_scale + fast::exp(sink - new_max);
        acc = acc * old_scale;
        row_max = new_max;
    }

    out_row[d] = (row_sum > 0.0f) ? half(acc / row_sum) : half(0.0f);
```

---

### 2.3 Epilogue Kernel Verification (`fused.metal`)
**File:** `sources/TinyTitan/Metal/Fusions/fused.metal`

In `fused_qkv_epilogue` (lines 153–161):
```metal
    const uint half_dim = HD / 2u;
    for (uint pair = lid; pair < half_dim; pair += lsize) {
        float x0 = float(head_tg[pair]);
        float x1 = float(head_tg[half_dim + pair]);
        if (pair < RP) {
            fused_rope_neox_pair(x0, x1, pair, HD, float(position), theta_base);
        }
        dst[pair] = half(x0);
        dst[half_dim + pair] = half(x1);
    }
```
When `RP == 0` (0 rotated pairs for NoPE on full-attention layers), `pair < RP` evaluates to `false` for every thread. The RoPE rotation is safely bypassed, preserving unrotated Q and K values without shader modification.

---

## 3. Phase 2: Swift Kernel Wrappers & Epilogues

### 3.1 Attention Combine Wrapper (`Attention.swift`)
**File:** `sources/TinyTitan/Kernels/Attention/Attention.swift`

Update `encodeDecodeCombine` to accept `softmaxOffset: MTLBuffer?`:

```swift
public func encodeDecodeCombine(
    commandBuffer: MTLCommandBuffer,
    mIn: MTLBuffer,
    dIn: MTLBuffer,
    oIn: MTLBuffer,
    out: MTLBuffer,
    headDim: UInt32,
    numQHeads: UInt32,
    numChunks: UInt32,
    softmaxOffset: MTLBuffer? = nil
) throws {
    guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
        throw MetalError.commandEncoderCreationFailed
    }
    encoder.label = "attention.decode.combine"
    encoder.setComputePipelineState(combinePSO)
    encoder.setBuffer(mIn, offset: 0, index: 0)
    encoder.setBuffer(dIn, offset: 0, index: 1)
    encoder.setBuffer(oIn, offset: 0, index: 2)
    encoder.setBuffer(out, offset: 0, index: 3)
    var hd = headDim
    var nc = numChunks
    var useSink: UInt32 = (softmaxOffset != nil) ? 1 : 0
    encoder.setBytes(&hd, length: MemoryLayout<UInt32>.size, index: 4)
    encoder.setBytes(&nc, length: MemoryLayout<UInt32>.size, index: 5)
    if let softmaxOffset {
        encoder.setBuffer(softmaxOffset, offset: 0, index: 6)
    } else {
        encoder.setBuffer(dIn, offset: 0, index: 6) // Dummy bound buffer
    }
    encoder.setBytes(&useSink, length: MemoryLayout<UInt32>.size, index: 7)

    let gridSize = MTLSize(width: Int(numQHeads), height: 1, depth: 1)
    let threadgroupSize = MTLSize(width: Int(kAttnThreads), height: 1, depth: 1)
    encoder.dispatchThreadgroups(gridSize, threadsPerThreadgroup: threadgroupSize)
    encoder.endEncoding()
}
```

---

### 3.2 Prefill Epilogue & NoPE Support (`PrefillQKVEpilogue.swift`)
**File:** `sources/TinyTitan/Kernels/Prefill/Epilogues/PrefillQKVEpilogue.swift`

Currently, `PrefillQKVEpilogue.encode` checks:
```swift
precondition(rotatedPairs > 0, "rotatedPairs must be positive")
```
Relax this precondition to support NoPE layers (`rotatedPairs == 0`), and ensure V-normalization is conditionally bypassed:

```swift
precondition(rotatedPairs >= 0, "rotatedPairs must be non-negative")
...
if rotatedPairs > 0 {
    if rotatedPairs * 2 == headDim {
        try rope.encodeProportionalNeox(...)
    } else {
        try rope.encodeNeoxSubdim(...)
    }
}
```

In `encodeNeoxSubdimNoVNorm`, update precondition from `rotaryDim > 0` to `rotaryDim >= 0`, and wrap the `rope.encodeNeoxSubdim` calls with `if rotaryDim > 0`.

---

## 4. Phase 3: Model Architecture & Manifest Configuration

### 4.1 Enums: `ModelFamily` and `RepackModelFamily`
1. **`sources/TinyTitan/Infrastructure/ModelIO/ModelTypes.swift`:**
   ```swift
   public enum ModelFamily: String, Sendable, Equatable {
       case qwen36 = "qwen36"
       case qwen36MTP = "qwen36_mtp"
       case qwen38flash = "qwen38flash"
       case qwen38flashMTP = "qwen38flash_mtp"
       case qwen35Dense = "qwen3_5_dense"
       case gemma4 = "gemma4"
       case lfm2moe = "lfm2moe"
       case flint = "flint"
   }
   ```
2. **`sources/TinyTitanRepack/Core/Format/ArchInfo.swift`:**
   ```swift
   enum RepackModelFamily: String, Sendable, Equatable {
       case qwen36 = "qwen36"
       case qwen36MTP = "qwen36_mtp"
       case qwen38flash = "qwen38flash"
       case qwen38flashMTP = "qwen38flash_mtp"
       case qwen35Dense = "qwen3_5_dense"
       case lfm2moe = "lfm2moe"
       case flint = "flint"
       ...
   }
   ```

---

### 4.2 Dual FFN Widths in `ArchConfig` (`ModelTypes.swift`)
**File:** `sources/TinyTitan/Infrastructure/ModelIO/ModelTypes.swift`

Flint requires two distinct intermediate dimensions:
1. `denseIntermediateSize = 6144` for leading dense layers ($0, 1$).
2. `intermediateSize = 1024` for the shared expert on MoE layers ($2 \le L \le 48$).

#### Add to `ArchConfig`:
```swift
public struct ArchConfig: Sendable, Equatable {
    ...
    public let intermediateSize: Int          // shared expert FFN (1024 for Flint)
    public let denseIntermediateSize: Int?    // leading dense FFN (6144 for Flint)
    public let moeIntermediateSize: Int       // routed expert FFN (512 for Flint)
    ...
```

Update initializer with `denseIntermediateSize: Int? = nil`.

#### Helper Methods on `ArchConfig`:
```swift
public func layerIntermediateSize(_ layer: Int) -> Int {
    if layerHasDenseFFN(layer) {
        return denseIntermediateSize ?? intermediateSize
    }
    return intermediateSize
}

public func layerRunsSharedStage(_ layer: Int) -> Bool {
    if family == .flint { return true }
    return family != .lfm2moe || layerHasDenseFFN(layer)
}

public var maxIntermediateSize: Int {
    max(denseIntermediateSize ?? intermediateSize, intermediateSize)
}
```

#### Preset Definition in `ModelTypes.swift`:
```swift
public static let flint_40B_A2_5B = ArchConfig(
    hiddenSize: 2048,
    intermediateSize: 1024,
    moeIntermediateSize: 512,
    numHeads: 32,
    numKVHeads: 4,
    numFullKVHeads: 4,
    headDim: 128,
    fullHeadDim: 128,
    vocabSize: 150144,
    slidingWindow: 513,
    finalLogitSoftcap: 0.0,
    ropeTheta: 10000.0,
    fullRopeTheta: 10000.0,
    partialRotaryFactor: 0.0, // 0.0 forces 0 rotated pairs on full layers
    numLayers: 49,
    numExperts: 256,
    topKExperts: 6,
    tieWordEmbeddings: false,
    attentionKEqV: true,
    hiddenActivation: "silu",
    fullAttentionLayerMask: [
        1, 1, 0, 0, 0, 1, 0, 0, 0, 1,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0,
        0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0,
        0, 1, 0, 0, 0, 1, 0, 0, 1
    ],
    family: .flint,
    attnOutputGate: false,
    sharedExpertGated: false,
    routerNormTopK: true,
    quantGroupSize: 64,
    numDenseLayers: 2,
    denseIntermediateSize: 6144,
    routerSigmoidBias: true,
    rmsNormEps: 1e-6
)
```

---

### 4.3 Manifest Serialization (`GTurboManifestV1.swift`)
**File:** `sources/TinyTitanFormat/GTurboManifestV1.swift`

Add `denseIntermediateSize: Int?` to `GTurboManifestArchV1`:

```swift
package struct GTurboManifestArchV1: Codable, Equatable, Sendable {
    ...
    package let denseIntermediateSize: Int?
    ...
```

In `init`, add `denseIntermediateSize: Int? = nil`. Codable handles optional properties gracefully, preserving backward compatibility with existing `.gturbo` manifests.

Update `ArchConfig+Manifest.swift` to map `denseIntermediateSize` between `GTurboManifestArchV1` and `ArchConfig`.

---

## 5. Phase 4: Tensor Schema & Model Loading

### 5.1 Tensor Schema Extension (`TensorSchema.swift`)
**File:** `sources/TinyTitan/Runtime/Family/TensorSchema.swift`

Add learned sink support to `TensorSchema`:
```swift
public struct TensorSchema: Sendable {
    ...
    public let softmaxOffset: @Sendable (Int) -> String
    ...
```

Add default closure `{ _ in "no_softmax_offset" }` to `TensorSchema.init`. Update `TensorSchema.schema(for:)` to return `.flint` when `family == .flint`.

---

### 5.2 Flint Family Schema (`FlintFamily.swift`)
**File:** `sources/TinyTitan/Runtime/Family/FlintFamily.swift` (New File)

```swift
import Foundation

extension TensorSchema {
    private static func flintLayer(_ layer: Int, _ suffix: String) -> String {
        "model.layers.\(layer).\(suffix)"
    }

    public static let flint = TensorSchema(
        embedding: "model.embed_tokens.weight",
        lmHead: "lm_head.weight",
        finalNorm: "model.norm.weight",
        qProj: { flintLayer($0, "self_attn.q_proj.weight") },
        kProj: { flintLayer($0, "self_attn.k_proj.weight") },
        vProj: { flintLayer($0, "self_attn.v_proj.weight") },
        oProj: { flintLayer($0, "self_attn.o_proj.weight") },
        router: { flintLayer($0, "mlp.gate.weight") },
        sharedExpertGate: { layer in
            layer < 2 ? flintLayer(layer, "mlp.gate_proj.weight")
                      : flintLayer(layer, "mlp.shared_expert.gate_proj.weight")
        },
        sharedExpertUp: { layer in
            layer < 2 ? flintLayer(layer, "mlp.up_proj.weight")
                      : flintLayer(layer, "mlp.shared_expert.up_proj.weight")
        },
        sharedExpertDown: { layer in
            layer < 2 ? flintLayer(layer, "mlp.down_proj.weight")
                      : flintLayer(layer, "mlp.shared_expert.down_proj.weight")
        },
        sharedExpertScalarGate: { _ in "flint.has_no_shared_expert_scalar_gate" },
        inputNorm: { flintLayer($0, "input_layernorm.weight") },
        postAttnNorm: { flintLayer($0, "post_attention_layernorm.weight") },
        qNorm: { flintLayer($0, "self_attn.q_norm.weight") },
        kNorm: { flintLayer($0, "self_attn.k_norm.weight") },
        gdnQKV: { _ in "flint.has_no_gdn" },
        gdnZ: { _ in "flint.has_no_gdn" },
        gdnA: { _ in "flint.has_no_gdn" },
        gdnB: { _ in "flint.has_no_gdn" },
        gdnOut: { _ in "flint.has_no_gdn" },
        gdnConv: { _ in "flint.has_no_gdn" },
        gdnALog: { _ in "flint.has_no_gdn" },
        gdnDtBias: { _ in "flint.has_no_gdn" },
        gdnNorm: { _ in "flint.has_no_gdn" },
        softmaxOffset: { flintLayer($0, "self_attn.softmax_offset") },
        routerExpertBias: { flintLayer($0, "mlp.expert_bias") }
    )
}
```

---

### 5.3 Weight Validation & Integrity Checks (`Model+Loading.swift`)
**File:** `sources/TinyTitan/Runtime/Inference/Model+Loading.swift`

Modify `validateLayerTensors` to handle:
1. **Dual Intermediate Size:** Validate layers $0..<2$ against `denseIntermediateSize` ($6144$) and layers $2..<49$ against `intermediateSize` ($1024$).
2. **Dense Layers Skip Router:** Bypasses `schema.router` validation on layers where `config.layerHasDenseFFN(layer)`.
3. **Sliding Attention Layer Validation:** Add branch for SWA layers (`config.layerIsSliding(layer)` or non-full non-linear attention) checking `qProj`, `kProj`, `vProj`, `oProj`, `qNorm`, `kNorm` with $d_h = 128$ and $KV = 4$.
4. **Softmax Offset Tensor:**
   ```swift
   if config.family == .flint {
       try checks.requireBF16OrFP32(schema.softmaxOffset(layer), count: config.numHeads)
   }
   ```
5. **Ungated Query Dimension:**
   ```swift
   let qMultiplier = config.attnOutputGate ? 2 : 1
   let queryDimension = try checks.checkedIntMultiply(
       qMultiplier * config.numHeads, headDimension, field: "layer \(layer) query")
   ```

---

## 6. Phase 5: Forward Runner Execution (Decode & Prefill)

### 6.1 Runner Initialization & Scratch Allocations (`RealForwardRunner.swift`)
**File:** `sources/TinyTitan/Runtime/Inference/RealForwardRunner.swift`

1. **Max Intermediate Scratch Sizing:**
   At line 786:
   ```swift
   let F = config.maxIntermediateSize // max(6144, 1024) = 6144
   self.denseScratchGate = try buf(F, label: "decode.denseScratchGate")
   self.denseScratchUp   = try buf(F, label: "decode.denseScratchUp")
   self.denseScratchAct  = try buf(F, label: "decode.denseScratchAct")
   ```
2. **Per-Layer Shared Views:**
   At lines 943–958:
   ```swift
   for L in 0..<cfg.numLayers {
       guard cfg.layerRunsSharedStage(L) else {
           sharedViews.append(nil)
           continue
       }
       let F_L = cfg.layerIntermediateSize(L)
       let gate = try model.sharedExpertGate(layer: L)
       let up = try model.sharedExpertUp(layer: L)
       let down = try model.sharedExpertDown(layer: L)
       sharedViews.append(LayerSharedExpertProjections(
           gate: sharedProj(gate, rows: UInt32(F_L), cols: UInt32(D)),
           up: sharedProj(up, rows: UInt32(F_L), cols: UInt32(D)),
           down: sharedProj(down, rows: UInt32(D), cols: UInt32(F_L)),
           scalarGate: cfg.sharedExpertGated ? try model.sharedExpertScalarGate(layer: L) : nil
       ))
   }
   ```
3. **Learned Attention Sink Buffers:**
   Add `let layerSoftmaxOffsets: [MTLBuffer?]` to `RealForwardRunner`. In `init`, resolve `model.residentBuffer(named: schema.softmaxOffset(L))` for each layer.
4. **Router Bias Buffer:**
   If `mlp.expert_bias` is absent from the checkpoint, bind a zero-filled `[256]` FP32 resident buffer so `router_topk_select_sigmoid_bias` and `sigmoid_select` execute cleanly.

---

### 6.2 Prefill Chunk Scratch Allocation (`PrefillChunkScratch.swift`)
**File:** `sources/TinyTitan/Runtime/Prefill/PrefillChunkScratch.swift`

At line 38 of `PrefillChunkScratchLayout.init`:
```swift
self.sharedIntermediate = config.maxIntermediateSize
```
This ensures prefill chunk buffers (`sharedGateScratch`, `sharedUpScratch`, `sharedActScratch`) allocate enough space ($6144$ elements) for the dense FFN on layers $0$ and $1$.

---

### 6.3 Decode & Prefill Attention Dispatch
1. **Decode Attention (`RealForwardRunner+DecodeAttention.swift`):**
   In `encodeDecodeAttention`, pass `layerSoftmaxOffsets[layer]` into `attention.encodeDecodeCombine`.
2. **Prefill Attention (`RealForwardRunner+PrefillAttention.swift`):**
   In `encodePrefillAttention`, pass `layerSoftmaxOffsets[layer]` to the prefill kernel dispatcher.
3. **Decode Epilogue (`RealForwardRunner+Decode.swift`):**
   In `Self.attentionLeavesVUnnormalized(cfg)`, add `.flint`:
   ```swift
   static func attentionLeavesVUnnormalized(_ config: ArchConfig) -> Bool {
       config.family == .lfm2moe || config.family == .flint
   }
   ```
   On full-attention layers with `partialRotaryFactor == 0.0`, `rotated` becomes `0`, and `fusedQKVEpilogue` leaves Q and K unrotated while bypassing V-norm.

---

## 7. Phase 6: Tokenizer, Chat Template & GLM-4.7 XML Tool Parser

### 7.1 Tokenizer Dialect & Special Tokens (`Tokenizer.swift`)
**File:** `sources/TinyTitan/Tokenization/Tokenizer.swift`

Add `case flint` to `GFTokenizer.ChatDialect`:
```swift
public enum ChatDialect: Sendable, Equatable {
    case chatml
    case gemma
    case lfm
    case flint
}
```

#### Complete Token ID & Protocol Marker Specification:
Flint defines a dedicated set of vocabulary control tokens and literal XML markers in `tokenizer_config.json`:

| Token ID | Token String | Category | Special Flag | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`150000`** | `<|begin_of_text|>` | BOS | `true` | Nominal beginning-of-sequence; **never prepended in chat** |
| **`150001`** | `<|end_of_text|>` | EOS / Stop | `true` | End of text / generation completion |
| **`150002`** | `<|system|>` | Role Marker | `true` | System prompt turn header |
| **`150003`** | `<|user|>` | Role Marker / Stop | `true` | User turn header; acts as stop token for assistant turn |
| **`150004`** | `<|assistant|>` | Role Marker | `true` | Assistant turn header and generation prompt (`<|assistant|>\n`) |
| **`150005`** | `<|observation|>` | Role Marker / Stop | `true` | Tool execution result header; acts as stop token after tool call |
| **`150006`** | `<think>` | Reasoning | `false` | Opening tag for thinking / chain-of-thought channel |
| **`150007`** | `</think>` | Reasoning | `false` | Closing tag for thinking / chain-of-thought channel |
| **`150010`** | `<tool_call>` | Tool Call | `false` | Opening tag for function / tool call invocation |
| **`150011`** | `</tool_call>` | Tool Call | `false` | Closing tag for function / tool call invocation |
| **`150012`** | `<arg_key>` | Tool Argument | `false` | Opening tag for parameter / argument key name |
| **`150013`** | `</arg_key>` | Tool Argument | `false` | Closing tag for parameter / argument key name |
| **`150014`** | `<arg_value>` | Tool Argument | `false` | Opening tag for parameter / argument value |
| **`150015`** | `</arg_value>` | Tool Argument | `false` | Closing tag for parameter / argument value |
| **`150016`** | `<tool_response>` | Tool Response | `false` | Opening tag for tool execution response body |
| **`150017`** | `</tool_response>` | Tool Response | `false` | Closing tag for tool execution response body |
| **`150018`** | `<|developer|>` | Role Marker / Stop | `true` | Developer role header; acts as stop token |

#### Tokenizer Property Bindings:
- `bosID = 150000` (`<|begin_of_text|>`) — **Do not prepend in chat**
- `eosID = 150001` (`<|end_of_text|>`)
- `padID = 150001`
- `stopTokenIDs = Set([150001, 150003, 150005, 150018])`
- `channelStartID = 150006` (`<think>`)
- `channelEndID = 150007` (`</think>`)
- `thinkStartID = 150006`
- `thinkEndID = 150007`
- `toolCallStartID = 150010` (`<tool_call>`)
- `toolCallEndID = 150011` (`</tool_call>`)
- `toolResponseID = 150016` (`<tool_response>`)
- `toolResponseEndID = 150017` (`</tool_response>`)
- `toolCallMarkers = ("<tool_call>", "</tool_call>")`

#### Non-Byte Control Tokens:
All role tokens (`150000..150005`, `150018`) and barrier tokens (`150006..150007`, `150010..150017`) must be included in `nonByteTokenIDs` to ensure that grammar-constrained decoders (e.g., JSON schema constraints) do not interpret them as literal UTF-8 byte sequences.

#### Developer Role Passthrough:
In `Tokenizer.Role.templateRole`:
```swift
public var templateRole: String {
    switch self {
    case .developer:
        return dialect == .flint ? "developer" : "system"
    ...
```
```

---

### 7.2 GLM-4.7 XML Tool-Call Parser (`FlintToolCallParser.swift`)
**File:** `sources/TinyTitan/Tokenization/FlintToolCallParser.swift` (New File)

Flint emits tool calls in GLM-4.7 XML format:
```xml
<tool_call>function_name<arg_key>key1</arg_key><arg_value>val1</arg_value><arg_key>key2</arg_key><arg_value>42</arg_value></tool_call>
```

#### Implementation:
```swift
import Foundation

public struct FlintToolCallParser: Sendable {
    public static let maximumBytes: Int = 64 * 1024

    public init() {}

    public func parse(
        _ text: String,
        allowedTools: Set<String>? = nil,
        id: String
    ) throws -> ParsedToolCall {
        guard text.utf8.count <= Self.maximumBytes else {
            throw ToolCallParserError.oversized
        }

        // Match function name before first <arg_key> or end of tag
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let nameMatch = trimmed.range(of: "^[^<\\s]+", options: .regularExpression) else {
            throw ToolCallParserError.malformed
        }
        let functionName = String(trimmed[nameMatch])

        if let allowed = allowedTools, !allowed.contains(functionName) {
            throw ToolCallParserError.unknownTool(functionName)
        }

        var arguments: [String: JSONValue] = [:]
        let argPattern = try! NSRegularExpression(
            pattern: "<arg_key>(.*?)</arg_key>\\s*<arg_value>(.*?)</arg_value>",
            options: [.dotMatchesLineSeparators]
        )
        let nsString = trimmed as NSString
        let matches = argPattern.matches(in: trimmed, range: NSRange(location: 0, length: nsString.length))

        for match in matches {
            let key = nsString.substring(with: match.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
            let rawValue = nsString.substring(with: match.range(at: 2))
            arguments[key] = QwenToolCallParser.parsedValue(rawValue)
        }

        let argumentsJSON: String
        if let jsonData = try? JSONSerialization.data(withJSONObject: arguments.mapValues { $0.toAny() }, options: [.sortedKeys]),
           let jsonString = String(data: jsonData, encoding: .utf8) {
            argumentsJSON = jsonString
        } else {
            argumentsJSON = "{}"
        }

        return ParsedToolCall(
            id: id,
            name: functionName,
            arguments: .object(arguments),
            argumentsJSON: argumentsJSON
        )
    }
}
```

---

### 7.3 Integration with `StructuredAssistantDecoder.swift`
**File:** `sources/TinyTitan/Tokenization/StructuredAssistantDecoder.swift`

In `consumeToolToken`:
```swift
let call: ParsedToolCall
if tokenizer.dialect == .flint {
    call = try FlintToolCallParser().parse(text, allowedTools: allowedTools, id: idGenerator())
} else if tokenizer.dialect == .lfm {
    call = try LFMToolCallParser().parse(text, allowedTools: allowedTools, id: idGenerator())
} else {
    call = try QwenToolCallParser().parse(text, allowedTools: allowedTools, id: idGenerator())
}
```

Flint generation begins directly with `<|assistant|>\n` without pre-filling `<think>`. `StructuredAssistantDecoder` natively starts in `.visible` mode and transitions to `.thought` upon encountering `thinkStartID` (`150006`), and returns to `.visible` upon encountering `thinkEndID` (`150007`). This dynamic reasoning behavior is supported with zero architectural friction.

---

## 8. Phase 7: Offline Converter & Repacker Pipeline

### 8.1 Repack Architecture Reader (`ArchInfo.swift`)
**File:** `sources/TinyTitanRepack/Core/Format/ArchInfo.swift`

Add `loadFlint(configPath:tc:)`:
```swift
private static func loadFlint(configPath: String, tc: [String: Any]) throws -> ArchInfo {
    func i(_ k: String) throws -> Int {
        guard let n = (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue else {
            throw RepackError.configJsonInvalid(path: configPath, detail: "missing \(k)")
        }
        return n
    }
    guard let layerTypes = tc["layer_types"] as? [String] else {
        throw RepackError.configJsonInvalid(path: configPath, detail: "missing layer_types")
    }
    var mask: [UInt8] = []
    mask.reserveCapacity(layerTypes.count)
    for t in layerTypes {
        switch t {
        case "sliding_attention": mask.append(0)
        case "full_attention":    mask.append(1)
        default:
            throw RepackError.configJsonInvalid(path: configPath, detail: "unknown layer_type \(t)")
        }
    }

    var problems: [String] = []
    if try i("num_hidden_layers") != 49 { problems.append("num_hidden_layers != 49") }
    if (tc["mlp_only_layers"] as? [Int]) != [0, 1] { problems.append("mlp_only_layers != [0, 1]") }
    if (tc["sliding_window"] as? Int) != 513 { problems.append("sliding_window != 513") }
    if (tc["router_score_function"] as? String) != "sigmoid" { problems.append("router_score_function != sigmoid") }
    if try i("num_experts") != 256 { problems.append("num_experts != 256") }
    if try i("num_experts_per_tok") != 6 { problems.append("num_experts_per_tok != 6") }

    let expectedNoRope = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48]
    if (tc["no_rope_layer_indices"] as? [Int]) != expectedNoRope {
        problems.append("no_rope_layer_indices mismatch")
    }

    if !problems.isEmpty {
        throw RepackError.configurationInvalid(
            detail: "flint config diverges from supported specification: " + problems.joined(separator: ", ")
        )
    }

    return ArchInfo(
        hiddenSize: try i("hidden_size"),
        intermediateSize: try i("shared_expert_intermediate_size"), // 1024
        moeIntermediateSize: try i("moe_intermediate_size"),         // 512
        numHeads: try i("num_attention_heads"),                      // 32
        numKVHeads: try i("num_key_value_heads"),                    // 4
        numFullKVHeads: try i("num_key_value_heads"),                // 4
        headDim: try i("head_dim"),                                  // 128
        fullHeadDim: try i("head_dim"),                              // 128
        vocabSize: try i("vocab_size"),                              // 150144
        slidingWindow: 513,
        finalLogitSoftcap: 0.0,
        ropeTheta: (tc["rope_theta"] as? NSNumber)?.doubleValue ?? 10000.0,
        fullRopeTheta: (tc["rope_theta"] as? NSNumber)?.doubleValue ?? 10000.0,
        partialRotaryFactor: 0.0,
        numLayers: 49,
        numExperts: 256,
        topKExperts: 6,
        tieWordEmbeddings: false,
        attentionKEqV: true,
        hiddenActivation: "silu",
        fullAttentionLayerMask: mask,
        family: .flint,
        routerNormTopK: true,
        quantGroupSize: 64,
        attnOutputGate: false,
        sharedExpertGated: false,
        ropeNeoxSubdim: false,
        denseIntermediateSize: try i("intermediate_size")            // 6144
    )
}
```

---

### 8.2 Repack Planner (`RepackPlanner.swift`)
**File:** `sources/TinyTitanRepack/Core/Planning/RepackPlanner.swift`

In `RepackPlanner.classify`:
```swift
if family == .flint {
    if name.contains(".self_attn.softmax_offset") { return .lmResident }
    if name.contains(".mlp.experts.") { return .moeRouted }
    return .lmResident
}
```

In `passthroughRequirements`:
```swift
case .flint:
    return [
        (name: "tokenizer.json", required: true, capBytes: 32 * 1024 * 1024),
        (name: "tokenizer_config.json", required: true, capBytes: 1024 * 1024),
        (name: "chat_template.jinja", required: true, capBytes: 64 * 1024),
        (name: "generation_config.json", required: false, capBytes: 64 * 1024)
    ]
```

---

### 8.3 Converter Script: `tools/prepare_flint.py`
Create `tools/prepare_flint.py` modelled after `tools/prepare_agentworld.py`:
1. **Sharded Ingestion:** Iterates through the 15 BF16 safetensors shards (~79.6 GB).
2. **Expert Stacking:** Stacks individual expert tensors:
   `model.layers.{L}.mlp.experts.{0..255}.{gate,up,down}_proj.weight` $\to$ `model.layers.{L}.mlp.switch_mlp.{gate,up,down}_proj` of shape `[256, 512, 2048]`.
3. **Norm Preservation:** Standard RMSNorm weights must **not** be modified (do not add $1.0$).
4. **Quantization Policy:**
   - 4-bit / 8-bit affine quantization with group size 64 for: `embed_tokens`, `lm_head`, attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), dense MLP ($L < 2$), shared expert ($2 \le L < 49$), and stacked routed experts.
   - Preserved in BF16: `mlp.gate.weight` (router), all RMSNorm weights (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `norm`), and `self_attn.softmax_offset`.
5. **Expert Bias Emission:** Emits a zero-filled `model.layers.{L}.mlp.expert_bias` (`[256]` FP32) for each MoE layer.

---

## 9. Phase 8: Verification, Testing & Golden Baselines

### 9.1 Unit Tests
1. **Tool Call Parser Test (`FlintToolCallParserTests.swift`):**
   - Test single tool call with primitive and JSON arguments.
   - Test multiple parallel tool calls.
   - Test malformed XML tags, missing keys, and oversized payloads.
2. **Tokenizer Dialect Test (`FlintTokenizerTests.swift`):**
   - Test encoding of role markers (`<|system|>`, `<|user|>`, `<|developer|>`, `<|assistant|>`).
   - Test stop tokens set.
   - Verify Jinja template rendering against official SGLang outputs.
3. **Kernel Softmax Sink Test (`AttentionSinkKernelTests.swift`):**
   - Validate numerical equivalence of `attention_decode_combine` and `attention_prefill_causal_flash_sgmm` against reference CPU Python implementation.
4. **NoPE Epilogue Test (`EpilogueNoPETests.swift`):**
   - Verify that setting `rotatedPairs = 0` outputs exact unrotated Q and K values without NaN or corruption.

---

### 9.2 Golden Baseline Capture Protocol
As mandated by project rules, any runtime addition must produce deterministic, reproducible golden checks.

```bash
# Verify build clean under Command Line Tools
swift build -c release

# Serially run package test suite
swift test --no-parallel \
  -Xswiftc -plugin-path -Xswiftc /Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing

# Golden baseline check (after model installation)
tools/golden-baseline.sh --check flint-4
```

Verify that greedy outputs across the four standard prompt suites match bit-for-bit across runs.

---

## 10. Step-by-Step Implementation Checklist

- [ ] **Step 1: Metal Shaders**
  - [ ] Add `softmax_offset` and `use_sink` parameters to `attention_decode_combine` in `attention.metal`.
  - [ ] Incorporate `sink_val` into `m_glob` and denominator `D` in `attention_decode_combine`.
  - [ ] Update `attention_prefill_causal_flash_sgmm` and `attention_prefill_causal_tiled` in `prefill.metal` to fold `softmax_offset` into online softmax.
  - [ ] Verify `fused.metal` skips RoPE rotation when `RP == 0`.

- [ ] **Step 2: Swift Kernel Wrappers & Epilogues**
  - [ ] Update `Attention.encodeDecodeCombine` in `Attention.swift` to bind `softmax_offset`.
  - [ ] Update `PrefillAttention.swift` prefill encoding methods to pass `softmax_offset`.
  - [ ] Relax `rotatedPairs > 0` to `>= 0` in `PrefillQKVEpilogue.swift` and wrap RoPE dispatch.

- [ ] **Step 3: Core Types & Manifests**
  - [ ] Add `.flint = "flint"` to `ModelFamily` in `ModelTypes.swift`.
  - [ ] Add `.flint = "flint"` to `RepackModelFamily` in `ArchInfo.swift`.
  - [ ] Add `denseIntermediateSize: Int?` and `maxIntermediateSize` to `ArchConfig`.
  - [ ] Update `layerRunsSharedStage(_:)` in `ArchConfig` to return `true` for Flint.
  - [ ] Add `flint_40B_A2_5B` preset to `ArchConfig`.
  - [ ] Add `denseIntermediateSize: Int?` to `GTurboManifestArchV1` in `GTurboManifestV1.swift`.
  - [ ] Update `ArchConfig+Manifest.swift` mappings.

- [ ] **Step 4: Tensor Schema & Model Validation**
  - [ ] Add `softmaxOffset` to `TensorSchema.swift`.
  - [ ] Implement `FlintFamily.swift` with complete tensor name mappings.
  - [ ] Update `validateLayerTensors` in `Model+Loading.swift` for dual intermediate sizes, SWA layers, softmax offset, and ungated Q.

- [ ] **Step 5: Runtime Forward Runner**
  - [ ] Update `RealForwardRunner.swift` to size dense scratch buffers to `maxIntermediateSize`.
  - [ ] Update `sharedViews` construction to use per-layer intermediate size `F_L`.
  - [ ] Allocate and load `layerSoftmaxOffsets` in `RealForwardRunner`.
  - [ ] Update `PrefillChunkScratchLayout` in `PrefillChunkScratch.swift`.
  - [ ] Update `RealForwardRunner+Decode.swift` to mark Flint in `attentionLeavesVUnnormalized`.
  - [ ] Pass `layerSoftmaxOffsets` in `RealForwardRunner+DecodeAttention.swift` and `RealForwardRunner+PrefillAttention.swift`.

- [ ] **Step 6: Tokenizer & GLM-4.7 XML Tool Parsing**
  - [ ] Add `.flint` case to `ChatDialect` in `Tokenizer.swift`.
  - [ ] Configure Flint control token IDs, stop token IDs, and developer role handling in `Tokenizer.swift`.
  - [ ] Implement `FlintToolCallParser.swift` for GLM-4.7 XML format.
  - [ ] Hook `FlintToolCallParser` into `StructuredAssistantDecoder.swift`.

- [ ] **Step 7: Conversion & Repacking Pipeline**
  - [ ] Implement `loadFlint` in `ArchInfo.swift`.
  - [ ] Add Flint classification and passthrough rules to `RepackPlanner.swift`.
  - [ ] Create `tools/prepare_flint.py` (expert stacking, 4-bit affine quantization, BF16 preservation, unshifted RMSNorms, zero-filled expert bias).

- [ ] **Step 8: Verification & Golden Baselines**
  - [ ] Write unit tests for `FlintToolCallParser` and tokenizer dialect.
  - [ ] Test kernel attention sinks against reference CPU calculations.
  - [ ] Validate model conversion, receipt issuance, and greedy determinism.
