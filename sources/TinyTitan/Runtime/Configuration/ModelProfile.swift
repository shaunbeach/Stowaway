import Foundation

/// One tuning profile per (model, routed-expert width): everything the
/// runtime chooses for a model that is not architecture -- the expert-cache
/// budget, the prefetch depth, the prefill chunk, the sampling defaults and
/// the kernel switches -- so each install is tuned on its own and a change
/// to one never touches another.
///
/// Resolution order, last wins:
///   1. the family default (`RuntimeConfiguration.decodeTuning`,
///      `GenerationDefaults.forFamily`, the family's chunk);
///   2. the entry for this (modelID, width) in `ModelProfile.table`;
///   3. the environment switches, so an experiment can still override a
///      shipped value without editing the table.
///
/// The table spells every entry out in full, even where it equals the family
/// default, precisely so that editing one row cannot change another. The
/// resolved profile is logged once at load under TINYTITAN_RUNNER_STATS.
public struct ModelProfile: Sendable, Equatable {
    public struct Key: Hashable, Sendable {
        public let modelID: String
        public let weightBits: Int
        public init(_ modelID: String, _ weightBits: Int) {
            self.modelID = modelID
            self.weightBits = weightBits
        }
    }

    public let key: Key
    public let family: ModelFamily
    /// Target bytes for the routed-expert slot cache (before the RAM clamp).
    public var expertCacheBudgetBytes: Int
    /// Speculative expert reads in flight; 0 disables prefetch.
    public var prefetchDepth: Int
    /// Prefill chunk in tokens; nil takes the front end's fallback.
    public var prefillChunkTokens: Int?
    public var sampling: GenerationDefaults.Sampling
    /// One-simdgroup router top-k (both k == 8 and k != 8).
    public var routerTopKSimd: Bool
    /// Simdgroup-per-key sparse decode attention (keep-mask layers only).
    public var attentionSimdPartial: Bool
    /// Fused hyper-connection gates (hyper-connection families only).
    public var hcFused: Bool
    /// GPU-side QSA key selection (sparse-attention families only).
    public var qsaGPUSelect: Bool
    /// Keep the routed-expert cache wired through prefill instead of
    /// unpinning it at prefill start and re-wiring it on the first decode
    /// token. Measured on Qwen3.8 4-bit: the re-wire faults a swapped-out
    /// 12 GiB cache back in, 1.6-4.7 s per request; holding it is a wash on
    /// decode throughput and prefill time. The row carries the measured default
    /// and is the whole decision: the env override that used to force it either
    /// way measured a wash on decode (-0.37%) and is gone, so a row that wires
    /// the cache keeps it wired.
    public var keepExpertCacheWired: Bool
    /// How the expert-cache slots are shared between layers (same total).
    /// Family-wide rather than a table column: measured on Ornith 1.5, the
    /// Qwen 3.6 35B-A3B family's installs share its geometry.
    public var slotLayout: ExpertSlotLayout = .uniform

    /// The shipped entries. Measured values, each on its own install.
    public static let table: [Key: (budget: Int, prefetch: Int, chunk: Int?,
                                    sampling: GenerationDefaults.Sampling,
                                    topKSimd: Bool, attnSimd: Bool,
                                    hcFused: Bool, qsaSelect: Bool, keepWired: Bool)] = [
        // The 35B rows take prefetch depth 1 and hold the expert cache wired
        // through prefill (2026-09-05, on the repaired ring). Measured per
        // install, five interleaved pairs on Qwen 3.6 and three on the other
        // two, 512-token generations:
        //
        //   prefetch depth 1   4-bit            8-bit
        //     Qwen 3.6         +1.8%            +11.3% (+9.8% on a rerun)
        //     Ornith 1.5       +1.8%            +12.6%
        //     AgentWorld       +1.4%            +11.4%
        //
        // Every interval excludes zero. Depth 2 gives only +2.7% where depth 1
        // gives +9.8%, so the ring stays one read deep, as it was at 4.7.
        // The 8-bit gain is the one the clogged ring had been hiding since
        // 2026-09-04: those rows asked for depth 1 and got nothing.
        //
        // Keeping the cache wired is worth +0.9% / +1.6% on 512-token
        // generations and +7.1% / +5.1% on 48-token ones (Qwen 3.6 4/8-bit),
        // where the first decode token no longer faults a swapped-out 10-12
        // GiB cache back in. Measured on Qwen 3.6; the other two installs
        // have identical geometry and cache sizes and take it by inference.
        // Qwen 3.6 35B-A3B, slot A/B 2026-09-05 (essay, interleaved, swap
        // sampled): 4-bit 128 slots 19.50 / 20.45, 160 (10 GiB) 20.55 / 21.04
        // with swap flat, 192 (12 GiB) 21.61 / 21.60 but 1.5 GB pushed to swap
        // on first contact -- 160 is the 24 GB default, 192 is one budget
        // setting away. 8-bit 64 slots 9.85 / 9.72, 96 (12 GiB) 11.13 / 11.19,
        // swap flat: the 8-bit hit rate was 79% at 64 (37% of the token in
        // exposed expert reads) and the trace simulation halves the misses
        // at 96. Prefetch one deep still pays at 8-bit; utility-tier depth 2
        // measured a wash at both widths.
        //
        // Sampling: the Qwen 3.5/3.6 series runs at temperature 0.6 / top-p
        // 0.95. The rows state it rather than borrow `house`, which happens
        // to hold the same numbers today: a later house change must not move
        // a model off its series' settings.
        Key("qwen3.6-35b-a3b", 4): (9 << 30, 1, 4_096,
                                    GenerationDefaults.Sampling(temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95),
                                    true, true, false, false, true),
        Key("qwen3.6-35b-a3b", 8): (10 << 30, 1, 4_096,
                                    GenerationDefaults.Sampling(temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95),
                                    true, true, false, false, true),
        // Ornith 1.5, same geometry, measured on its own 2026-09-05: 4-bit
        // 128 slots 19.91 / 20.41 vs 160 20.84 / 21.02; 8-bit 64 slots
        // 8.69 / 9.12 vs 96 10.83 / 10.86, swap flat on every arm.
        Key("ornith-1.5-35b-a3b", 4): (9 << 30, 1, 4_096, GenerationDefaults.house, true, true, false, false, true),
        Key("ornith-1.5-35b-a3b", 8): (10 << 30, 1, 4_096, GenerationDefaults.house, true, true, false, false, true),
        // AgentWorld, measured on its own 2026-09-05: 4-bit 128 slots 20.52 /
        // 20.50 vs 160 21.11 / 20.92; 8-bit 64 slots 9.31 / 9.25 vs 96
        // 11.15 / 11.21, swap flat. Residency and barrier execution both
        // lose on it. AgentWorld is a Qwen 3.6 fine-tune (manifest family
        // qwen36, same geometry; its template is Qwen 3.6's plus an audio
        // branch), so it takes the Qwen 3.6 sampling.
        Key("qwen-agentworld", 4): (9 << 30, 1, 4_096,
                                    GenerationDefaults.Sampling(temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95),
                                    true, true, false, false, true),
        Key("qwen-agentworld", 8): (10 << 30, 1, 4_096,
                                    GenerationDefaults.Sampling(temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95),
                                    true, true, false, false, true),
        // KAT-Coder-V2.5-Dev: a Qwen3.6-35B-A3B fine-tune with the same
        // geometry, so the cache budget, prefetch depth and wired cache are
        // taken from the rows above **by inference, not measured on this
        // install** -- the same inheritance the AgentWorld comment records.
        // What is not inherited is the sampling: the checkpoint's own
        // `generation_config.json` specifies temperature 1.0 with top-k 20 and
        // top-p 0.95, so stating 0.6 here (the Qwen 3.6 series setting) would
        // quietly run a coding model at a temperature its authors did not ask
        // for.
        Key("kat-coder-v2.5", 4): (9 << 30, 1, 4_096,
                                   GenerationDefaults.Sampling(temperature: 1.0, topK: GenerationDefaults.topK, topP: 0.95),
                                   true, true, false, false, true),
        Key("kat-coder-v2.5", 8): (10 << 30, 1, 4_096,
                                   GenerationDefaults.Sampling(temperature: 1.0, topK: GenerationDefaults.topK, topP: 0.95),
                                   true, true, false, false, true),
        // MiniCPM-V 4.7 35B-A3B (text): openbmb's fine-tune of the same
        // Qwen3.5-MoE 35B-A3B text model, installed by prepare_agentworld.py
        // with its vocabulary padded to 248,320. Budget, prefetch and wired
        // cache follow the Ornith rows; untuned it decoded 7.2 tok/s against
        // Ornith's 21.5 on the same 112 slots (2026-10-15). Sampling is its
        // `generation_config.json`: temperature 1.0, top-p 0.95.
        Key("minicpm-v-4.7-35b-a3b", 4): (9 << 30, 1, 4_096,
                                          GenerationDefaults.Sampling(temperature: 1.0, topK: GenerationDefaults.topK, topP: 0.95),
                                          true, true, false, false, true),
        // Qwen3.8-Flash-Next: 96 slots (12 GiB) still climbing; its card
        // specifies temperature 1.0 / top-p 0.95. The fused hyper-connection
        // gates and the GPU key select are measured washes and stay off.
        // 4-bit, 2026-09-21: prefetch depth 1, ON. The 2026-09-05 decision to
        // leave the ring off came from 512-token story runs where it lost. On
        // this engine it now wins at both prompt lengths measured: the 7-token
        // prompt 3.993 -> 4.621 tok/s decode (+15.7%), the ~500-token prompt
        // 3.627 -> 4.158 (+14.6%), with the expert hit rate up 4.5-4.7 points,
        // misses down 11-17% and io_hidden up. The ring turns speculative reads
        // into hits *before* demand rather than merely warming pages, and the
        // response is byte-identical (golden re-checked). The cache stays wired
        // through prefill (see keepExpertCacheWired).
        // Sampling is the *thinking* row here; the request's thinking mode
        // selects between it and the instruct row at validation time
        // (`GenerationDefaults.forFamily(_:thinking:)`).
        Key("qwen3.8-flash-next", 4): (10 << 30, 1, 4_096,
                                       GenerationDefaults.qwen38Thinking,
                                       true, true, false, false, true),
        // 8-bit: 32 slots (8 GiB) 2.05 / 2.06 tok/s; 40 slots (9.5 GiB) 2.18 /
        // 2.27 with swap falling; 48 (13 GiB) 2.24-2.33 but ~1 GB of swap
        // growth per run on this 24 GB machine. 40 is the no-paging middle.
        // Prefetch depth 1 here is inferred from the 4-bit A/B, not measured:
        // the ring is family-level and width-independent, and this install is
        // not present to A/B. The depth-0 this replaces was inferred the same
        // way from the 2026-09-05 measurement.
        Key("qwen3.8-flash-next", 8): (Int(9.5 * Double(1 << 30)), 1, 4_096,
                                       GenerationDefaults.qwen38Thinking,
                                       true, true, false, false, true),
        // Flint 40B-A2.5B: standard 4-bit MoE row.
        // Qwen4 35B-A3B (Flash-Next's architecture at Qwen 3.6's expert
        // geometry: 256 experts of 512, top 8, 40 layers), installed from
        // Unsloth's GGUF. Budget, prefetch depth and wired cache are Qwen
        // 3.6's by inference, not measured on this install. Sampling is the
        // checkpoint's `generation_config.json` (temperature 1.0, top-k 20,
        // top-p 0.95), Flash-Next's thinking row. Fused hyper-connection gates
        // on (2026-12-04): their int4/int8 kernels are bit-identical to the
        // composed path (HyperConnectionTests; qwen4-4 golden identical) and
        // measured +0.3-1.3% decode on the C1-style build with HotRod.
        // TINYTITAN_HC_FUSED=0 restores the composed path. Decode key
        // selection on the GPU on (2026-12-05): TINYTITAN_QSA_GPU_SELECT=verify
        // matched the CPU selection on all 40 checks of a 9,223-token prompt,
        // and HotRod-off output was the same text; under HotRod that prompt
        // decoded 10.55-10.91 tok/s against 9.30-10.06 on the CPU (3 rounds,
        // the router stage 14 -> 2.6 ms a token). TINYTITAN_QSA_GPU_SELECT=0
        // restores the CPU sort.
        Key("qwen4-35b-a3b", 4): (9 << 30, 1, 4_096,
                                  GenerationDefaults.qwen38Thinking,
                                  true, true, true, true, true),
        Key("flint-40b-a2.5b", 4): (9 << 30, 1, 4_096,
                                    GenerationDefaults.Sampling(temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95),
                                    true, true, false, false, true),
        // Maxwell-V1-Flash: 256-expert, top-12 MoE with Manifold Hyper-Connections (mHC).
        Key("maxwell-v1-flash", 4): (9 << 30, 1, 4_096,
                                     GenerationDefaults.Sampling(temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95),
                                     true, true, false, false, true),
        Key("maxwell-v1-flash", 8): (Int(9.5 * Double(1 << 30)), 1, 4_096,
                                     GenerationDefaults.Sampling(temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95),
                                     true, true, false, false, true),
        // Inkling 2 Mini: 128-expert, top-8 looped MoE.
        Key("inkling-2-mini", 4): (9 << 30, 1, 4_096,
                                   GenerationDefaults.Sampling(temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95),
                                   true, true, false, false, true),
        Key("inkling-2-mini", 8): (Int(9.5 * Double(1 << 30)), 1, 4_096,
                                   GenerationDefaults.Sampling(temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95),
                                   true, true, false, false, true),
        // Groot-19B-A3B: 128-expert pruned Qwen3.6 MoE reasoning model. Total
        // packed routed expert storage is ~9.8 GB at 4-bit; budget 8 GiB
        // caches most active experts. Sampling is from generation_config.json:
        // temperature 1.0, top-k 20, top-p 0.95.
        Key("groot-19b-a3b", 4): (8 << 30, 1, 4_096,
                                  GenerationDefaults.Sampling(temperature: 1.0, topK: 20, topP: 0.95),
                                  true, true, false, false, true),
        Key("groot-19b-a3b", 8): (9 << 30, 1, 4_096,
                                  GenerationDefaults.Sampling(temperature: 1.0, topK: 20, topP: 0.95),
                                  true, true, false, false, true),
        // Groot-65B-A6B: 256-expert pruned Qwen4-Exp MoE reasoning model.
        // Takes the Qwen3.8-Flash-Next prefetch depth and wired cache settings.
        // Sampling is from generation_config.json: temperature 1.0, top-k 20, top-p 0.95.
        Key("groot-65b-a6b", 4): (10 << 30, 1, 4_096,
                                  GenerationDefaults.Sampling(temperature: 1.0, topK: 20, topP: 0.95),
                                  true, true, false, false, true),
        Key("groot-65b-a6b", 8): (Int(9.5 * Double(1 << 30)), 1, 4_096,
                                  GenerationDefaults.Sampling(temperature: 1.0, topK: 20, topP: 0.95),
                                  true, true, false, false, true),
        // Gemma 4 26B-A4B (mlx-community's 4-bit, 128 experts at top-8, 3.4
        // MB each). Until 2026-11-26 it had no row and ran on the family
        // default: prefetch off, cache unwired. Prefetch depth 1 measured on
        // the 16 GB M4 Air, --ram-budget 10G (80 slots a layer), two
        // interleaved rounds, 75 s cool-downs, 256 tokens, greedy output
        // identical: after a 3.9k-token prompt 14.6 / 14.6 -> 16.2 / 15.3 tok/s
        // decode on a cold cache and 17.2 / 16.5 -> 18.0 / 16.4 warm, with the
        // expert hit rate 95.8 -> 97.0% and SSD reads down 30%. The early-heavy
        // slot layout fitted to Qwen loses here (hit rate 93.7%) and stays off.
        // Budget and chunk stay the family's; sampling is Google's card.
        Key("gemma-4-26b-a4b-it", 4): (8 << 30, 1, nil,
                                       GenerationDefaults.forFamily(.gemma4),
                                       true, true, false, false, true),
        // LFM2.5-8B-A1B: 32-expert short-conv/attention hybrid MoE reasoning model.
        // Total packed routed expert storage is ~3.9 GB at 4-bit; budget 2 GiB caches
        // over half of active experts. Sampling is from generation_config.json:
        // temperature 0.2, top-k 80, repetition penalty 1.05.
        Key("lfm2.5-8b-a1b", 4): (2 << 30, 1, 4_096,
                                  GenerationDefaults.Sampling(temperature: 0.2, topK: 80, topP: 1.0, repetitionPenalty: 1.05),
                                  true, true, false, false, true),
        Key("lfm2.5-8b-a1b", 8): (4 << 30, 1, 4_096,
                                  GenerationDefaults.Sampling(temperature: 0.2, topK: 80, topP: 1.0, repetitionPenalty: 1.05),
                                  true, true, false, false, true),
    ]

    /// Environment switches applied last. Read once per process.
    public static let environment = ProcessInfo.processInfo.environment

    public static func resolve(modelID: String, family: ModelFamily, weightBits: Int,
                               environment env: [String: String] = environment) -> ModelProfile {
        let familyTuning = RuntimeConfiguration.decodeTuning(family: family, weightBits: weightBits)
        var profile = ModelProfile(
            key: Key(tableModelID(modelID), weightBits), family: family,
            expertCacheBudgetBytes: familyTuning.expertCacheBudgetBytes,
            prefetchDepth: familyTuning.prefetchDepth,
            prefillChunkTokens: nil,
            sampling: GenerationDefaults.forFamily(family),
            routerTopKSimd: true, attentionSimdPartial: true,
            hcFused: false, qsaGPUSelect: false,
            keepExpertCacheWired: false)
        if let row = table[profile.key] {
            profile.expertCacheBudgetBytes = row.budget
            profile.prefetchDepth = row.prefetch
            profile.prefillChunkTokens = row.chunk
            profile.sampling = row.sampling
            profile.routerTopKSimd = row.topKSimd
            profile.attentionSimdPartial = row.attnSimd
            profile.hcFused = row.hcFused
            profile.qsaGPUSelect = row.qsaSelect
            profile.keepExpertCacheWired = row.keepWired
        }
        if family == .qwen36 {
            profile.slotLayout = .earlyHeavy
        } else if profile.key.modelID == "qwen4-35b-a3b" {
            profile.slotLayout = .qwen4Sensitivity
        } else if family == .inkling2 {
            profile.slotLayout = .inkling2Sensitivity
        } else {
            profile.slotLayout = .uniform
        }
        if let layout = ExpertSlotLayout.environmentOverride(env) { profile.slotLayout = layout }
        if let v = env["TINYTITAN_ROUTER_TOPK_SIMD"] { profile.routerTopKSimd = v != "0" }
        if let v = env["TINYTITAN_ATTN_SIMD_PARTIAL"] { profile.attentionSimdPartial = v != "0" }
        if let v = env["TINYTITAN_HC_FUSED"] { profile.hcFused = v == "1" }
        if let v = env["TINYTITAN_QSA_GPU_SELECT"] { profile.qsaGPUSelect = v == "1" || v == "verify" }
        if let v = env["TINYTITAN_PREDICTIVE_PREFETCH"] {
            profile.prefetchDepth = v == "1" ? max(1, profile.prefetchDepth) : 0
        }
        // The ring depth itself has no override: every value but 1 measured a
        // loss (`docs/qwen38-prefetch-predictor-study.md` at tag `upstream-5.10`, Lever 5/8), so the
        // profile row's depth is the only source.
        return profile
    }

    /// The table names a model, the manifest names an install. The download
    /// installer writes the width into the id (`ornith-1.5-35b-a3b-4bit`) and
    /// the converter does not (`ornith-1.5-35b-a3b`); the width is already the
    /// key's second half, so it comes off before the lookup. A Hugging Face
    /// repo id is reduced to its last component, as the server's display name
    /// is. Without this every downloaded install missed its row and ran on the
    /// family default -- prefetch off, cache unwired, untuned budget -- which
    /// measured 14.42 against 15.47 tok/s decode on Ornith 1.5 4-bit. Draft
    /// heads keep their `-mtp` and still fall back to their family.
    static func tableModelID(_ modelID: String) -> String {
        let name = String(modelID.split(separator: "/").last ?? Substring(modelID))
        for suffix in ["-4bit", "-8bit", "-6bit"] where name.hasSuffix(suffix) {
            return String(name.dropLast(suffix.count))
        }
        // A GGUF import is named after its file (`qwen3.6-35b-a3b-ud-q3_k_xl`,
        // `...-q4_k_m`, `...-iq3_xxs`): the same model as the row without the
        // quantization suffix, so it takes that row's measured tuning
        // (prefetch, prefill chunk, wired cache) instead of family defaults.
        if let range = name.range(of: #"-(ud-)?i?q[1-8](_[a-z0-9]+)*$"#, options: .regularExpression) {
            let stem = String(name[..<range.lowerBound])
            if tabledModelIDs.contains(stem) { return stem }
            // A requantization may tag its method between the model and the
            // quant (`inkling-2-mini-gsq-rco-iq3_s`): the longest tabled name
            // it starts with. Only for GGUF imports, so a draft head's `-mtp`
            // still falls back to its family.
            if let base = tabledModelIDs.filter({ stem.hasPrefix($0 + "-") })
                .max(by: { $0.count < $1.count }) {
                return base
            }
            return stem
        }
        // A fine-tune named with its maker's prefix (`swift-inkling-2-mini`)
        // has the architecture, expert sizes and streaming behaviour of the
        // model it ends with, so it takes that row rather than the family
        // default (prefetch off, cache unwired). An exact row always wins.
        if !tabledModelIDs.contains(name),
           let base = tabledModelIDs.filter({ name.hasSuffix("-" + $0) })
               .max(by: { $0.count < $1.count }) {
            return base
        }
        return name
    }

    /// The model names the table has rows for.
    static let tabledModelIDs = Set(table.keys.map(\.modelID))

    public static func resolve(identity: ManifestIdentity) -> ModelProfile {
        resolve(modelID: identity.modelID, family: identity.family, weightBits: identity.weightBits)
    }

    /// Whether the table names this install, as opposed to falling back to
    /// its family. Draft-head sidecars and unknown ids fall back.
    public var isTabled: Bool { Self.table[key] != nil }

    /// One line for the log, so a benchmark records what ran.
    public var summary: String {
        "profile model=\(key.modelID) bits=\(key.weightBits) family=\(family.rawValue) "
        + (isTabled ? "tabled" : "family-default") + " "
        + "budget=\(expertCacheBudgetBytes >> 20)MiB prefetch=\(prefetchDepth) "
        + "chunk=\(prefillChunkTokens.map(String.init) ?? "fallback") "
        + "sampling=\(sampling.temperature)/\(sampling.topK)/\(sampling.topP) "
        + "topk_simd=\(routerTopKSimd) attn_simd=\(attentionSimdPartial) "
        + "hc_fused=\(hcFused) qsa_select=\(qsaGPUSelect) keep_wired=\(keepExpertCacheWired) "
        + "slot_layout=\(slotLayout.rawValue)"
    }
}
