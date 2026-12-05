import Darwin
import Testing
@testable import TinyTitan
import TinyTitanRepackCore

/// One profile per (model, width), resolved family -> table -> environment.
@Suite struct ModelProfileTests {
    static let shipped: [(String, ModelFamily)] = [
        ("qwen3.6-35b-a3b", .qwen36), ("ornith-1.5-35b-a3b", .qwen36),
        ("qwen-agentworld", .qwen36), ("kat-coder-v2.5", .qwen36),
        ("qwen3.8-flash-next", .qwen38flash),
    ]

    @Test func everyShippedInstallHasItsOwnRow() {
        for (id, family) in Self.shipped {
            for bits in [4, 8] {
                let p = ModelProfile.resolve(modelID: id, family: family, weightBits: bits, environment: [:])
                #expect(p.isTabled, "\(id) \(bits)-bit falls back to its family")
                #expect(p.key == ModelProfile.Key(id, bits))
            }
        }
        // MiniCPM-V 4.7 is installed by hand at 4-bit only, so it has one row.
        let minicpm = ModelProfile.resolve(modelID: "minicpm-v-4.7-35b-a3b-4bit", family: .qwen36,
                                           weightBits: 4, environment: [:])
        #expect(minicpm.isTabled && minicpm.key == ModelProfile.Key("minicpm-v-4.7-35b-a3b", 4))
        // Flint 40B-A2.5B is installed at 4-bit only, so it has one row.
        let flint = ModelProfile.resolve(modelID: "flint-40b-a2.5b-4bit", family: .flint,
                                         weightBits: 4, environment: [:])
        #expect(flint.isTabled && flint.key == ModelProfile.Key("flint-40b-a2.5b", 4))
        // Groot 19B-A3B is tabled for both 4-bit and 8-bit.
        let groot4 = ModelProfile.resolve(modelID: "groot-19b-a3b-4bit", family: .qwen36,
                                          weightBits: 4, environment: [:])
        #expect(groot4.isTabled && groot4.key == ModelProfile.Key("groot-19b-a3b", 4))
        let groot8 = ModelProfile.resolve(modelID: "groot-19b-a3b-8bit", family: .qwen36,
                                          weightBits: 8, environment: [:])
        #expect(groot8.isTabled && groot8.key == ModelProfile.Key("groot-19b-a3b", 8))
        // Groot 65B-A6B is tabled for both 4-bit and 8-bit.
        let groot65_4 = ModelProfile.resolve(modelID: "groot-65b-a6b-4bit", family: .qwen38flash,
                                             weightBits: 4, environment: [:])
        #expect(groot65_4.isTabled && groot65_4.key == ModelProfile.Key("groot-65b-a6b", 4))
        let groot65_8 = ModelProfile.resolve(modelID: "groot-65b-a6b-8bit", family: .qwen38flash,
                                             weightBits: 8, environment: [:])
        #expect(groot65_8.isTabled && groot65_8.key == ModelProfile.Key("groot-65b-a6b", 8))
        // LFM2.5 8B-A1B is tabled for both 4-bit and 8-bit.
        let lfm4 = ModelProfile.resolve(modelID: "lfm2.5-8b-a1b-4bit", family: .lfm2moe,
                                        weightBits: 4, environment: [:])
        #expect(lfm4.isTabled && lfm4.key == ModelProfile.Key("lfm2.5-8b-a1b", 4))
        let lfm8 = ModelProfile.resolve(modelID: "lfm2.5-8b-a1b-8bit", family: .lfm2moe,
                                        weightBits: 8, environment: [:])
        #expect(lfm8.isTabled && lfm8.key == ModelProfile.Key("lfm2.5-8b-a1b", 8))
        // Maxwell-V1-Flash is tabled for both 4-bit and 8-bit.
        let maxwell4 = ModelProfile.resolve(modelID: "maxwell-v1-flash-4bit", family: .maxwell,
                                            weightBits: 4, environment: [:])
        #expect(maxwell4.isTabled && maxwell4.key == ModelProfile.Key("maxwell-v1-flash", 4))
        let maxwell8 = ModelProfile.resolve(modelID: "maxwell-v1-flash-8bit", family: .maxwell,
                                            weightBits: 8, environment: [:])
        #expect(maxwell8.isTabled && maxwell8.key == ModelProfile.Key("maxwell-v1-flash", 8))
        // Gemma 4 26B-A4B's install carries mlx-community's repo id.
        let gemma = ModelProfile.resolve(modelID: "mlx-community/gemma-4-26b-a4b-it-4bit",
                                         family: .gemma4, weightBits: 4, environment: [:])
        #expect(gemma.isTabled && gemma.key == ModelProfile.Key("gemma-4-26b-a4b-it", 4))
        #expect(gemma.prefetchDepth == 1 && gemma.keepExpertCacheWired)
        #expect(gemma.sampling == GenerationDefaults.forFamily(.gemma4))
        #expect(gemma.slotLayout == .uniform)
        // Inkling 2 Mini is tabled for both 4-bit and 8-bit.
        for bits in [4, 8] {
            let inkling = ModelProfile.resolve(modelID: "inkling-2-mini", family: .inkling2,
                                               weightBits: bits, environment: [:])
            #expect(inkling.isTabled && inkling.key == ModelProfile.Key("inkling-2-mini", bits))
        }
        // Qwen4 35B-A3B is installed from a GGUF at 4-bit only; the install's
        // id names the quant (`qwen4-35b-a3b-ud-q4_k_m`).
        let qwen4 = ModelProfile.resolve(modelID: "qwen4-35b-a3b-ud-q4_k_m", family: .qwen38flash,
                                         weightBits: 4, environment: [:])
        #expect(qwen4.isTabled && qwen4.key == ModelProfile.Key("qwen4-35b-a3b", 4))
        #expect(qwen4.sampling == GenerationDefaults.qwen38Thinking)
        #expect(ModelProfile.table.count == 24)
    }

    /// The ids installs really carry, not the table's bare names: the
    /// download installer writes the width into `manifest.modelID`, and a
    /// lookup on the raw id silently missed every row. Every model the
    /// installer can fetch must reach its own row; draft heads fall back.
    @Test func everyInstallableModelIDReachesItsRow() {
        for source in SupportedModelSource.all {
            let id = source.modelID
            let bits = id.hasSuffix("-8bit") ? 8 : 4
            let isDraft = id.contains("-mtp")
            let family: ModelFamily = id.hasPrefix("qwen3.8")
                ? (isDraft ? .qwen38flashMTP : .qwen38flash)
                : (isDraft ? .qwen36MTP : .qwen36)
            let p = ModelProfile.resolve(modelID: id, family: family, weightBits: bits,
                                         environment: [:])
            #expect(p.isTabled == !isDraft, "\(id) tabled=\(p.isTabled)")
        }
        let ornith = ModelProfile.resolve(modelID: "ornith-1.5-35b-a3b-4bit", family: .qwen36,
                                          weightBits: 4, environment: [:])
        #expect(ornith.key == ModelProfile.Key("ornith-1.5-35b-a3b", 4))
        #expect(ornith.prefetchDepth == 1 && ornith.keepExpertCacheWired)
        // A converted install (no suffix) and a repo-style id land on the same row.
        let repo = ModelProfile.resolve(modelID: "mlx-community/qwen3.6-35b-a3b-8bit",
                                        family: .qwen36, weightBits: 8, environment: [:])
        #expect(repo.key == ModelProfile.Key("qwen3.6-35b-a3b", 8) && repo.isTabled)
    }

    @Test func modelsSharingAFamilyResolveIndependently() {
        // Same family, different keys: editing one row cannot move the other.
        let a = ModelProfile.resolve(modelID: "qwen-agentworld", family: .qwen36, weightBits: 4, environment: [:])
        let q = ModelProfile.resolve(modelID: "qwen3.6-35b-a3b", family: .qwen36, weightBits: 4, environment: [:])
        #expect(a.key != q.key)
        #expect(ModelProfile.table[a.key] != nil && ModelProfile.table[q.key] != nil)
    }

    @Test func tabledValuesMatchWhatWasMeasured() {
        let q38 = ModelProfile.resolve(modelID: "qwen3.8-flash-next", family: .qwen38flash, weightBits: 4, environment: [:])
        #expect(q38.expertCacheBudgetBytes == 10 << 30)
        // Depth 1 since 2026-09-21: the ring was re-measured and wins at both
        // prompt lengths now (7-token +15.7%, ~500-token +14.6%), which
        // supersedes the 2026-09-05 decision to leave it off.
        #expect(q38.prefetchDepth == 1)
        #expect(q38.keepExpertCacheWired)
        let q38b = ModelProfile.resolve(modelID: "qwen3.8-flash-next", family: .qwen38flash, weightBits: 8, environment: [:])
        #expect(q38b.expertCacheBudgetBytes == Int(9.5 * Double(1 << 30)))
        // Inferred from the 4-bit A/B (see the 8-bit row comment), not measured.
        #expect(q38b.prefetchDepth == 1)
        #expect(q38.sampling.temperature == 1.0 && q38.sampling.topP == 0.95)
        #expect(!q38.hcFused && !q38.qsaGPUSelect)
        // Qwen4 takes the fused gates (bit-identical, 2026-12-04), its GGUF
        // import included; the environment can still turn them off.
        for id in ["qwen4-35b-a3b", "qwen4-35b-a3b-ud-q4_k_m"] {
            let q4 = ModelProfile.resolve(modelID: id, family: .qwen38flash, weightBits: 4, environment: [:])
            #expect(q4.isTabled && q4.hcFused, "\(id)")
            // GPU key selection too (verified against the CPU sort, 2026-12-05).
            #expect(q4.qsaGPUSelect, "\(id)")
        }
        let q4cpu = ModelProfile.resolve(modelID: "qwen4-35b-a3b", family: .qwen38flash, weightBits: 4,
                                         environment: ["TINYTITAN_QSA_GPU_SELECT": "0"])
        #expect(!q4cpu.qsaGPUSelect)
        let q4off = ModelProfile.resolve(modelID: "qwen4-35b-a3b", family: .qwen38flash, weightBits: 4,
                                         environment: ["TINYTITAN_HC_FUSED": "0"])
        #expect(!q4off.hcFused)
        let q36 = ModelProfile.resolve(modelID: "qwen3.6-35b-a3b", family: .qwen36, weightBits: 8, environment: [:])
        #expect(q36.expertCacheBudgetBytes == 10 << 30)
        #expect(q36.keepExpertCacheWired)
        let q36four = ModelProfile.resolve(modelID: "qwen3.6-35b-a3b", family: .qwen36, weightBits: 4, environment: [:])
        #expect(q36four.expertCacheBudgetBytes == 9 << 30)
        #expect(q36.prefetchDepth == 1)
        #expect(q36.prefillChunkTokens == 4_096)
        #expect(q36.sampling == GenerationDefaults.house)
    }

    @Test func samplingRowsFollowTheirSeries() {
        let qwen36Series = GenerationDefaults.Sampling(temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95)
        let qwen38Series = GenerationDefaults.Sampling(temperature: 1.0, topK: GenerationDefaults.topK, topP: 0.95)
        let expected: [(String, ModelFamily, GenerationDefaults.Sampling)] = [
            ("qwen3.6-35b-a3b", .qwen36, qwen36Series),
            ("qwen-agentworld", .qwen36, qwen36Series),
            // A fine-tune does not inherit its base's sampling: KAT-Coder's own
            // generation_config.json asks for 1.0, so its rows must not be
            // swept along by the 0.6 the rest of the qwen36 series uses.
            ("kat-coder-v2.5", .qwen36, qwen38Series),
            ("qwen3.8-flash-next", .qwen38flash, qwen38Series),
            // Not a Qwen-named series: it keeps the house values until its own
            // card is checked.
            ("ornith-1.5-35b-a3b", .qwen36, GenerationDefaults.house),
        ]
        for (id, family, sampling) in expected {
            for bits in [4, 8] {
                let p = ModelProfile.resolve(modelID: id, family: family, weightBits: bits, environment: [:])
                #expect(p.sampling == sampling, "\(id) \(bits)-bit")
            }
        }
    }

    @Test func unknownModelFallsBackToItsFamily() {
        let p = ModelProfile.resolve(modelID: "qwen3.6-35b-a3b-mtp-4bit", family: .qwen36MTP, weightBits: 4, environment: [:])
        #expect(!p.isTabled)
        let f = RuntimeConfiguration.decodeTuning(family: .qwen36MTP, weightBits: 4)
        #expect(p.expertCacheBudgetBytes == f.expertCacheBudgetBytes)
        #expect(p.prefetchDepth == f.prefetchDepth)
        #expect(p.prefillChunkTokens == nil)
        #expect(p.sampling == GenerationDefaults.forFamily(.qwen36MTP))
    }

    @Test func environmentOverridesTheTable() {
        let env = ["TINYTITAN_ROUTER_TOPK_SIMD": "0", "TINYTITAN_HC_FUSED": "1",
                   "TINYTITAN_PREDICTIVE_PREFETCH": "1",
                   "TINYTITAN_QSA_GPU_SELECT": "verify"]
        let p = ModelProfile.resolve(modelID: "qwen3.6-35b-a3b", family: .qwen36, weightBits: 4, environment: env)
        #expect(!p.routerTopKSimd)
        #expect(p.hcFused)
        #expect(p.qsaGPUSelect)
        let off = ModelProfile.resolve(modelID: "qwen3.8-flash-next", family: .qwen38flash, weightBits: 4,
                                       environment: ["TINYTITAN_PREDICTIVE_PREFETCH": "0"])
        #expect(off.prefetchDepth == 0)
    }

    @Test func theRowDecidesWhetherTheCacheStaysWired() {
        // The tri-state `TINYTITAN_KEEP_WIRED` override is gone: it measured a
        // wash on decode (-0.37%) and the row's own value is the decision, so
        // every streaming row keeps its cache wired and a dense row does not.
        let streaming = ModelProfile.resolve(modelID: "qwen3.8-flash-next", family: .qwen38flash,
                                             weightBits: 4, environment: [:])
        #expect(streaming.keepExpertCacheWired, "the row wires it")
        let dense = ModelProfile.resolve(modelID: "qwen3.5-4b", family: .qwen35Dense,
                                         weightBits: 4, environment: [:])
        #expect(!dense.keepExpertCacheWired, "a dense install has no routed-expert cache")
    }

    @Test func summaryNamesTheKeyAndEveryKnob() {
        let p = ModelProfile.resolve(modelID: "qwen-agentworld", family: .qwen36, weightBits: 8, environment: [:])
        for needle in ["model=qwen-agentworld", "bits=8", "tabled", "budget=", "prefetch=1",
                       "chunk=4096", "topk_simd=true", "hc_fused=false", "keep_wired=true"] {
            #expect(p.summary.contains(needle), Comment(rawValue: needle))
        }
    }
}

@Suite struct GGUFImportProfileTests {
    /// A GGUF import is named after its file; it takes the base model's
    /// measured row, not the family default.
    @Test func ggufQuantSuffixesResolveToTheBaseRow() {
        for id in ["qwen3.6-35b-a3b-ud-q3_k_xl", "qwen3.6-35b-a3b-q3_k_m", "qwen3.6-35b-a3b-iq3_xxs",
                   "qwen3.6-35b-a3b-q8_0", "qwen3.6-35b-a3b-ud-iq2_m"] {
            #expect(ModelProfile.tableModelID(id) == "qwen3.6-35b-a3b", "\(id)")
            let profile = ModelProfile.resolve(modelID: id, family: .qwen36, weightBits: 4, environment: [:])
            #expect(profile.isTabled, "\(id)")
            #expect(profile.prefetchDepth == 1)
        }
        // Gemma 4's GGUF installs (named after Unsloth's files) take the
        // measured Gemma row: prefetch on, cache wired.
        for id in ["gemma-4-26b-a4b-it-ud-iq4_xs", "gemma-4-26b-a4b-it-ud-q4_k_s", "gemma-4-26b-a4b-it-q8_0"] {
            #expect(ModelProfile.tableModelID(id) == "gemma-4-26b-a4b-it", "\(id)")
            let profile = ModelProfile.resolve(modelID: id, family: .gemma4, weightBits: 4, environment: [:])
            #expect(profile.isTabled, "\(id)")
            #expect(profile.prefetchDepth == 1)
        }
        // Names that merely contain a q-digit are left alone.
        #expect(ModelProfile.tableModelID("qwen3.6-35b-a3b") == "qwen3.6-35b-a3b")
        #expect(ModelProfile.tableModelID("ornith-1.5-35b-a3b-4bit") == "ornith-1.5-35b-a3b")
        #expect(ModelProfile.tableModelID("qwen3.8-flash-next") == "qwen3.8-flash-next")
    }

    /// ISTA-DASLab's files put their method between the model and the quant.
    @Test func aMethodTagBeforeTheQuantResolvesToTheLongestTabledPrefix() {
        #expect(ModelProfile.tableModelID("inkling-2-mini-gsq-rco-iq3_s") == "inkling-2-mini")
        let profile = ModelProfile.resolve(modelID: "inkling-2-mini-gsq-rco-iq3_s", family: .inkling2,
                                           weightBits: 4, environment: [:])
        #expect(profile.isTabled)
        // Not a GGUF quant suffix: left to fall back to the family as before.
        #expect(ModelProfile.tableModelID("qwen3.6-35b-a3b-mtp") == "qwen3.6-35b-a3b-mtp")
        #expect(ModelProfile.tableModelID("unknown-model-q4_k_m") == "unknown-model")
    }

    /// A fine-tune named with its maker's prefix takes the row of the model
    /// it ends with; an exact row and a draft head are unaffected.
    @Test func aPrefixedFineTuneResolvesToItsBaseRow() {
        #expect(ModelProfile.tableModelID("swift-inkling-2-mini") == "inkling-2-mini")
        let profile = ModelProfile.resolve(modelID: "swift-inkling-2-mini", family: .inkling2,
                                           weightBits: 4, environment: [:])
        #expect(profile.isTabled)
        let base = ModelProfile.resolve(modelID: "inkling-2-mini", family: .inkling2,
                                        weightBits: 4, environment: [:])
        #expect(profile.expertCacheBudgetBytes == base.expertCacheBudgetBytes)
        #expect(profile.prefetchDepth == base.prefetchDepth)
        #expect(profile.keepExpertCacheWired == base.keepExpertCacheWired)
        // Every tabled name still resolves to itself.
        for id in ModelProfile.tabledModelIDs {
            #expect(ModelProfile.tableModelID(id) == id, "\(id)")
        }
        #expect(ModelProfile.tableModelID("qwen3.6-35b-a3b-mtp") == "qwen3.6-35b-a3b-mtp")
        #expect(ModelProfile.tableModelID("someones-model") == "someones-model")
    }
}
