import Testing
@testable import Stowaway

@Suite struct RuntimeConfigurationTests {
    /// Inkling 2 stores 16-bit K/V unless 8-bit is opted in, and everything
    /// that describes its cache reads this, so a 16-bit snapshot is never filed
    /// under an 8-bit prompt-cache domain. Other families keep the request.
    @Test func effectiveKVPrecisionPinsInklingTo16BitUnlessOptedIn() {
        let optIn = ["STOWAWAY_INKLING_KV8": "1"]
        for requested in KVCachePrecision.allCases {
            #expect(KVCachePrecision.effective(requested: requested, family: .inkling2,
                                               environment: [:]) == .fp16)
            #expect(KVCachePrecision.effective(requested: requested, family: .inkling2,
                                               environment: optIn)
                    == (requested == .fp16 ? .fp16 : .int8))
            #expect(KVCachePrecision.effective(requested: requested, family: .qwen36,
                                               environment: optIn) == requested)
            #expect(KVCachePrecision.effective(requested: requested, family: .gemma4,
                                               environment: [:]) == requested)
        }
    }

    @Test func publicContextChoicesReachQwenMaximum() {
        #expect(RuntimeConfiguration.supportedContextTokens
            == [4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144])
        #expect(RuntimeConfiguration.supportedContextTokens.last
            == RuntimeConfiguration.nativeMaximumContextTokens)
        #expect(RuntimeConfiguration.supportedYaRNContextTokens == [524_288, 1_048_576])
    }

    @Test func productionDefaultsAreStable() throws {
        let runtime = try RuntimeConfiguration(
            expertCacheSlots: 16,
            expertCachePolicy: .lfu,
            rdadvisePolicy: .off,
            prefillEnabled: true,
            prefillChunkTokens: 128,
            prefillAttentionPath: .fullTensorOps2DPreferred,
            forceLogitsHead: false)
        #expect(runtime.fp16RingEnabled)
        #expect(runtime.expertCacheSlots == 16)
        #expect(runtime.expertCachePolicy == .lfu)
        #expect(runtime.rdadvisePolicy == .off)
        #expect(!runtime.rdadviseEnabled)
        #expect(runtime.prefillPolicy == .chunked)
        #expect(runtime.prefillChunkTokens == 128)
        #expect(runtime.prefillAttentionPath == .fullTensorOps2DPreferred)
        #expect(runtime.headPath == .fusedRows)
        #expect(runtime.decodeExpertExecution == .hitFixup)
        #expect(runtime.kvCachePrecision == .int8)
        #expect(runtime.ropeScalingMode == .none)
    }

    @Test func contextScalingValidationIsFailClosed() throws {
        let native = try RuntimeConfiguration()
        try native.validate(maxContext: 262_144)
        #expect(throws: RuntimeConfigurationError.self) {
            try native.validate(maxContext: 524_288)
        }
        let yarn = try RuntimeConfiguration(ropeScalingMode: .yarn,
                                            yarnContextTokens: 524_288)
        try yarn.validate(maxContext: 524_288)
        #expect(throws: RuntimeConfigurationError.self) {
            try yarn.validate(maxContext: 1_048_576)
        }
    }

    @Test func retainedControlsReachTypedRuntime() throws {
        let runtime = try RuntimeConfiguration(
            expertCacheSlots: 32,
            expertCachePolicy: .lru,
            rdadvisePolicy: .adaptive,
            prefillEnabled: false,
            prefillChunkTokens: 64,
            prefillAttentionPath: .causalTiled,
            forceLogitsHead: true,
            decodeExpertExecution: .barrier)
        #expect(runtime.expertCacheSlots == 32)
        #expect(runtime.modelExpertCachePolicy == .lru)
        #expect(runtime.rdadviseEnabled)
        #expect(runtime.prefillConfig == .off)
        #expect(runtime.prefillAttentionPath == .causalTiled)
        #expect(runtime.headPath == .logits)
        #expect(runtime.decodeExpertExecution == .barrier)
    }

    @Test func decodeExpertExecutionEnvironmentIsFailClosed() throws {
        #expect(try RuntimeDecodeExpertExecution.environmentValue([:]) == .hitFixup)
        #expect(try RuntimeDecodeExpertExecution.environmentValue([
            "STOWAWAY_DECODE_EXPERT_EXECUTION": "barrier",
        ]) == .barrier)
        #expect(try RuntimeDecodeExpertExecution.environmentValue([
            "STOWAWAY_DECODE_EXPERT_EXECUTION": "gpu-residency",
        ]) == .gpuResidency)
        #expect(throws: RuntimeConfigurationError.self) {
            try RuntimeDecodeExpertExecution.environmentValue([
                "STOWAWAY_DECODE_EXPERT_EXECUTION": "typo",
            ])
        }
    }

    @Test func expertIOSynchronizationEnvironmentIsFailClosed() throws {
        #expect(try RuntimeExpertIOSynchronization.environmentValue([:]) == .host)
        #expect(try RuntimeExpertIOSynchronization.environmentValue([
            "STOWAWAY_EXPERT_IO_SYNC": "event",
        ]) == .event)
        #expect(throws: RuntimeConfigurationError.self) {
            try RuntimeExpertIOSynchronization.environmentValue([
                "STOWAWAY_EXPERT_IO_SYNC": "typo",
            ])
        }
    }

    @Test func expertIOSubmissionEnvironmentIsFailClosed() throws {
        #expect(try RuntimeExpertIOSubmission.environmentValue([:]) == .deferred)
        #expect(try RuntimeExpertIOSubmission.environmentValue([
            "STOWAWAY_EXPERT_IO_SUBMISSION": "immediate",
        ]) == .immediate)
        #expect(throws: RuntimeConfigurationError.self) {
            try RuntimeExpertIOSubmission.environmentValue([
                "STOWAWAY_EXPERT_IO_SUBMISSION": "typo",
            ])
        }
    }

    @Test(arguments: [32, 64, 128, 256, 512, 1_024, 2_048, 4_096])
    func productionPrefillSupportsPublicChunkSizes(_ chunkTokens: Int) throws {
        let runtime = try RuntimeConfiguration(prefillChunkTokens: chunkTokens)
        #expect(runtime.prefillConfig.mode == .chunked)
        #expect(runtime.prefillConfig.chunkTokens == chunkTokens)
    }

    @Test func kvCachePrecisionPairValidatesSupportedCombinations() throws {
        let fp16 = try KVCachePrecisionPair(key: .fp16, value: .fp16)
        let k16v8 = try KVCachePrecisionPair(key: .fp16, value: .int8)
        let int8 = try KVCachePrecisionPair(key: .int8, value: .int8)
        let int4 = try KVCachePrecisionPair(key: .int4, value: .int4)
        let k8v4 = try KVCachePrecisionPair(key: .int8, value: .int4)
        #expect(fp16.label == "16-bit" && fp16.digestToken == "16")
        #expect(k16v8.label == "k16-v8" && k16v8.digestToken == "k16v8" && !k16v8.isSymmetric)
        #expect(int8.label == "8-bit" && int8.digestToken == "8")
        #expect(int4.label == "4-bit" && int4.digestToken == "4")
        #expect(k8v4.label == "k8-v4" && k8v4.digestToken == "k8v4" && !k8v4.isSymmetric)

        for (k, v) in [(KVCachePrecision.int4, KVCachePrecision.int8),
                       (.fp16, .int4), (.int8, .fp16), (.int4, .fp16)] {
            #expect(throws: RuntimeConfigurationError.unsupportedKVCachePrecisionPair(key: k, value: v)) {
                _ = try KVCachePrecisionPair(key: k, value: v)
            }
            #expect(throws: RuntimeConfigurationError.unsupportedKVCachePrecisionPair(key: k, value: v)) {
                _ = try RuntimeConfiguration(kvCacheKeyPrecision: k, kvCacheValuePrecision: v)
            }
        }

        // Inkling 2 honors explicit K16/V8 directly without STOWAWAY_INKLING_KV8,
        // while keeping default symmetric K8/V8 and unsupported K8/V4 pinned to K16/V16.
        #expect(KVCachePrecisionPair.effective(requested: k16v8, family: .inkling2, environment: [:]) == k16v8)
        #expect(KVCachePrecisionPair.effective(requested: k16v8, family: .qwen36, environment: [:]) == k16v8)
        #expect(KVCachePrecisionPair.effective(requested: int8, family: .inkling2, environment: [:])
                == KVCachePrecisionPair(symmetric: .fp16))
        #expect(KVCachePrecisionPair.effective(requested: k8v4, family: .qwen36, environment: [:]) == k8v4)
        #expect(KVCachePrecisionPair.effective(requested: k8v4, family: .inkling2, environment: [:])
                == KVCachePrecisionPair(symmetric: .fp16))
        #expect(KVCachePrecisionPair.effective(requested: k8v4, family: .inkling2,
                                               environment: ["STOWAWAY_INKLING_KV8": "1"])
                == KVCachePrecisionPair(symmetric: .int8))

        let optIn = try RuntimeConfiguration(
            kvCacheKeyPrecision: .int8,
            kvCacheValuePrecision: .int4,
            gdnSnapshotPrecision: .q8_0)
        #expect(optIn.kvCacheKeyPrecision == .int8)
        #expect(optIn.kvCacheValuePrecision == .int4)
        #expect(optIn.gdnSnapshotPrecision == .q8_0)
    }
}
