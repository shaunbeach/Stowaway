import Testing
import Stowaway
@testable import StowawayCLICore

@Suite struct CLIArgumentsTests {
    @Test func defaultsUseProductionGenerationValues() throws {
        let arguments = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        #expect(arguments.model == "m.gturbo")
        #expect(arguments.prompt == "hi")
        #expect(arguments.messagesFile == nil)
        #expect(arguments.maxNew == 1_024)
        #expect(arguments.maxContext == RuntimeConfiguration.nativeMaximumContextTokens)
        #expect(arguments.temperature == 0.6)
        #expect(arguments.topK == 20)
        #expect(arguments.topP == 0.95)
        #expect(arguments.repetitionPenalty == 1)
        #expect(arguments.seed == nil)
        #expect(arguments.stops.isEmpty)
        #expect(!arguments.quiet)
        #expect(arguments.prefillChunk == nil)
        #expect(arguments.kvCachePrecision == .int8)
        #expect(arguments.ropeScalingMode == .none)
        #expect(arguments.thinkingMode == .off)
    }

    @Test func kvPrecisionAndYaRNOptionsParse() throws {
        let yarn = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--kv-bits", "4", "--rope-scaling", "yarn",
        ])
        #expect(yarn.kvCachePrecision == .int4)
        #expect(yarn.ropeScalingMode == .yarn)
        #expect(yarn.maxContext == 1_048_576)
        let halfMillion = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--rope-scaling", "yarn", "--max-context", "524288",
        ])
        #expect(halfMillion.maxContext == 524_288)
        #expect(throws: ArgsError.self) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--rope-scaling", "yarn", "--max-context", "262144",
            ])
        }
    }

    @Test func prefillChunkParsesFixedAndAutoValues() throws {
        let fixed = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi", "--prefill-chunk", "4096",
        ])
        #expect(fixed.prefillChunk == .fixed(4_096))

        let automatic = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi", "--prefill-chunk", "auto",
        ])
        #expect(automatic.prefillChunk == .auto)

        #expect(throws: ArgsError.invalidValue(flag: "--prefill-chunk", value: "8192")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi", "--prefill-chunk", "8192",
            ])
        }
    }

    @Test func generationOptionsParseAndStopsRepeat() throws {
        let arguments = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--max-new", "32", "--max-context", "512",
            "--temperature", "0", "--top-k", "40", "--top-p", "0.95",
            "--repetition-penalty", "1.1", "--presence-penalty", "1.5",
            "--seed", "42",
            "--stop", "A", "--stop", "B", "--quiet",
        ])
        #expect(arguments.maxNew == 32)
        #expect(arguments.maxContext == 512)
        #expect(arguments.temperature == 0)
        #expect(arguments.topK == 40)
        #expect(arguments.topP == 0.95)
        #expect(arguments.repetitionPenalty == 1.1)
        #expect(arguments.presencePenalty == 1.5)
        #expect(arguments.presencePenaltyWasSet)
        #expect(arguments.seed == 42)
        #expect(arguments.stops == ["A", "B"])
        #expect(arguments.quiet)
    }

    @Test func presencePenaltyIsBoundedToTheOpenAIRange() throws {
        // Qwen3.8's instruct row is 1.5, so the flag has to accept it; outside
        // OpenAI's -2...2 is refused rather than clamped.
        let accepted = try Args.parse(["--model", "m", "--prompt", "x",
                                       "--presence-penalty", "-0.5"])
        #expect(accepted.presencePenalty == -0.5)
        #expect(accepted.presencePenaltyWasSet)
        #expect(throws: ArgsError.self) {
            try Args.parse(["--model", "m", "--prompt", "x", "--presence-penalty", "2.5"])
        }
    }

    @Test func contextArgumentAcceptsQwenMaximumAndRejectsLargerValues() throws {
        let maximum = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--max-context", "262144",
        ])
        #expect(maximum.maxContext == 262_144)
        #expect(throws: ArgsError.invalidValue(flag: "--max-context", value: "262145")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--max-context", "262145",
            ])
        }
    }

    @Test func topKZeroRequiresTopPToBeDisabled() throws {
        let disabled = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--top-k", "0", "--top-p", "1",
        ])
        #expect(disabled.topK == nil)
        #expect(disabled.topP == 1)

        #expect(throws: ArgsError.self) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi", "--top-k", "0",
            ])
        }
    }

    @Test func topKAboveKernelLimitRejected() {
        #expect(throws: ArgsError.invalidValue(flag: "--top-k", value: "257")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi", "--top-k", "257",
            ])
        }
    }

    @Test func conciseFlagParsesAndDefaultsOff() throws {
        let on = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi", "--concise",
        ])
        #expect(on.concise)
        let off = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        #expect(!off.concise)
    }

    @Test func thinkingModeParsesOnlyTheOfficialBinaryValues() throws {
        let on = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi", "--thinking", "on",
        ])
        #expect(on.thinkingMode == .on)
        #expect(throws: ArgsError.invalidValue(flag: "--thinking", value: "medium")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi", "--thinking", "medium",
            ])
        }
    }

    @Test func reasoningEffortParsesOnlyTheTemplateLevels() throws {
        let parsed = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--thinking", "on", "--reasoning-effort", "low",
        ])
        #expect(parsed.reasoningEffort == .low)
        let unset = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        #expect(unset.reasoningEffort == nil)
        // "high" is Inkling 2's default level; a family without it refuses it
        // when the model loads. "max" is no level Stowaway offers.
        #expect(try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--thinking", "on", "--reasoning-effort", "high",
        ]).reasoningEffort == .high)
        #expect(throws: ArgsError.invalidValue(flag: "--reasoning-effort",
                                               value: "max")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--thinking", "on", "--reasoning-effort", "max",
            ])
        }
    }

    @Test func reasoningEffortRequiresThinkingOn() {
        #expect(throws: ArgsError.invalidValue(
            flag: "--reasoning-effort", value: "low requires --thinking on")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--reasoning-effort", "low",
            ])
        }
    }

    @Test func helpListsExactlyThePublicOptions() {
        let expected: Set<String> = [
            "--model", "--prompt", "--messages-file", "--max-new", "--max-context",
            "--temperature", "--top-k", "--top-p", "--repetition-penalty",
            "--presence-penalty",
            "--seed", "--stop", "--quiet", "--help",
            "--rdadvise", "--expert-cache-slots", "--prefill-chunk", "--concise",
            "--kv-bits", "--kv-k-bits", "--kv-v-bits", "--gdn-snapshot-bits",
            "--rope-scaling", "--thinking", "--reasoning-effort",
            "--kld-base", "--kld-chunks",
        ]
        let words = Args.usage.split { $0.isWhitespace || $0 == "(" || $0 == ")" }
        let options = Set(words.map(String.init).filter { $0.hasPrefix("--") })
        #expect(options == expected)
    }

    @Test func unsupportedSelectorsAreRejected() {
        for flag in ["--runtime-profile", "--experiment-id", "-h"] {
            #expect(throws: ArgsError.unknownFlag(flag)) {
                _ = try Args.parse(["--model", "m.gturbo", "--prompt", "hi", flag])
            }
        }
    }

    @Test func modelAndPromptAreRequired() {
        #expect(throws: ArgsError.requiredMissing("--model")) {
            _ = try Args.parse(["--prompt", "hi"])
        }
        #expect(throws: ArgsError.modeMissing) {
            _ = try Args.parse(["--model", "m.gturbo"])
        }
    }

    @Test func messagesFileSelectsChatMode() throws {
        let arguments = try Args.parse([
            "--model", "m.gturbo", "--messages-file", "chat.json",
        ])
        #expect(arguments.prompt == nil)
        #expect(arguments.messagesFile == "chat.json")
    }

    @Test func promptAndMessagesFileAreMutuallyExclusive() {
        #expect(throws: ArgsError.mutuallyExclusive("--prompt", "--messages-file")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--messages-file", "chat.json",
            ])
        }
    }

    @Test func tempoFlagsParseAndDefaultOff() throws {
        let baseline = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        #expect(!baseline.tempo)
        #expect(baseline.tempoMinRank == nil)
        #expect(baseline.tempoBudget == nil)

        let tempo = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--tempo", "--tempo-min-rank", "2", "--tempo-budget", "1.5",
        ])
        #expect(tempo.tempo)
        #expect(tempo.tempoMinRank == 2)
        #expect(tempo.tempoBudget == 1.5)
    }

    @Test func asymmetricKVAndGDNSnapshotFlagsParseWithPrecedenceAndValidation() throws {
        let defaults = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        #expect(defaults.kvCacheKeyPrecision == .int8)
        #expect(defaults.kvCacheValuePrecision == .int8)
        #expect(defaults.gdnSnapshotPrecision == .fp32)

        // Explicit K8/V4 pair and order-independent override over --kv-bits.
        for extra in [
            ["--kv-k-bits", "8", "--kv-v-bits", "4"],
            ["--kv-v-bits", "4"],
            ["--kv-bits", "8", "--kv-v-bits", "4"],
            ["--kv-v-bits", "4", "--kv-bits", "8"],
            ["--kv-bits", "4", "--kv-k-bits", "8"],
            ["--kv-k-bits", "8", "--kv-bits", "4"],
        ] {
            let parsed = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"] + extra)
            #expect(parsed.kvCacheKeyPrecision == .int8, "flags=\(extra)")
            #expect(parsed.kvCacheValuePrecision == .int4, "flags=\(extra)")
        }

        let gdn8 = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi", "--gdn-snapshot-bits", "8",
        ])
        #expect(gdn8.gdnSnapshotPrecision == .q8_0)
        let gdn32 = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi", "--gdn-snapshot-bits", "32",
        ])
        #expect(gdn32.gdnSnapshotPrecision == .fp32)

        // Explicit K16/V8 pair (Inkling 2 asymmetric KV) and overrides.
        for extra in [
            ["--kv-k-bits", "16", "--kv-v-bits", "8"],
            ["--kv-k-bits", "16"],
            ["--kv-bits", "16", "--kv-v-bits", "8"],
            ["--kv-v-bits", "8", "--kv-bits", "16"],
        ] {
            let parsed = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"] + extra)
            #expect(parsed.kvCacheKeyPrecision == .fp16, "flags=\(extra)")
            #expect(parsed.kvCacheValuePrecision == .int8, "flags=\(extra)")
        }

        // Unsupported K/V pairs and bad widths fail fast.
        for bad in [
            ["--kv-k-bits", "4", "--kv-v-bits", "8"],
            ["--kv-k-bits", "4"],
            ["--kv-k-bits", "16", "--kv-v-bits", "4"],
            ["--kv-bits", "16", "--kv-v-bits", "4"],
            ["--kv-k-bits", "6"],
            ["--kv-v-bits", "2"],
            ["--gdn-snapshot-bits", "16"],
            ["--gdn-snapshot-bits", "4"],
        ] {
            #expect(throws: ArgsError.self, "expected failure for \(bad)") {
                _ = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"] + bad)
            }
        }
    }
}
