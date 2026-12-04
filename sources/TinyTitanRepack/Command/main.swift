import Foundation
import TinyTitanRepackCore

private let supportedModelNames = SupportedModelSource.all.map(\.name).joined(separator: "|")

private let usage = """
Usage:
  TinyTitanRepack [--model <\(supportedModelNames)>] --output <model.gturbo> [--overwrite] [--resume]
  TinyTitanRepack --input-snapshot <affine-safetensors-dir> --model-id <id> --output <model.gturbo> [--overwrite]
  TinyTitanRepack --input-gguf <model.gguf> --config-dir <original-repo-dir> --model-id <id> --output <model.gturbo> [--overwrite]
  TinyTitanRepack --input-gguf <model.gguf> --config-dir <original-repo-dir> --snapshot-only --output <snapshot-dir>
  TinyTitanRepack --discard-partial --output <model.gturbo>
  TinyTitanRepack --verify-install --input-gturbo <model.gturbo>
  TinyTitanRepack --help

The installer streams the selected Qwen 3.6 or text-only Ornith 1.5 checkpoint
(default: Ornith 8-bit) from Hugging Face and repackages it without materializing
the source checkpoint on disk. Set HF_TOKEN only if Hugging Face requests
authentication. A cancelled or interrupted download can be continued with
--resume or removed with --discard-partial.

--input-snapshot imports a completed local MLX-affine safetensors snapshot.
It is intended for reproducibly derived sidecars such as Ornith's native MTP
draft and does not support --resume because no network payload is involved.

--input-gguf installs a llama.cpp GGUF of a supported architecture (qwen35moe:
Qwen 3.5/3.6 35B-A3B, Ornith; inkling2_loop: Inkling 2 Mini; gemma4: Gemma 4
26B-A4B). Routed experts keep the GGUF's own blocks (K-quants, Q8_0, the legacy
Q4/Q5 types, IQ2-IQ4); the other weights are requantized to 8-bit.
--config-dir holds the original model's config.json, tokenizer and chat
template. A split GGUF is named by any of its shards. --snapshot-only writes
the converted snapshot to --output and stops before installing, for building
a snapshot from parts (e.g. the GGUF's experts with residents from elsewhere)
that --input-snapshot then installs.
"""

private struct Arguments {
    var model = SupportedModelSource.default
    var modelExplicit = false
    var output: String?
    var overwrite = false
    var snapshotOnly = false
    var resume = false
    var discardPartial = false
    var verifyInstall = false
    var inputGTurbo: String?
    var inputSnapshot: String?
    var localModelID: String?
    var draftHead = false
    var shareNgramTable = false
    var inputGGUF: String?
    var configDir: String?

    static func parse(_ values: [String]) throws -> Arguments {
        var parsed = Arguments()
        var index = 1
        while index < values.count {
            let flag = values[index]
            switch flag {
            case "--help":
                throw ParseError.help
            case "--overwrite":
                parsed.overwrite = true
                index += 1
            case "--snapshot-only":
                parsed.snapshotOnly = true
                index += 1
            case "--resume":
                parsed.resume = true
                index += 1
            case "--discard-partial":
                parsed.discardPartial = true
                index += 1
            case "--verify-install":
                parsed.verifyInstall = true
                index += 1
            case "--model":
                guard index + 1 < values.count else {
                    throw ParseError.missingValue(flag)
                }
                guard let source = SupportedModelSource.named(values[index + 1]) else {
                    throw ParseError.invalidMode(
                        "unknown model \"\(values[index + 1])\"; supported: "
                        + SupportedModelSource.all.map(\.name).joined(separator: ", "))
                }
                parsed.model = source
                parsed.modelExplicit = true
                index += 2
            case "--draft-head":
                parsed.draftHead = true
                index += 1
            case "--share-ngram-table":
                parsed.shareNgramTable = true
                index += 1
            case "--output", "--input-gturbo", "--input-snapshot", "--model-id",
                 "--input-gguf", "--config-dir":
                guard index + 1 < values.count else {
                    throw ParseError.missingValue(flag)
                }
                if flag == "--input-gguf" {
                    parsed.inputGGUF = values[index + 1]
                } else if flag == "--config-dir" {
                    parsed.configDir = values[index + 1]
                } else if flag == "--output" {
                    parsed.output = values[index + 1]
                } else if flag == "--input-gturbo" {
                    parsed.inputGTurbo = values[index + 1]
                } else if flag == "--input-snapshot" {
                    parsed.inputSnapshot = values[index + 1]
                } else {
                    parsed.localModelID = values[index + 1]
                }
                index += 2
            default:
                throw ParseError.unknown(flag)
            }
        }

        guard !(parsed.resume && parsed.discardPartial) else {
            throw ParseError.invalidMode("--resume and --discard-partial are mutually exclusive")
        }
        if parsed.discardPartial {
            guard parsed.output != nil else {
                throw ParseError.missingRequired("--output")
            }
            guard parsed.inputGTurbo == nil,
                  parsed.inputSnapshot == nil,
                  parsed.localModelID == nil,
                  !parsed.modelExplicit,
                  !parsed.overwrite,
                  !parsed.verifyInstall else {
                throw ParseError.invalidMode("--discard-partial only accepts --output")
            }
            return parsed
        }
        if parsed.snapshotOnly, parsed.inputGGUF == nil {
            throw ParseError.invalidMode("--snapshot-only goes with --input-gguf")
        }
        if parsed.inputGGUF != nil || parsed.configDir != nil {
            try parsed.validateGGUFImport()
            return parsed
        }
        if parsed.inputSnapshot != nil || parsed.localModelID != nil {
            guard parsed.inputSnapshot != nil else {
                throw ParseError.missingRequired("--input-snapshot")
            }
            guard parsed.localModelID != nil else {
                throw ParseError.missingRequired("--model-id")
            }
            guard parsed.output != nil else {
                throw ParseError.missingRequired("--output")
            }
            guard !parsed.modelExplicit,
                  parsed.inputGTurbo == nil,
                  !parsed.resume,
                  !parsed.discardPartial,
                  !parsed.verifyInstall else {
                throw ParseError.invalidMode(
                    "local snapshot import accepts only --input-snapshot, --model-id, --output, --draft-head, --share-ngram-table, and --overwrite")
            }
            return parsed
        }
        if parsed.verifyInstall {
            guard parsed.inputGTurbo != nil else {
                throw ParseError.missingRequired("--input-gturbo")
            }
            guard parsed.output == nil, !parsed.overwrite, !parsed.resume else {
                throw ParseError.invalidMode("verification accepts only --input-gturbo")
            }
        } else {
            guard parsed.output != nil else {
                throw ParseError.missingRequired("--output")
            }
            guard parsed.inputGTurbo == nil else {
                throw ParseError.invalidMode("--input-gturbo requires --verify-install")
            }
        }
        return parsed
    }
}

extension Arguments {
    func validateGGUFImport() throws {
        guard inputGGUF != nil else { throw ParseError.missingRequired("--input-gguf") }
        guard configDir != nil else { throw ParseError.missingRequired("--config-dir") }
        guard localModelID != nil || snapshotOnly else { throw ParseError.missingRequired("--model-id") }
        guard output != nil else { throw ParseError.missingRequired("--output") }
        guard !(snapshotOnly && overwrite) else {
            throw ParseError.invalidMode("--snapshot-only writes a new directory; it takes no --overwrite")
        }
        guard inputSnapshot == nil, inputGTurbo == nil, !modelExplicit, !resume,
              !discardPartial, !verifyInstall, !draftHead, !shareNgramTable else {
            throw ParseError.invalidMode(
                "GGUF import accepts only --input-gguf, --config-dir, --model-id, --output, --overwrite and --snapshot-only")
        }
    }
}

/// Converts the GGUF into a staged snapshot beside the output, imports that,
/// and removes the staging directory once the install is complete.
private func runGGUFImport(_ arguments: Arguments) async -> Int32 {
    guard let gguf = arguments.inputGGUF, let configDir = arguments.configDir,
          let output = arguments.output else { return 2 }
    // --snapshot-only: the snapshot is the product, written where asked.
    let staging = arguments.snapshotOnly ? output : output + ".gguf-staging"
    if arguments.snapshotOnly, FileManager.default.fileExists(atPath: output) {
        printError("--snapshot-only: \(output) already exists; give a new directory")
        return 2
    }
    do {
        let started = Date()
        let converted = try GGUFSnapshotConverter.convert(gguf: gguf, configDir: configDir,
                                                          stagingDir: staging)
        print("Converted \(converted.tensorCount) tensors in \(Int(Date().timeIntervalSince(started))) s")
        for layer in converted.expertLayers.keys.sorted() {
            print("  layer \(layer) experts: \(converted.expertLayers[layer]!)")
        }
        if !converted.skippedTensors.isEmpty {
            print("Left out \(converted.skippedTensors.count) tensors the install does not use: "
                  + converted.skippedTensors.prefix(3).joined(separator: ", ")
                  + (converted.skippedTensors.count > 3 ? ", ..." : ""))
        }
        if arguments.snapshotOnly {
            print("Snapshot: \(staging)")
            return 0
        }
        let result = try await RemoteStreamingRepacker.runLocalSnapshot(
            options: LocalSnapshotRepackOptions(inputSnapshotDir: staging, outputDir: output,
                                                modelID: arguments.localModelID ?? "",
                                                overwrite: arguments.overwrite))
        try? FileManager.default.removeItem(atPath: staging)
        print("Installed GGUF")
        print("Model: \(result.outputDir)")
        return 0
    } catch {
        printError("GGUF import failed: \(error)\n(the staged snapshot is kept at \(staging))")
        return 1
    }
}

private enum ParseError: Error, CustomStringConvertible {
    case help
    case unknown(String)
    case missingValue(String)
    case missingRequired(String)
    case invalidMode(String)

    var description: String {
        switch self {
        case .help: return "help"
        case .unknown(let flag): return "unknown argument: \(flag)"
        case .missingValue(let flag): return "missing value for \(flag)"
        case .missingRequired(let flag): return "missing required argument: \(flag)"
        case .invalidMode(let message): return message
        }
    }
}

private func printError(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

private func run(_ values: [String]) async -> Int32 {
    let arguments: Arguments
    do {
        arguments = try Arguments.parse(values)
    } catch ParseError.help {
        print(usage)
        return 0
    } catch {
        printError("error: \(error)\n\n\(usage)")
        return 2
    }

    if arguments.discardPartial, let output = arguments.output {
        do {
            try RemoteStreamingRepacker.discardPartial(outputDirectory: output)
            print("Discarded saved download for \(output)")
            return 0
        } catch {
            printError("discard failed: \(error)")
            return 1
        }
    }

    if arguments.verifyInstall, let input = arguments.inputGTurbo {
        do {
            let result = try VerifiedInstallTool.run(
                options: VerifyInstallOptions(inputGTurbo: input))
            print("Verified \(result.fileCount) files (\(result.bytesVerified) bytes)")
            print("Receipt: \(result.receiptPath)")
            return 0
        } catch {
            printError("verification failed: \(error)")
            return 1
        }
    }

    if arguments.inputGGUF != nil {
        return await runGGUFImport(arguments)
    }

    if let input = arguments.inputSnapshot,
       let modelID = arguments.localModelID,
       let output = arguments.output {
        do {
            let result = try await RemoteStreamingRepacker.runLocalSnapshot(
                options: LocalSnapshotRepackOptions(
                    inputSnapshotDir: input,
                    outputDir: output,
                    modelID: modelID,
                    draftHead: arguments.draftHead,
                    shareNgramTable: arguments.shareNgramTable,
                    overwrite: arguments.overwrite))
            print("Imported local snapshot")
            print("Source fingerprint: \(result.resolvedCommit)")
            print("Model: \(result.outputDir)")
            return 0
        } catch {
            printError("local import failed: \(error)")
            return 1
        }
    }

    guard let output = arguments.output else { return 2 }
    let source = arguments.model
    let options = source.installOptions(
        outputDirectory: URL(fileURLWithPath: output),
        overwrite: arguments.overwrite,
        token: ProcessInfo.processInfo.environment["HF_TOKEN"],
        resume: arguments.resume)
    do {
        let result = try await RemoteStreamingRepacker(options: options).run()
        print("Installed \(source.displayName)")
        print("Source revision: \(result.resolvedCommit)")
        print("Model: \(result.outputDir)")
        return 0
    } catch {
        printError("install failed: \(error)")
        return 1
    }
}

exit(await run(CommandLine.arguments))
