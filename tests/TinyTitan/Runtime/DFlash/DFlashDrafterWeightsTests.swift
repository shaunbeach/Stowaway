import Foundation
import Metal
import Testing
import TinyTitanFormat

@testable import TinyTitan
@testable import TinyTitanRepackCore

/// The runtime side of a drafter install: a toy drafter directory laid out the
/// way the importer lays one out (its layout, index encoder and receipt
/// writer), then mapped by `DFlashDrafterWeights`. No model and no GGUF.
@Suite(.serialized) struct DFlashDrafterWeightsTests {
    static func manifest(files: [String: DFlashManifestV1.FileEntry] = [:]) -> DFlashManifestV1 {
        DFlashManifestV1(modelID: "toy-drafter", hiddenSize: 64, numLayers: 1, numHeads: 2, numKVHeads: 1,
                         headDim: 32, ffnIntermediate: 64, ropeTheta: 1e4, rmsEps: 1e-6, blockSize: 8,
                         convTaps: 2, convGroupSize: 16, selectorRank: 64, selectorTopK: 4,
                         targetLayers: [2, 3], slidingWindow: 16, causal: true, logitScale: 1,
                         maskTokenID: 15, vocabSize: 16,
                         target: .init(family: "qwen38flash", hiddenSize: 64, vocabSize: 16, minLayers: 4),
                         source: .init(fileName: "toy.gguf", size: 1, sha256: "00", name: nil),
                         files: files)
    }

    /// Writes a drafter directory whose tensors hold a recognizable byte
    /// pattern; `tamper` edits the weights after the manifest and receipt
    /// are written. Returns the directory.
    static func install(tamper: ((inout Data) -> Void)? = nil, receipt: Bool = true) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("dflash-weights-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let skeleton = manifest(files: [DFlashManifestV1.weightsFileName: .init(size: 1, sha256: "00")])
        let (entries, size) = GGUFDFlashImporter.layout(skeleton.expectedTensors())
        let indexSize = GTurboResidentIndexCodec.indexSize(names: entries.map(\.name))
        var weights = try GTurboResidentIndexCodec.encode(entries: entries, residentSize: size - indexSize)
        weights.append(Data(count: Int(size) - weights.count))
        for (i, entry) in entries.enumerated() {
            weights[Int(entry.fileOffset)] = UInt8(i + 1)
        }
        let sha = Sha256Verifier.hashData(weights)
        let final = manifest(files: [DFlashManifestV1.weightsFileName: .init(size: UInt64(weights.count), sha256: sha)])
        let manifestData = try final.encoded()
        try manifestData.write(to: dir.appendingPathComponent(DFlashManifestV1.fileName))
        if receipt {
            try VerifiedInstallReceiptWriter.encode(
                outputDir: dir.path, manifestSha256: Sha256Verifier.hashData(manifestData),
                manifestSize: UInt64(manifestData.count), sourceRepoID: nil, sourceRevision: "00",
                toolVersion: "test",
                files: [RepackAudit.OutputFile(relativePath: DFlashManifestV1.weightsFileName,
                                               size: UInt64(weights.count), sha256: sha)])
                .write(to: dir.appendingPathComponent(VerifiedInstallReceiptReader.fileName))
        }
        tamper?(&weights)
        try weights.write(to: dir.appendingPathComponent(DFlashManifestV1.weightsFileName))
        return dir
    }

    static var device: MTLDevice? { MTLCreateSystemDefaultDevice() }

    @Test func mapsEveryTensorAtItsPayload() throws {
        guard let device = Self.device else { return }
        let dir = try Self.install()
        defer { try? FileManager.default.removeItem(at: dir) }
        let drafter = try DFlashDrafterWeights.load(directoryURL: dir, device: device,
                                                    integrityPolicy: .sizeCheckTrustedReceipt)
        let specs = Self.manifest().expectedTensors()
        #expect(drafter.tensors.count == specs.count)
        #expect(drafter.modelID == "toy-drafter")
        let base = drafter.buffer.contents().assumingMemoryBound(to: UInt8.self)
        for (i, spec) in specs.enumerated() {
            let view = try drafter.tensor(spec.name)
            #expect(view.buffer === drafter.buffer)
            #expect(base[Int(view.offset)] == UInt8(i + 1), "\(spec.name)")
            if case .affine8(let rows, let columns) = spec.storage {
                #expect(view.dtype == 0 && view.length == UInt64(rows * columns))
                #expect(view.scaleLength == UInt64(rows * columns / 64 * 2) && view.biasLength == view.scaleLength)
            } else {
                #expect(view.dtype == 3 && view.scaleLength == 0)
            }
        }
        #expect(DFlashDrafterWeights.isDrafterDirectory(dir))
    }

    @Test func fullHashCatchesAChangedByteAndTheReceiptCatchesASwap() throws {
        guard let device = Self.device else { return }
        let changed = try Self.install(tamper: { $0[$0.count - 1] ^= 0xFF })
        defer { try? FileManager.default.removeItem(at: changed) }
        #expect(throws: ModelError.checksumMismatch(file: DFlashManifestV1.weightsFileName)) {
            try DFlashDrafterWeights.load(directoryURL: changed, device: device, integrityPolicy: .fullSha256)
        }
        // The receipt binds the directory path: a copy elsewhere is refused.
        let original = try Self.install()
        defer { try? FileManager.default.removeItem(at: original) }
        let moved = original.deletingLastPathComponent().appendingPathComponent("moved-\(UUID().uuidString)")
        try FileManager.default.copyItem(at: original, to: moved)
        defer { try? FileManager.default.removeItem(at: moved) }
        #expect(throws: (any Error).self) {
            try DFlashDrafterWeights.load(directoryURL: moved, device: device, integrityPolicy: .sizeCheckTrustedReceipt)
        }
        _ = try DFlashDrafterWeights.load(directoryURL: moved, device: device, integrityPolicy: .fullSha256)
    }

    @Test func pairingNamesWhatDoesNotFit() throws {
        guard let device = Self.device else { return }
        let dir = try Self.install(receipt: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let drafter = try DFlashDrafterWeights.load(directoryURL: dir, device: device, integrityPolicy: .fullSha256)
        try drafter.checkPairing(targetFamily: "qwen38flash", hiddenSize: 64, vocabSize: 16, numLayers: 4)
        do {
            try drafter.checkPairing(targetFamily: "qwen35moe", hiddenSize: 64, vocabSize: 32, numLayers: 3)
            Issue.record("a mismatched target was accepted")
        } catch {
            let text = "\(error)"
            #expect(text.contains("qwen35moe") && text.contains("vocabulary 32") && text.contains("3 layers"))
        }
    }

    @Test func aTargetInstallIsNotADrafter() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("not-dflash-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"magic": "GTURBO", "files": {}}"#.utf8).write(to: dir.appendingPathComponent("manifest.json"))
        #expect(!DFlashDrafterWeights.isDrafterDirectory(dir))
        guard let device = Self.device else { return }
        #expect(throws: (any Error).self) {
            try DFlashDrafterWeights.load(directoryURL: dir, device: device, integrityPolicy: .fullSha256)
        }
    }
}
