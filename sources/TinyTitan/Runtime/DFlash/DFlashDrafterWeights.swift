import Foundation
import Darwin
import Metal
import TinyTitanFormat

/// An installed DFlash2 drafter's weights, mapped for the GPU and checked:
/// the manifest (`DFlashManifestV1`, its own geometry consistent), the
/// receipt or a full SHA-256 of the weights, and every tensor's dtype, shape
/// and payload against the manifest's tensor table. `checkPairing` then says
/// whether a target can host it.
///
/// The drafter is not a `Model`: it has no tokenizer, experts or head, and it
/// is never run by the MoE forward pass, so it does not take a `ModelFamily`.
/// Its manifest names its family (`qwen4_dflash2`) and the target it needs.
public final class DFlashDrafterWeights {
    let manifest: DFlashManifestV1
    let directoryURL: URL
    private let resident: ResidentBuffer
    /// Every tensor by its GGUF name, offsets relative to `buffer`.
    let tensors: [String: TensorView]

    var buffer: MTLBuffer { resident.buffer }
    public var modelID: String { manifest.modelID }
    public var weightsBytes: UInt64 { UInt64(resident.buffer.length) }

    /// Loads the drafter at `directoryURL`. With a receipt present the receipt
    /// is trusted (as for every install, `ModelIntegrityPolicy.resolved`);
    /// without one the weights file is hashed in full.
    public static func load(directoryURL: URL, device: MTLDevice,
                            integrityPolicy: ModelIntegrityPolicy? = nil) throws -> DFlashDrafterWeights {
        let directory = try GTurboModelDirectory(rootURL: directoryURL)
        let manifestFD: Int32
        do {
            manifestFD = try directory.openFile(DFlashManifestV1.fileName)
        } catch ModelError.missingFile {
            throw ModelError.partialInstall(path: directoryURL.path)
        }
        defer { close(manifestFD) }
        let manifestData = try directory.readMetadata(fileDescriptor: manifestFD,
                                                      relativePath: DFlashManifestV1.fileName,
                                                      maxBytes: 1 << 20)
        guard DFlashManifestV1.isDFlashManifest(manifestData) else {
            throw ModelError.unsupportedArchitecture(detail: "\(directoryURL.path) is not a DFlash drafter install")
        }
        let manifest: DFlashManifestV1
        do {
            manifest = try DFlashManifestV1.decode(manifestData)
        } catch {
            throw ModelError.indexCorrupt(detail: "DFlash manifest: \(error)")
        }
        let manifestSha = Sha256Verifier.hashData(manifestData)
        guard let weightsEntry = manifest.files[DFlashManifestV1.weightsFileName] else {
            throw ModelError.missingFile(name: DFlashManifestV1.weightsFileName)
        }
        let weightsFD = try directory.openFile(DFlashManifestV1.weightsFileName)
        defer { close(weightsFD) }
        var info = stat()
        guard fstat(weightsFD, &info) == 0 else {
            throw ModelError.posixFailed(call: "fstat(\(DFlashManifestV1.weightsFileName))", errno: errno)
        }
        guard UInt64(info.st_size) == weightsEntry.size else {
            throw ModelError.tensorSizeMismatch(name: DFlashManifestV1.weightsFileName,
                                                expected: weightsEntry.size, actual: UInt64(info.st_size))
        }

        switch integrityPolicy ?? ModelIntegrityPolicy.resolved(directoryURL: directoryURL) {
        case .sizeCheckTrustedReceipt:
            let receipt = try VerifiedInstallReceiptReader.load(directoryURL: directoryURL)
            try VerifiedInstallReceiptReader.validate(
                receipt, directoryURL: directoryURL,
                files: manifest.files.mapValues { (size: $0.size, sha256: $0.sha256) },
                manifestSha256: manifestSha, manifestSize: UInt64(manifestData.count))
        case .fullSha256:
            let sha = try Sha256Verifier.hashFile(fileDescriptor: weightsFD,
                                                  displayName: DFlashManifestV1.weightsFileName)
            guard sha.lowercased() == weightsEntry.sha256.lowercased() else {
                throw ModelError.checksumMismatch(file: DFlashManifestV1.weightsFileName)
            }
        }

        let (header, entries) = try readIndex(fd: weightsFD)
        do {
            try manifest.checkEntries(entries)
        } catch {
            throw ModelError.indexCorrupt(detail: "\(DFlashManifestV1.weightsFileName): \(error)")
        }
        let resident = try ResidentBuffer(
            fileURL: directoryURL.appendingPathComponent(DFlashManifestV1.weightsFileName),
            fileOffset: header.indexSize, residentSize: header.residentSize,
            device: device, fileDescriptor: weightsFD)
        var tensors: [String: TensorView] = [:]
        for entry in entries {
            func relative(_ offset: UInt64, _ size: UInt64) -> UInt64 { size == 0 ? 0 : offset - header.indexSize }
            tensors[entry.name] = TensorView(
                buffer: resident.buffer,
                offset: relative(entry.fileOffset, entry.sizeBytes), length: entry.sizeBytes,
                scaleOffset: relative(entry.scaleOffset, entry.scaleSize), scaleLength: entry.scaleSize,
                biasOffset: relative(entry.biasOffset, entry.biasSize), biasLength: entry.biasSize,
                shape: (entry.shape[0], entry.shape[1], entry.shape[2], entry.shape[3]),
                dtype: entry.dtype)
        }
        return DFlashDrafterWeights(manifest: manifest, directoryURL: directoryURL,
                                    resident: resident, tensors: tensors)
    }

    private init(manifest: DFlashManifestV1, directoryURL: URL, resident: ResidentBuffer,
                 tensors: [String: TensorView]) {
        self.manifest = manifest
        self.directoryURL = directoryURL
        self.resident = resident
        self.tensors = tensors
    }

    /// Whether `directoryURL` holds a DFlash drafter install (judged by its
    /// manifest's magic only), so a model scanner can name it rather than
    /// report its manifest as unreadable.
    public static func isDrafterDirectory(_ directoryURL: URL) -> Bool {
        let url = directoryURL.appendingPathComponent(DFlashManifestV1.fileName)
        guard let size = (try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? UInt64,
              size <= 1 << 20, let data = try? Data(contentsOf: url) else { return false }
        return DFlashManifestV1.isDFlashManifest(data)
    }

    /// The tensor named `name`; the load already checked that every expected
    /// tensor is present, so a miss here is a programming error reported as one.
    func tensor(_ name: String) throws -> TensorView {
        guard let view = tensors[name] else { throw ModelError.tensorNotFound(name: name) }
        return view
    }

    /// Whether a target with this geometry can host the drafter: the family
    /// its manifest names, the same hidden width and vocabulary (the drafter
    /// reads the target's hidden states and uses its embedding and head), and
    /// enough layers for the deepest tap.
    public func checkPairing(targetFamily: String, hiddenSize: Int, vocabSize: Int, numLayers: Int) throws {
        let t = manifest.target
        var problems: [String] = []
        if targetFamily != t.family { problems.append("family \(targetFamily), needs \(t.family)") }
        if hiddenSize != t.hiddenSize { problems.append("hidden \(hiddenSize), needs \(t.hiddenSize)") }
        if vocabSize != t.vocabSize { problems.append("vocabulary \(vocabSize), needs \(t.vocabSize)") }
        if numLayers < t.minLayers { problems.append("\(numLayers) layers, needs \(t.minLayers)") }
        guard problems.isEmpty else {
            throw ModelError.unsupportedArchitecture(
                detail: "DFlash drafter \(manifest.modelID) cannot run beside this target: "
                    + problems.joined(separator: "; "))
        }
    }

    /// Header and entries of the weights file's index.
    private static func readIndex(fd: Int32) throws -> (GTurboResidentIndexHeaderV1, [GTurboResidentIndexEntryV1]) {
        func pread(_ count: Int, at offset: off_t) throws -> Data {
            var data = Data(count: count)
            let got = data.withUnsafeMutableBytes { Darwin.pread(fd, $0.baseAddress!, count, offset) }
            guard got == count else {
                throw ModelError.indexCorrupt(detail: "short read of the drafter index")
            }
            return data
        }
        let headerData = try pread(GTurboFormatV1.residentHeaderBytes, at: 0)
        do {
            let header = try headerData.withUnsafeBytes { try GTurboResidentIndexCodec.decodeHeader($0) }
            guard header.indexSize <= GTurboFormatV1.residentIndexMaxBytes else {
                throw ModelError.indexCorrupt(detail: "drafter index exceeds the format cap")
            }
            let region = try pread(Int(header.indexSize), at: 0)
            let entries = try region.withUnsafeBytes { try GTurboResidentIndexCodec.decodeRegion($0, header: header) }
            return (header, entries)
        } catch let error as ModelError {
            throw error
        } catch {
            throw ModelError.indexCorrupt(detail: "drafter index: \(error)")
        }
    }
}
