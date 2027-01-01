import Foundation

/// Serializable description of every persistent inference-state buffer needed
/// to resume a prompt without replaying its cached tokens.
public struct InferenceStateSnapshotDescriptor: Codable, Equatable, Sendable {
    public static let currentVersion = 1

    public let version: Int
    public let position: Int
    public let kvSegmentLengths: [Int]
    public let gdnSegmentLengths: [Int]
    public let payloadBytes: Int
    /// Distance between a token's rotary position and its KV index that a
    /// Qwen image prompt leaves behind (see `RealForwardRunner+Vision`); nil
    /// for zero, which is every text sequence and every snapshot written
    /// before images could be snapshotted.
    public let ropePositionOffset: Int?
    /// True when the KV holds image rows. Nil for false.
    public let holdsImages: Bool?
    /// The sparse indexer's layers (Qwen4), in payload order, and per layer
    /// its raw-key then pooled-block bytes. Nil for a model without one, so
    /// every other family's snapshot and its metadata are as they were.
    public let indexerLayers: [Int]?
    public let indexerSegmentLengths: [Int]?
    /// The n-gram block's convolution window, then its token context (Int32,
    /// nearest first). Nil for a model without the block.
    public let pleSegmentLengths: [Int]?
    /// Storage format of the Gated-DeltaNet recurrent state `S` inside
    /// `gdnSegmentLengths`. Nil means FP32 (default, matching every snapshot
    /// written before Q8_0 snapshot compression existed); `"q8_0"` means
    /// 32-element Q8_0 blocks unpacked back to FP32 on restore.
    public let gdnStateFormat: String?
    /// Lightweight per-layer list of hot/active routed expert IDs captured
    /// with this snapshot (`"expert_warm"` in metadata JSON). Nil for dense
    /// models or snapshots written before `expert_warm` hints existed; older
    /// snapshots decode cleanly with `nil`.
    public let expertWarm: [[Int]]?

    private enum CodingKeys: String, CodingKey {
        case version
        case position
        case kvSegmentLengths
        case gdnSegmentLengths
        case payloadBytes
        case ropePositionOffset
        case holdsImages
        case indexerLayers
        case indexerSegmentLengths
        case pleSegmentLengths
        case gdnStateFormat
        case expertWarm = "expert_warm"
    }

    public init(version: Int = currentVersion,
                position: Int,
                kvSegmentLengths: [Int],
                gdnSegmentLengths: [Int],
                payloadBytes: Int,
                ropePositionOffset: Int? = nil,
                holdsImages: Bool? = nil,
                indexerLayers: [Int]? = nil,
                indexerSegmentLengths: [Int]? = nil,
                pleSegmentLengths: [Int]? = nil,
                gdnStateFormat: String? = nil,
                expertWarm: [[Int]]? = nil) {
        self.version = version
        self.position = position
        self.kvSegmentLengths = kvSegmentLengths
        self.gdnSegmentLengths = gdnSegmentLengths
        self.payloadBytes = payloadBytes
        self.ropePositionOffset = ropePositionOffset == 0 ? nil : ropePositionOffset
        self.holdsImages = holdsImages == true ? true : nil
        self.indexerLayers = indexerLayers?.isEmpty == false ? indexerLayers : nil
        self.indexerSegmentLengths = indexerSegmentLengths?.isEmpty == false
            ? indexerSegmentLengths : nil
        self.pleSegmentLengths = pleSegmentLengths?.isEmpty == false ? pleSegmentLengths : nil
        self.gdnStateFormat = (gdnStateFormat == nil
            || gdnStateFormat == GDNSnapshotPrecision.fp32.label)
            ? nil : gdnStateFormat
        self.expertWarm = expertWarm?.contains(where: { !$0.isEmpty }) == true
            ? expertWarm : nil
    }

    /// Resolved GDN state snapshot format, or nil if `gdnStateFormat` names an
    /// unrecognized encoding (so restore fails closed with `invalidLayout`).
    public var resolvedGDNSnapshotPrecision: GDNSnapshotPrecision? {
        guard let gdnStateFormat else { return .fp32 }
        switch gdnStateFormat {
        case GDNSnapshotPrecision.fp32.label: return .fp32
        case GDNSnapshotPrecision.q8_0.label: return .q8_0
        default: return nil
        }
    }

    /// Every segment, in payload order: K/V, recurrent state, indexer, n-gram.
    public var allSegmentLengths: [Int] {
        kvSegmentLengths + gdnSegmentLengths
            + (indexerSegmentLengths ?? []) + (pleSegmentLengths ?? [])
    }
}

/// In-memory inference-state checkpoint. The payload is a concatenation of the
/// K/V segments, the recurrent-state segments, and, for Qwen4, the sparse
/// indexer's key caches and the n-gram block's state.
public struct InferenceStateSnapshot: Equatable, Sendable {
    public let descriptor: InferenceStateSnapshotDescriptor
    public let payload: Data

    public init(descriptor: InferenceStateSnapshotDescriptor, payload: Data) {
        self.descriptor = descriptor
        self.payload = payload
    }
}

public enum InferenceStateSnapshotError: Error, Equatable, CustomStringConvertible {
    case unsupportedVersion(Int)
    case invalidPosition(Int)
    case invalidLayout
    case invalidPayloadSize(expected: Int, actual: Int)
    case exceedsLimit(bytes: Int, limit: Int)
    case integerOverflow
    /// A live subsystem's state is not carried by the snapshot, so a restore
    /// would leave the previous conversation's buffers mixed into this prefix.
    case stateNotInSnapshot(String)
    /// Streaming restore finished reading the payload, but its SHA-256 did not
    /// match the recorded metadata digest.
    case checksumMismatch(expected: String, actual: String)
    /// Underlying POSIX file I/O failure during streaming snapshot save/restore.
    case ioFailure(String)

    public var description: String {
        switch self {
        case .unsupportedVersion(let version):
            "unsupported inference-state snapshot version: \(version)"
        case .invalidPosition(let position):
            "invalid inference-state snapshot position: \(position)"
        case .invalidLayout:
            "inference-state snapshot layout does not match the loaded runtime"
        case .invalidPayloadSize(let expected, let actual):
            "inference-state snapshot payload is \(actual) bytes; expected \(expected)"
        case .exceedsLimit(let bytes, let limit):
            "inference-state snapshot requires \(bytes) bytes; cache limit is \(limit)"
        case .integerOverflow:
            "inference-state snapshot size overflow"
        case .stateNotInSnapshot(let feature):
            "inference-state snapshot does not carry \(feature) state, and restoring "
                + "would leave the previous conversation's buffers in place"
        case .checksumMismatch(let expected, let actual):
            "inference-state snapshot SHA-256 mismatch (expected \(expected), actual \(actual))"
        case .ioFailure(let detail):
            "inference-state snapshot I/O failure: \(detail)"
        }
    }
}

extension InferenceStateSnapshotDescriptor {
    public func validatedPayloadBytes() throws -> Int {
        guard resolvedGDNSnapshotPrecision != nil else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        // Two lengths, raw and pooled, per indexer layer; both or neither.
        guard (indexerLayers?.count ?? 0) * 2 == (indexerSegmentLengths?.count ?? 0) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        var total = 0
        for length in allSegmentLengths {
            guard length >= 0 else { throw InferenceStateSnapshotError.invalidLayout }
            let (next, overflow) = total.addingReportingOverflow(length)
            guard !overflow else { throw InferenceStateSnapshotError.integerOverflow }
            total = next
        }
        guard total == payloadBytes else {
            throw InferenceStateSnapshotError.invalidPayloadSize(
                expected: total,
                actual: payloadBytes)
        }
        return total
    }
}
