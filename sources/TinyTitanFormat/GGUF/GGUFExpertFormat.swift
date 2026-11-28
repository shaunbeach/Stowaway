import Foundation

/// A GGUF block format a routed expert matrix is kept in, byte for byte as the
/// GGUF ships it (docs/gguf-import-plan.md). Raw values are the format codes
/// `gguf_blocks.metal` switches on.
public enum GGUFExpertBlockFormat: UInt32, Sendable, CaseIterable {
    case q3K = 1
    case q4K = 2
    case q5K = 3
    case q6K = 4
    case q8_0 = 5

    /// The manifest's scheme name for a matrix in this format.
    public var scheme: String { "gguf_" + kernelSuffix }

    /// The suffix of the kernels that read it (`moe_phase1_gate_up_act_gguf_q3_k`).
    public var kernelSuffix: String {
        switch self {
        case .q3K: "q3_k"
        case .q4K: "q4_k"
        case .q5K: "q5_k"
        case .q6K: "q6_k"
        case .q8_0: "q8_0"
        }
    }

    public init?(scheme: String) {
        guard let format = Self.allCases.first(where: { $0.scheme == scheme }) else { return nil }
        self = format
    }

    /// The GGML type with the same block layout.
    public init?(ggmlTypeName name: String) {
        switch name.uppercased() {
        case "Q3_K": self = .q3K
        case "Q4_K": self = .q4K
        case "Q5_K": self = .q5K
        case "Q6_K": self = .q6K
        case "Q8_0": self = .q8_0
        default: return nil
        }
    }

    /// Values per block.
    public var blockValues: Int { self == .q8_0 ? 32 : 256 }

    /// Bytes per block.
    public var blockBytes: Int {
        switch self {
        case .q3K: 110
        case .q4K: 144
        case .q5K: 176
        case .q6K: 210
        case .q8_0: 34
        }
    }

    /// Bytes in a row of `columns` values, or nil when the row is not a whole
    /// number of blocks (or the kernels' sixteen-value chunks).
    public func rowBytes(columns: Int) -> Int? {
        guard columns > 0, columns % blockValues == 0, columns % 16 == 0 else { return nil }
        return columns / blockValues * blockBytes
    }
}

/// One layer's routed experts in GGUF blocks: gate and up share a format
/// (the phase-1 kernel reads both), down may differ (Q3_K_M widens some
/// layers' down projection to Q4_K).
public struct GGUFExpertFormats: Sendable, Equatable, Hashable {
    public var gateUp: GGUFExpertBlockFormat
    public var down: GGUFExpertBlockFormat

    public init(gateUp: GGUFExpertBlockFormat, down: GGUFExpertBlockFormat) {
        self.gateUp = gateUp
        self.down = down
    }
}
