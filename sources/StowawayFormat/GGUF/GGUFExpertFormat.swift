import Foundation

/// A GGUF block format a routed expert matrix is kept in, byte for byte as the
/// GGUF ships it (docs/studies/gguf-import.md). Raw values are the format codes
/// `gguf_blocks.metal` switches on.
public enum GGUFExpertBlockFormat: UInt32, Sendable, CaseIterable {
    case q3K = 1
    case q4K = 2
    case q5K = 3
    case q6K = 4
    case q8_0 = 5
    case iq2XXS = 6
    case iq2XS = 7
    case iq2S = 8
    case iq3XXS = 9
    case iq3S = 10
    case iq4NL = 11
    case iq4XS = 12
    case q4_0 = 13
    case q4_1 = 14
    case q5_0 = 15
    case q5_1 = 16
    case q2_0 = 17
    /// NVFP4 in GGUF's block layout, with a per-matrix fp32 scale beside it
    /// (`<role>_scales`, 16 bytes).
    case nvfp4 = 18
    case iq1S = 19
    /// IQ1_S's grid with 3-bit scales per sixteen values and no fp16 field
    /// of its own (the block scale is spread over the scale words' top nibbles).
    case iq1M = 20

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
        case .iq2XXS: "iq2_xxs"
        case .iq2XS: "iq2_xs"
        case .iq2S: "iq2_s"
        case .iq3XXS: "iq3_xxs"
        case .iq3S: "iq3_s"
        case .iq4NL: "iq4_nl"
        case .iq4XS: "iq4_xs"
        case .q4_0: "q4_0"
        case .q4_1: "q4_1"
        case .q5_0: "q5_0"
        case .q5_1: "q5_1"
        case .q2_0: "q2_0"
        case .nvfp4: "nvfp4"
        case .iq1S: "iq1_s"
        case .iq1M: "iq1_m"
        }
    }

    public init?(scheme: String) {
        guard let format = Self.allCases.first(where: { $0.scheme == scheme }) else { return nil }
        self = format
    }

    /// The GGML type with the same block layout.
    public init?(ggmlTypeName name: String) {
        guard let format = Self.allCases.first(where: { $0.kernelSuffix == name.lowercased() }) else {
            return nil
        }
        self = format
    }

    /// Values per block.
    public var blockValues: Int {
        switch self {
        case .q8_0, .iq4NL, .q4_0, .q4_1, .q5_0, .q5_1: 32
        case .q2_0, .nvfp4: 64
        default: 256
        }
    }

    /// Bytes per block.
    public var blockBytes: Int {
        switch self {
        case .q3K: 110
        case .q4K: 144
        case .q5K: 176
        case .q6K: 210
        case .q8_0: 34
        case .iq2XXS: 66
        case .iq2XS: 74
        case .iq2S: 82
        case .iq3XXS: 98
        case .iq3S: 110
        case .iq4NL, .q4_0, .q2_0: 18
        case .iq4XS: 136
        case .q4_1: 20
        case .q5_0: 22
        case .q5_1: 24
        case .nvfp4: 36
        case .iq1S: 50
        case .iq1M: 56
        }
    }

    /// Whether the matrix must carry a separate fp32 scale the kernels
    /// multiply the accumulated sum by. Any GGUF matrix may carry one (a file
    /// that requantized NVFP4 into another format keeps its `.scale`); NVFP4
    /// always does.
    public var hasMatrixScale: Bool { self == .nvfp4 }

    /// Nominal bits per weight a file names this format by (Q3_K -> 3), as
    /// recorded in the manifest.
    public var nominalBits: Int {
        switch self {
        case .iq1S, .iq1M: 1
        case .iq2XXS, .iq2XS, .iq2S, .q2_0: 2
        case .q3K, .iq3XXS, .iq3S: 3
        case .q4K, .iq4NL, .iq4XS, .q4_0, .q4_1, .nvfp4: 4
        case .q5K, .q5_0, .q5_1: 5
        case .q6K: 6
        case .q8_0: 8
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
