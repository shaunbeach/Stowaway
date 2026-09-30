import Foundation

/// One image inside a prompt: where its placeholder run starts and the merged
/// patch grid it stands for. The run is `gridHeight * gridWidth` tokens long,
/// row-major, and each token is replaced by one row of the image's embedding.
public struct VisionImageSpan: Sendable, Equatable {
    /// Index of the first placeholder token in the prompt.
    public let tokenStart: Int
    /// Rows of the merged grid (patch rows / spatial merge size).
    public let gridHeight: Int
    /// Columns of the merged grid.
    public let gridWidth: Int

    public init(tokenStart: Int, gridHeight: Int, gridWidth: Int) {
        self.tokenStart = tokenStart
        self.gridHeight = gridHeight
        self.gridWidth = gridWidth
    }

    public var tokenCount: Int { gridHeight * gridWidth }
    public var tokenEnd: Int { tokenStart + tokenCount }
}

/// Qwen3-VL / Qwen 3.5 multimodal rotary positions (`get_rope_index` in
/// transformers), for a prompt of still images.
///
/// Text tokens take consecutive positions, the same in all three components.
/// An image starting where the next text position would be, `p`, gives its
/// token at grid cell (r, c) the position (p, p + r, p + c), and the text after
/// it resumes at `p + max(h, w)`. So after an image a token's position is no
/// longer its index: `delta` is how far the position after the prompt sits
/// from the prompt's length, and decode adds it to every KV index.
public enum MRoPEPositions {
    public struct Plan: Sendable, Equatable {
        /// (temporal, height, width, unused) per prompt token.
        public let positions: [SIMD4<Int32>]
        /// Rotary position of the token after the prompt, minus its index.
        public let delta: Int
    }

    public enum PlanError: Error, Equatable, CustomStringConvertible {
        case spanOutOfRange(index: Int)
        case overlappingSpans(index: Int)
        case emptyGrid(index: Int)

        public var description: String {
            switch self {
            case .spanOutOfRange(let index):
                "image \(index) extends past the end of the prompt"
            case .overlappingSpans(let index):
                "image \(index) overlaps the image before it"
            case .emptyGrid(let index):
                "image \(index) has an empty patch grid"
            }
        }
    }

    public static func plan(tokenCount: Int, images: [VisionImageSpan]) throws -> Plan {
        var positions: [SIMD4<Int32>] = []
        positions.reserveCapacity(tokenCount)
        var next = 0
        var index = 0
        for (imageIndex, image) in images.enumerated() {
            guard image.gridHeight > 0, image.gridWidth > 0 else {
                throw PlanError.emptyGrid(index: imageIndex)
            }
            guard image.tokenStart >= index else {
                throw PlanError.overlappingSpans(index: imageIndex)
            }
            guard image.tokenEnd <= tokenCount else {
                throw PlanError.spanOutOfRange(index: imageIndex)
            }
            while index < image.tokenStart {
                let p = Int32(next)
                positions.append(SIMD4(p, p, p, 0))
                next += 1
                index += 1
            }
            let base = Int32(next)
            for row in 0..<image.gridHeight {
                for column in 0..<image.gridWidth {
                    positions.append(SIMD4(base, base + Int32(row), base + Int32(column), 0))
                }
            }
            next += max(image.gridHeight, image.gridWidth)
            index = image.tokenEnd
        }
        while index < tokenCount {
            let p = Int32(next)
            positions.append(SIMD4(p, p, p, 0))
            next += 1
            index += 1
        }
        return Plan(positions: positions, delta: next - tokenCount)
    }
}
