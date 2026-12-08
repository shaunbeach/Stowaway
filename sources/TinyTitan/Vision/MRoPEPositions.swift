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

    /// Canvas layout only (MiniCPM-V 4.7): tokens after the run that belong
    /// to the image's frame -- its `</image>` marker and the marker or newline
    /// tokens directly after it. Zero for Qwen's layout.
    public let frameTail: Int

    public init(tokenStart: Int, gridHeight: Int, gridWidth: Int, frameTail: Int = 0) {
        self.tokenStart = tokenStart
        self.gridHeight = gridHeight
        self.gridWidth = gridWidth
        self.frameTail = frameTail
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
///
/// A plan may also start partway through a prompt, after a cached prefix: the
/// tokens from `start` on are walked from the rotary position the prefix left
/// (`start` plus its delta). Positions depend only on what precedes a token,
/// so that tail is exactly the whole-prompt plan's tail, and an image can
/// arrive in a continuation without re-reading what the cache holds.
public enum MRoPEPositions {
    /// How an image's tokens are placed.
    public enum Style: Sendable, Equatable {
        /// Qwen3-VL / Qwen 3.5: as described above.
        case qwen
        /// MiniCPM-V 4.7's canvas (`get_rope_index` with `mrope_mode =
        /// "canvas"`), for an image without slices: the image is wrapped as
        /// `<image>` run `</image>`, and with `c` the next text position the
        /// `<image>` marker takes (c, c - 1, c - 1), the cell (r, col) takes
        /// (c, c + r, c + col), `</image>` takes (c, c + h, c + w), any further
        /// tokens of the frame (`frameTail`) take (c, c, c), and the text after
        /// resumes at c + max(h, w) + 1.
        case canvas
    }

    public struct Plan: Sendable, Equatable {
        /// (temporal, height, width, unused) per planned token: the prompt's
        /// tokens from `firstToken` on, so `positions[i - firstToken]` is
        /// token `i`'s.
        public let positions: [SIMD4<Int32>]
        /// Rotary position of the token after the prompt, minus its index.
        public let delta: Int
        /// Index of the first planned token; 0 for a whole prompt.
        public let firstToken: Int
        /// What the tokens before `firstToken` left: the rotary position of
        /// a text token there is its index plus this (0 for a whole prompt).
        public let prefixDelta: Int

        public init(positions: [SIMD4<Int32>], delta: Int, firstToken: Int = 0, prefixDelta: Int = 0) {
            self.positions = positions
            self.delta = delta
            self.firstToken = firstToken
            self.prefixDelta = prefixDelta
        }

        /// Token `index`'s position.
        public func position(ofToken index: Int) -> SIMD4<Int32> {
            positions[index - firstToken]
        }
    }

    public enum PlanError: Error, Equatable, CustomStringConvertible {
        case spanOutOfRange(index: Int)
        case overlappingSpans(index: Int)
        case emptyGrid(index: Int)
        case badStart(start: Int, position: Int)

        public var description: String {
            switch self {
            case .spanOutOfRange(let index):
                "image \(index) extends past the end of the prompt"
            case .overlappingSpans(let index):
                "image \(index) overlaps the image before it"
            case .emptyGrid(let index):
                "image \(index) has an empty patch grid"
            case .badStart(let start, let position):
                "a plan cannot start at token \(start) with rotary position \(position)"
            }
        }
    }

    /// Plans tokens `start..<tokenCount` of a prompt `tokenCount` long.
    /// `images` are the images among those tokens, at their indices in the
    /// whole prompt. `position` is the rotary position of token `start`:
    /// `start` plus the delta the tokens before it left (0 after text alone),
    /// and it may not exceed `start`: an image only ever pulls positions
    /// behind the index, never ahead. `start` must not fall inside an
    /// image's frame; the images before it are the caller's.
    ///
    /// lint:allow-long one walk over the prompt, text runs and images in
    /// order; the two styles differ only inside an image's own tokens.
    public static func plan(tokenCount: Int, images: [VisionImageSpan],
                            style: Style = .qwen,
                            from start: Int = 0, position: Int? = nil) throws -> Plan {
        let firstPosition = position ?? start
        guard start >= 0, start <= tokenCount, firstPosition <= start, firstPosition >= 0 else {
            throw PlanError.badStart(start: start, position: firstPosition)
        }
        var positions: [SIMD4<Int32>] = []
        positions.reserveCapacity(tokenCount - start)
        var next = firstPosition
        var index = start
        for (imageIndex, image) in images.enumerated() {
            guard image.gridHeight > 0, image.gridWidth > 0 else {
                throw PlanError.emptyGrid(index: imageIndex)
            }
            // The canvas style's `<image>` marker precedes the run and
            // belongs to the frame.
            let frameStart = style == .canvas ? image.tokenStart - 1 : image.tokenStart
            let frameEnd = image.tokenEnd + (style == .canvas ? image.frameTail : 0)
            guard frameStart >= index else {
                throw PlanError.overlappingSpans(index: imageIndex)
            }
            guard frameEnd <= tokenCount, style == .qwen || image.frameTail >= 1 else {
                throw PlanError.spanOutOfRange(index: imageIndex)
            }
            while index < frameStart {
                let p = Int32(next)
                positions.append(SIMD4(p, p, p, 0))
                next += 1
                index += 1
            }
            let base = Int32(next)
            let h = Int32(image.gridHeight)
            let w = Int32(image.gridWidth)
            if style == .canvas {
                positions.append(SIMD4(base, max(base - 1, 0), max(base - 1, 0), 0))
            }
            for row in 0..<image.gridHeight {
                for column in 0..<image.gridWidth {
                    positions.append(SIMD4(base, base + Int32(row), base + Int32(column), 0))
                }
            }
            if style == .canvas {
                positions.append(SIMD4(base, base + h, base + w, 0))
                for _ in 1..<image.frameTail { positions.append(SIMD4(base, base, base, 0)) }
                next += Int(max(h, w)) + 1
            } else {
                next += Int(max(h, w))
            }
            index = frameEnd
        }
        while index < tokenCount {
            let p = Int32(next)
            positions.append(SIMD4(p, p, p, 0))
            next += 1
            index += 1
        }
        return Plan(positions: positions, delta: next - tokenCount, firstToken: start,
                    prefixDelta: firstPosition - start)
    }
}
