import Foundation
import Metal
import Testing
@testable import TinyTitan
import TinyTitanValidationSupport

/// Multimodal rotary positions: the planner against transformers'
/// `get_rope_index`, and the prefill kernel against the reference formula.
@Suite struct MRoPETests {
    // MARK: - Planner

    /// text x3, a 2x3 image, text x2, a 1x2 image, text x1. Expected values are
    /// transformers' `Qwen3VLModel.get_rope_index` (v5, which Qwen 3.5 uses)
    /// for the same layout.
    @Test func planMatchesTransformersRopeIndex() throws {
        let images = [VisionImageSpan(tokenStart: 3, gridHeight: 2, gridWidth: 3),
                      VisionImageSpan(tokenStart: 11, gridHeight: 1, gridWidth: 2)]
        let plan = try MRoPEPositions.plan(tokenCount: 14, images: images)
        let expected: [(Int32, Int32, Int32)] = [
            (0, 0, 0), (1, 1, 1), (2, 2, 2),
            (3, 3, 3), (3, 3, 4), (3, 3, 5), (3, 4, 3), (3, 4, 4), (3, 4, 5),
            (6, 6, 6), (7, 7, 7),
            (8, 8, 8), (8, 8, 9),
            (10, 10, 10),
        ]
        #expect(plan.positions.map { [$0.x, $0.y, $0.z] } == expected.map { [$0.0, $0.1, $0.2] })
        // The token after the prompt sits at position 11, index 14.
        #expect(plan.delta == -3)
    }

    /// MiniCPM-V 4.7's canvas: text x2, `<image>`, a 2x3 image, `</image>`,
    /// "\n", text x2. Expected values follow transformers'
    /// `MiniCPMV4_7Model.get_rope_index`: the frame's base coat is the next
    /// text position (2), `<image>` sits one step outside the canvas,
    /// `</image>` on its far corner, the newline (a marker) keeps the base
    /// coat, and the text after resumes at 2 + max(2, 3) + 1.
    @Test func canvasPlanMatchesMiniCPMRopeIndex() throws {
        let image = VisionImageSpan(tokenStart: 3, gridHeight: 2, gridWidth: 3, frameTail: 2)
        let plan = try MRoPEPositions.plan(tokenCount: 13, images: [image], style: .canvas)
        let expected: [(Int32, Int32, Int32)] = [
            (0, 0, 0), (1, 1, 1),
            (2, 1, 1),
            (2, 2, 2), (2, 2, 3), (2, 2, 4), (2, 3, 2), (2, 3, 3), (2, 3, 4),
            (2, 4, 5), (2, 2, 2),
            (6, 6, 6), (7, 7, 7),
        ]
        #expect(plan.positions.map { [$0.x, $0.y, $0.z] } == expected.map { [$0.0, $0.1, $0.2] })
        #expect(plan.delta == 8 - 13)
        // A canvas image needs its `</image>` inside the prompt.
        #expect(throws: MRoPEPositions.PlanError.spanOutOfRange(index: 0)) {
            try MRoPEPositions.plan(tokenCount: 9, images: [
                VisionImageSpan(tokenStart: 3, gridHeight: 2, gridWidth: 3)], style: .canvas)
        }
    }

    @Test func textOnlyPlanIsTheIdentity() throws {
        let plan = try MRoPEPositions.plan(tokenCount: 5, images: [])
        #expect(plan.positions == (0..<5).map { SIMD4(Int32($0), Int32($0), Int32($0), 0) })
        #expect(plan.delta == 0)
    }

    /// A tall image advances by its height, a wide one by its width.
    @Test func imageAdvancesByItsLongerSide() throws {
        let tall = try MRoPEPositions.plan(
            tokenCount: 13, images: [VisionImageSpan(tokenStart: 0, gridHeight: 4, gridWidth: 3)])
        #expect(tall.positions[12] == SIMD4(4, 4, 4, 0))
        #expect(tall.delta == 5 - 13)
        // One text token, twelve image tokens (last at (1, 2, 6)), then text
        // at 1 + 6.
        let wide = try MRoPEPositions.plan(
            tokenCount: 14, images: [VisionImageSpan(tokenStart: 1, gridHeight: 2, gridWidth: 6)])
        #expect(wide.positions[12] == SIMD4(1, 2, 6, 0))
        #expect(wide.positions[13] == SIMD4(7, 7, 7, 0))
    }

    @Test func planRejectsBadSpans() {
        #expect(throws: MRoPEPositions.PlanError.spanOutOfRange(index: 0)) {
            try MRoPEPositions.plan(tokenCount: 4, images: [VisionImageSpan(tokenStart: 1, gridHeight: 2, gridWidth: 2)])
        }
        #expect(throws: MRoPEPositions.PlanError.overlappingSpans(index: 1)) {
            try MRoPEPositions.plan(tokenCount: 20, images: [
                VisionImageSpan(tokenStart: 0, gridHeight: 2, gridWidth: 2),
                VisionImageSpan(tokenStart: 3, gridHeight: 1, gridWidth: 1)])
        }
        #expect(throws: MRoPEPositions.PlanError.emptyGrid(index: 0)) {
            try MRoPEPositions.plan(tokenCount: 4, images: [VisionImageSpan(tokenStart: 0, gridHeight: 0, gridWidth: 2)])
        }
    }

    // MARK: - Continuation

    /// A plan started after a prefix, at the rotary position the prefix left,
    /// is the whole-prompt plan's tail exactly, with the same delta: so an
    /// image can arrive in a continuation of a cached prompt. Every start that
    /// does not cut an image's frame, for prompts with several images, in
    /// both styles.
    @Test(arguments: [MRoPEPositions.Style.qwen, .canvas])
    func continuationPlanIsTheWholePlansTail(style: MRoPEPositions.Style) throws {
        let canvas = style == .canvas
        let images = [VisionImageSpan(tokenStart: 4, gridHeight: 2, gridWidth: 3, frameTail: canvas ? 2 : 0),
                      VisionImageSpan(tokenStart: 15, gridHeight: 3, gridWidth: 1, frameTail: canvas ? 1 : 0),
                      VisionImageSpan(tokenStart: 22, gridHeight: 1, gridWidth: 4, frameTail: canvas ? 2 : 0)]
        let tokenCount = 33
        let whole = try MRoPEPositions.plan(tokenCount: tokenCount, images: images, style: style)
        func frame(_ image: VisionImageSpan) -> Range<Int> {
            (image.tokenStart - (canvas ? 1 : 0))..<(image.tokenEnd + (canvas ? image.frameTail : 0))
        }
        var checked = 0
        for start in 0...tokenCount where !images.contains(where: {
            frame($0).contains(start) && frame($0).lowerBound != start
        }) {
            let before = images.filter { frame($0).upperBound <= start }
            let after = images.filter { frame($0).lowerBound >= start }
            // The position a text token at `start` would take: what the
            // prefix left, as the runner reads it from the slot's offset.
            let prefix = try MRoPEPositions.plan(tokenCount: start, images: before, style: style)
            let tail = try MRoPEPositions.plan(tokenCount: tokenCount, images: after, style: style,
                                               from: start, position: start + prefix.delta)
            #expect(tail.firstToken == start)
            #expect(tail.prefixDelta == prefix.delta)
            #expect(tail.positions == Array(whole.positions[start...]), "start \(start)")
            #expect(tail.delta == whole.delta, "start \(start)")
            if start < tokenCount { #expect(tail.position(ofToken: start) == whole.positions[start]) }
            checked += 1
        }
        #expect(checked > 15)
    }

    @Test func continuationPlanRejectsABadStart() {
        // A rotary position ahead of the index: no prefix leaves that.
        #expect(throws: MRoPEPositions.PlanError.badStart(start: 3, position: 4)) {
            try MRoPEPositions.plan(tokenCount: 8, images: [], from: 3, position: 4)
        }
        #expect(throws: MRoPEPositions.PlanError.badStart(start: 9, position: 9)) {
            try MRoPEPositions.plan(tokenCount: 8, images: [], from: 9)
        }
        // An image before the start belongs to the prefix, not the plan.
        #expect(throws: MRoPEPositions.PlanError.overlappingSpans(index: 0)) {
            try MRoPEPositions.plan(tokenCount: 12, images: [
                VisionImageSpan(tokenStart: 1, gridHeight: 2, gridWidth: 2)], from: 3, position: 3)
        }
    }

    // MARK: - Kernel

    private static let headDim = 256
    private static let heads = 4
    private static let rotaryDim = 64
    private static let theta: Float = 10_000_000
    private static let sections = SIMD2<UInt32>(11, 10)

    private static func block(rows: Int, seed: UInt64) -> [Float16] {
        var rng = SeedTree(seed).key("mrope")
        return (0..<(rows * heads * headDim)).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
    }

    private static func run(_ input: [Float16], positions: [SIMD4<Int32>]?, start: UInt32) throws -> [Float16] {
        let ctx = try MetalContext()
        let rope = try PrefillRoPE(context: ctx)
        let data = try #require(Fp16Buffer.make(ctx.device, halves: input))
        let rows = input.count / (heads * headDim)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        if let positions {
            let buffer = try #require(positions.withUnsafeBytes {
                ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
            })
            try rope.encodeMRoPENeoxSubdim(commandBuffer: cb, data: data, positions: buffer,
                                           sections: sections, queryCount: UInt32(rows),
                                           headDim: UInt32(headDim), numHeads: UInt32(heads),
                                           rotaryDim: UInt32(rotaryDim),
                                           tokenStrideElements: UInt32(heads * headDim), theta: theta)
        } else {
            try rope.encodeNeoxSubdim(commandBuffer: cb, data: data, startPosition: start,
                                      queryCount: UInt32(rows), headDim: UInt32(headDim),
                                      numHeads: UInt32(heads), rotaryDim: UInt32(rotaryDim),
                                      tokenStrideElements: UInt32(heads * headDim), theta: theta)
        }
        cb.commit()
        cb.waitUntilCompleted()
        let pointer = data.contents().assumingMemoryBound(to: Float16.self)
        return Array(UnsafeBufferPointer(start: pointer, count: input.count))
    }

    /// Rows whose three positions agree are text rows: the mRoPE kernel must
    /// give exactly what the 1-D kernel gives, so a text prompt is unchanged.
    @Test func textRowsMatchTheOneDimensionalKernelExactly() throws {
        let rows = 6
        let start: Int32 = 1234
        let input = Self.block(rows: rows, seed: 0x51)
        let positions = (0..<Int32(rows)).map { SIMD4(start + $0, start + $0, start + $0, 0) }
        let mrope = try Self.run(input, positions: positions, start: 0)
        let plain = try Self.run(input, positions: nil, start: UInt32(start))
        #expect(mrope == plain)
    }

    /// Image rows against the reference: `Qwen3VLTextRotaryEmbedding` with
    /// `apply_interleaved_mrope`, applied by `apply_rotary_pos_emb` to the
    /// first `rotaryDim` elements of each head (rotate_half pairing).
    @Test func imageRowsMatchTheReferenceFormula() throws {
        let positions: [SIMD4<Int32>] = [SIMD4(40, 40, 40, 0), SIMD4(41, 41, 47, 0),
                                         SIMD4(41, 52, 41, 0), SIMD4(41, 63, 70, 0),
                                         SIMD4(71, 71, 71, 0)]
        let input = Self.block(rows: positions.count, seed: 0x52)
        let actual = try Self.run(input, positions: positions, start: 0)

        let half = Self.rotaryDim / 2
        let invFreq = (0..<half).map { 1 / pow(Double(Self.theta), Double(2 * $0) / Double(Self.rotaryDim)) }
        var maxError: Float = 0
        for (row, p) in positions.enumerated() {
            // Chunked T..H..W layout, then H and W interleaved into T's slots.
            var freqs = (0..<half).map { Double(p.x) * invFreq[$0] }
            for j in stride(from: 1, to: 3 * Int(Self.sections.x), by: 3) where j < half {
                freqs[j] = Double(p.y) * invFreq[j]
            }
            for j in stride(from: 2, to: 3 * Int(Self.sections.y), by: 3) where j < half {
                freqs[j] = Double(p.z) * invFreq[j]
            }
            for h in 0..<Self.heads {
                let base = (row * Self.heads + h) * Self.headDim
                for i in 0..<Self.headDim {
                    let x = Double(input[base + i])
                    let expected: Double
                    if i < half {
                        expected = x * cos(freqs[i]) - Double(input[base + i + half]) * sin(freqs[i])
                    } else if i < Self.rotaryDim {
                        let j = i - half
                        expected = x * cos(freqs[j]) + Double(input[base + j]) * sin(freqs[j])
                    } else {
                        expected = x
                    }
                    maxError = max(maxError, abs(Float(actual[base + i]) - Float(expected)))
                }
            }
        }
        // Half output plus float angles at positions near 70: a few ulps.
        #expect(maxError < 4e-3, "max error \(maxError)")
    }
}
