import Testing
import Foundation
import Metal
@testable import TinyTitan

/// Whether macOS runs in a virtual machine, as on GitHub's runners.
private let inVirtualMachine: Bool = {
    var present: Int32 = 0
    var size = MemoryLayout<Int32>.size
    return sysctlbyname("kern.hv_vmm_present", &present, &size, nil, 0) == 0 && present != 0
}()

/// Qwen4's sparse-attention indexer under an image prompt: a pooled block
/// turns with its first member's (temporal, height, width) position, and the
/// mRoPE route reproduces the 1-D route exactly on text rows.
@Suite("QSA indexer rope positions for images")
struct QSAIndexerVisionTests {
    @Test("A block takes its first member's position, all three components")
    func blockPositionsAreFirstMembers() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        // Two text tokens, a 2x3 image at p = 2, then text resuming at 2 + 3.
        let plan = try MRoPEPositions.plan(
            tokenCount: 11, images: [VisionImageSpan(tokenStart: 2, gridHeight: 2, gridWidth: 3)])
        let buffer = try RealForwardRunner.blockPositions(plan, compressRatio: 4,
                                                          device: device)
        let blocks = buffer.contents().bindMemory(to: SIMD4<Int32>.self, capacity: 3)
        #expect(blocks[0] == plan.positions[0])
        #expect(blocks[1] == plan.positions[4])
        #expect(blocks[2] == plan.positions[8])
        // Token 4 is the image's cell (0, 2): (2, 2, 4).
        #expect(blocks[1].x == 2 && blocks[1].y == 2 && blocks[1].z == 4)
    }

    @Test("A continuation's blocks are the whole prompt's, from its first block on")
    func continuationBlockPositionsMatchWholePrompt() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        // Text, a 2x3 image at 3 (a cached earlier screenshot), text; then a
        // continuation from token 14 -- mid-block, its block's cached members
        // 12 and 13 text -- holding a 3x3 image at 18 and text after.
        let ratio = 4, start = 14, tokenCount = 35
        let cachedImage = VisionImageSpan(tokenStart: 3, gridHeight: 2, gridWidth: 3)
        let newImage = VisionImageSpan(tokenStart: 18, gridHeight: 3, gridWidth: 3)
        let whole = try MRoPEPositions.plan(tokenCount: tokenCount, images: [cachedImage, newImage])
        let prefix = try MRoPEPositions.plan(tokenCount: start, images: [cachedImage])
        let tail = try MRoPEPositions.plan(tokenCount: tokenCount, images: [newImage],
                                           from: start, position: start + prefix.delta)
        let blockCount = (tokenCount - 1) / ratio + 1
        let wholeBuffer = try RealForwardRunner.blockPositions(whole, compressRatio: ratio, device: device)
        let tailBuffer = try RealForwardRunner.blockPositions(tail, compressRatio: ratio, device: device)
        let a = wholeBuffer.contents().bindMemory(to: SIMD4<Int32>.self, capacity: blockCount)
        let b = tailBuffer.contents().bindMemory(to: SIMD4<Int32>.self, capacity: blockCount)
        // Every block the continuation pools, its straddling first block on.
        for block in (start / ratio)..<blockCount { #expect(a[block] == b[block], "block \(block)") }
    }

    @Test("On text rows the mRoPE route equals the 1-D route bit for bit")
    func mropeMatchesStridedOnText() throws {
        let ctx = try MetalContext()
        let rope = try RoPE(context: ctx)
        let mrope = try PrefillRoPE(context: ctx)
        let headDim = 128, blocks = 9, ratio = 4, firstBlock = 600
        let values = (0..<(headDim * blocks)).map { Float16(Float(($0 * 7) % 23) * 0.04 - 0.45) }
        func buffer() throws -> MTLBuffer {
            try #require(ctx.device.makeBuffer(bytes: values, length: values.count * 2,
                                               options: .storageModeShared))
        }
        let strided = try buffer(), multi = try buffer()
        // Text positions: all three components equal, block b at b * ratio.
        let positions = (0..<blocks).map { b -> SIMD4<Int32> in
            let p = Int32((firstBlock + b) * ratio)
            return SIMD4(p, p, p, 0)
        }
        let positionBuffer = try #require(positions.withUnsafeBytes {
            ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        })
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try rope.encodeNeoxSubdimStrided(
            commandBuffer: cb, data: strided, position: UInt32(firstBlock * ratio),
            headDim: UInt32(headDim), numHeads: 1, rotaryDim: 64,
            numTokens: UInt32(blocks), stride: UInt32(ratio), theta: 10_000_000)
        try mrope.encodeMRoPENeoxSubdim(
            commandBuffer: cb, data: multi, positions: positionBuffer,
            sections: SIMD2(11, 10), queryCount: UInt32(blocks),
            headDim: UInt32(headDim), numHeads: 1, rotaryDim: 64,
            tokenStrideElements: UInt32(headDim), theta: 10_000_000)
        cb.commit(); cb.waitUntilCompleted()
        let a = strided.contents().bindMemory(to: UInt16.self, capacity: values.count)
        let b = multi.contents().bindMemory(to: UInt16.self, capacity: values.count)
        if inVirtualMachine {
            // Two kernels with the same formula, compiled apart under fast math:
            // a virtual GPU rounds them differently in the last bits. What the
            // engine runs on is held to equality below.
            let worst = (0..<values.count).map {
                abs(Float(Float16(bitPattern: a[$0])) - Float(Float16(bitPattern: b[$0])))
            }.max() ?? 0
            #expect(worst <= 2e-3, "largest difference \(worst)")
        } else {
            #expect((0..<values.count).allSatisfy { a[$0] == b[$0] })
        }
        // The rotation happened, and only inside the 64-dim window.
        let original = values.map(\.bitPattern)
        #expect((0..<values.count).contains { a[$0] != original[$0] })
        #expect((0..<blocks).allSatisfy { row in
            (64..<headDim).allSatisfy { a[row * headDim + $0] == original[row * headDim + $0] }
        })
    }

    @Test("An image's height and width positions reach the indexer rows")
    func imagePositionsChangeTheRotation() throws {
        let ctx = try MetalContext()
        let mrope = try PrefillRoPE(context: ctx)
        let headDim = 128, heads = 4
        let values = (0..<(headDim * heads)).map { Float16(Float(($0 * 5) % 19) * 0.05 - 0.4) }
        func rotate(_ position: SIMD4<Int32>) throws -> [UInt16] {
            let data = try #require(ctx.device.makeBuffer(bytes: values, length: values.count * 2,
                                                          options: .storageModeShared))
            let pos = try #require(withUnsafeBytes(of: position) {
                ctx.device.makeBuffer(bytes: $0.baseAddress!, length: 16, options: .storageModeShared)
            })
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try mrope.encodeMRoPENeoxSubdim(
                commandBuffer: cb, data: data, positions: pos, sections: SIMD2(11, 10),
                queryCount: 1, headDim: UInt32(headDim), numHeads: UInt32(heads),
                rotaryDim: 64, tokenStrideElements: UInt32(heads * headDim), theta: 10_000_000)
            cb.commit(); cb.waitUntilCompleted()
            let out = data.contents().bindMemory(to: UInt16.self, capacity: values.count)
            return Array(UnsafeBufferPointer(start: out, count: values.count))
        }
        let text = try rotate(SIMD4(40, 40, 40, 0))
        let cell = try rotate(SIMD4(40, 43, 45, 0))
        // Pair i turns with height at i % 3 == 1, width at i % 3 == 2 (inside
        // the sections), temporal otherwise: temporal pairs agree, the others
        // differ, in every head.
        for h in 0..<heads {
            let base = h * headDim
            for pair in [0, 3, 30] {
                #expect(text[base + pair] == cell[base + pair])
            }
            for pair in [1, 2, 4, 5] {
                #expect(text[base + pair] != cell[base + pair])
            }
        }
    }
}
