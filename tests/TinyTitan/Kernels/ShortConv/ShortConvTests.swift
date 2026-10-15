import Foundation
import Metal
import Testing
@testable import TinyTitan
import TinyTitanValidationSupport

/// LFM2's short convolution against a CPU reference of mlx-lm's `ShortConv`:
/// `y = C * conv(B * x)` with a causal depthwise kernel and a carried state.
@Suite struct ShortConvTests {
    private static let d = 96
    private static let k = 3

    private static func reference(bcx: [[Float]], kernel: [Float]) -> [[Float]] {
        var state = [[Float]](repeating: [Float](repeating: 0, count: d), count: k - 1)
        var outputs: [[Float]] = []
        for row in bcx {
            var y = [Float](repeating: 0, count: d)
            var bx = [Float](repeating: 0, count: d)
            for c in 0..<d {
                bx[c] = row[c] * row[2 * d + c]
                var acc = kernel[c * k + (k - 1)] * bx[c]
                for j in 0..<(k - 1) { acc += kernel[c * k + j] * state[j][c] }
                y[c] = row[d + c] * acc
            }
            state.removeFirst()
            state.append(bx)
            outputs.append(y)
        }
        return outputs
    }

    @Test func decodeStepsMatchReferenceAcrossTokens() throws {
        var rng = SplitMix64(seed: 0x15C0_4E11)
        let tokens = 5
        let bcx = (0..<tokens).map { _ in (0..<(3 * Self.d)).map { _ in rng.uniform(-2, 2) } }
        let kernelValues = (0..<(Self.d * Self.k)).map { _ in rng.uniform(-1, 1) }
        // The kernel is stored bf16, so the reference uses the rounded taps.
        let kernelBits = kernelValues.map(Quantization.bf16Bits)
        let kernelRounded = kernelBits.map(Quantization.bf16ToFloat)
        let roundedBCX = bcx.map { $0.map { Float(Float16($0)) } }
        let expected = Self.reference(bcx: roundedBCX, kernel: kernelRounded)

        let context = try MetalContext()
        let conv = try ShortConv(context: context)
        guard let kernelBuffer = context.device.makeBuffer(
                  bytes: kernelBits, length: kernelBits.count * 2, options: .storageModeShared),
              let state = context.device.makeBuffer(
                  length: (Self.k - 1) * Self.d * 4, options: .storageModeShared),
              let out = Fp16Buffer.make(context.device, count: Self.d) else {
            throw CocoaError(.fileReadUnknown)
        }
        memset(state.contents(), 0, state.length)
        let view = TensorView(buffer: kernelBuffer, offset: 0, length: UInt64(kernelBuffer.length),
                              scaleOffset: 0, scaleLength: 0, biasOffset: 0, biasLength: 0,
                              shape: (UInt32(Self.d), UInt32(Self.k), 1, 0), dtype: 1)
        for (t, row) in bcx.enumerated() {
            guard let input = Fp16Buffer.make(context.device, values: row),
                  let cb = context.queue.makeCommandBuffer() else {
                throw CocoaError(.fileReadUnknown)
            }
            try conv.encodeDecode(commandBuffer: cb, bcx: input, kernel: view,
                                  state: (state, 0), out: out, d: Self.d, kernelSize: Self.k)
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
            let actual = Fp16Buffer.read(out, count: Self.d)
            let maxError = zip(actual, expected[t]).map { abs($0 - $1) }.max() ?? 0
            let scale = expected[t].map(abs).max() ?? 1
            #expect(maxError <= 2e-3 * max(1, scale), "token \(t): max error \(maxError)")
        }
    }

    /// The chunk kernel must leave the same outputs and the same state as the
    /// decode kernel run token by token, so a prompt prefilled in chunks
    /// continues exactly as one decoded step by step.
    @Test func prefillChunkMatchesDecodeSteps() throws {
        var rng = SplitMix64(seed: 0x9C_0FF1)
        let tokens = 7
        let rows = (0..<tokens).map { _ in (0..<(3 * Self.d)).map { _ in rng.uniform(-2, 2) } }
        let kernelBits = (0..<(Self.d * Self.k)).map { _ in Quantization.bf16Bits(rng.uniform(-1, 1)) }
        let context = try MetalContext()
        let conv = try ShortConv(context: context)
        guard let kernelBuffer = context.device.makeBuffer(
                  bytes: kernelBits, length: kernelBits.count * 2, options: .storageModeShared),
              let decodeState = context.device.makeBuffer(
                  length: (Self.k - 1) * Self.d * 4, options: .storageModeShared),
              let prefillState = context.device.makeBuffer(
                  length: (Self.k - 1) * Self.d * 4, options: .storageModeShared),
              let block = Fp16Buffer.make(context.device, values: rows.flatMap { $0 }),
              let blockOut = Fp16Buffer.make(context.device, count: tokens * Self.d),
              let stepOut = Fp16Buffer.make(context.device, count: Self.d) else {
            throw CocoaError(.fileReadUnknown)
        }
        memset(decodeState.contents(), 0, decodeState.length)
        memset(prefillState.contents(), 0, prefillState.length)
        let view = TensorView(buffer: kernelBuffer, offset: 0, length: UInt64(kernelBuffer.length),
                              scaleOffset: 0, scaleLength: 0, biasOffset: 0, biasLength: 0,
                              shape: (UInt32(Self.d), UInt32(Self.k), 1, 0), dtype: 1)
        guard let cb = context.queue.makeCommandBuffer() else { throw CocoaError(.fileReadUnknown) }
        try conv.encodePrefill(commandBuffer: cb, bcx: block, kernel: view,
                               state: (prefillState, 0), out: blockOut, outStride: Self.d,
                               d: Self.d, kernelSize: Self.k, tokens: tokens)
        cb.commit()
        cb.waitUntilCompleted()
        let chunk = Fp16Buffer.read(blockOut, count: tokens * Self.d)
        for (t, row) in rows.enumerated() {
            guard let input = Fp16Buffer.make(context.device, values: row),
                  let step = context.queue.makeCommandBuffer() else {
                throw CocoaError(.fileReadUnknown)
            }
            try conv.encodeDecode(commandBuffer: step, bcx: input, kernel: view,
                                  state: (decodeState, 0), out: stepOut, d: Self.d,
                                  kernelSize: Self.k)
            step.commit()
            step.waitUntilCompleted()
            let expected = Fp16Buffer.read(stepOut, count: Self.d)
            #expect(Array(chunk[(t * Self.d)..<((t + 1) * Self.d)]) == expected, "token \(t)")
        }
        let a = UnsafeBufferPointer(start: decodeState.contents().assumingMemoryBound(to: Float.self),
                                    count: (Self.k - 1) * Self.d)
        let b = UnsafeBufferPointer(start: prefillState.contents().assumingMemoryBound(to: Float.self),
                                    count: (Self.k - 1) * Self.d)
        #expect(Array(a) == Array(b), "the carried state must match")
    }
}
