import Foundation
import Metal

/// The core loop's GPU side: the adapter's weights in device buffers, the two
/// kernels of `coreloop.metal`, and the anchor / previous-exit rows they read.
///
/// The shader module is compiled here, on demand, so a runner without a loop
/// never compiles or loads it.
final class CoreLoopKernels {
    private struct MixerBuffers {
        let mixA: MTLBuffer
        let mixB: MTLBuffer
        let norm: MTLBuffer
    }

    private struct PassBuffers {
        let stateGate: MTLBuffer
        let mixGate: MTLBuffer
        let mixerGamma: [Int: MTLBuffer]
        let mixerScale: [Int: MTLBuffer]
    }

    /// Mirrors `CoreLoopParams` in coreloop.metal.
    private struct Params {
        var width: UInt32
        var streamDim: UInt32
        var streams: UInt32
        var rank: UInt32
        var eps: Float
    }

    let adapter: CoreLoopAdapter
    private let device: MTLDevice
    private let entryPipeline: MTLComputePipelineState
    private let mixerPipeline: MTLComputePipelineState
    private let entryThreads: Int
    private let mixerThreads: Int
    private let entryA: MTLBuffer
    private let entryB: MTLBuffer
    private let normS: MTLBuffer
    private let normA: MTLBuffer
    private let mixers: [Int: MixerBuffers]
    private let passes: [PassBuffers]
    private var params: Params

    /// One row each, for decode.
    let decodeAnchor: MTLBuffer
    let decodePreviousExit: MTLBuffer
    /// Grown to the largest prefill chunk seen.
    private var prefillAnchor: MTLBuffer?
    private var prefillPreviousExit: MTLBuffer?

    var rowBytes: Int { adapter.width * MemoryLayout<Float16>.stride }

    init(context: MetalContext, adapter: CoreLoopAdapter) throws {
        self.adapter = adapter
        self.device = context.device
        let library = try MetalContext.moduleLibrary(device: device, module: "coreloop")
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw MetalError.missingFunction(name)
            }
            return try context.device.makeComputePipelineState(function: function)
        }
        self.entryPipeline = try pipeline("core_loop_entry")
        self.mixerPipeline = try pipeline("core_loop_mixer")
        self.entryThreads = try Self.threads(for: entryPipeline, adapter: adapter, inputs: 2 * adapter.width)
        self.mixerThreads = try Self.threads(for: mixerPipeline, adapter: adapter, inputs: adapter.width)
        self.params = Params(width: UInt32(adapter.width), streamDim: UInt32(adapter.streamWidth),
                             streams: UInt32(adapter.streams), rank: UInt32(adapter.rank), eps: 1e-6)

        func buffer<T>(_ values: [T], _ label: String) throws -> MTLBuffer {
            let made = values.withUnsafeBytes { bytes -> MTLBuffer? in
                guard let base = bytes.baseAddress else { return nil }
                return context.device.makeBuffer(bytes: base, length: bytes.count,
                                                 options: .storageModeShared)
            }
            guard let made else { throw MetalError.bufferAllocationFailed(label) }
            made.label = label
            return made
        }
        self.entryA = try buffer(adapter.entryA, "loop.entry_a")
        self.entryB = try buffer(adapter.entryB, "loop.entry_b")
        self.normS = try buffer(adapter.normS, "loop.norm_s")
        self.normA = try buffer(adapter.normA, "loop.norm_a")
        var mixers: [Int: MixerBuffers] = [:]
        for mixer in adapter.mixers {
            mixers[mixer.layer] = MixerBuffers(
                mixA: try buffer(mixer.mixA, "loop.mixer\(mixer.layer).a"),
                mixB: try buffer(mixer.mixB, "loop.mixer\(mixer.layer).b"),
                norm: try buffer(mixer.norm, "loop.mixer\(mixer.layer).norm"))
        }
        self.mixers = mixers
        self.passes = try adapter.passGates.enumerated().map { index, gates in
            let pass = index + 1
            var gamma: [Int: MTLBuffer] = [:], scale: [Int: MTLBuffer] = [:]
            for layer in adapter.mixerLayers {
                gamma[layer] = try buffer(gates.mixerGamma[layer] ?? [], "loop.p\(pass).mixer\(layer).gamma")
                scale[layer] = try buffer(gates.mixerScale[layer] ?? [], "loop.p\(pass).mixer\(layer).scale")
            }
            return PassBuffers(stateGate: try buffer(gates.stateGate, "loop.p\(pass).gs"),
                               mixGate: try buffer(gates.mixGate, "loop.p\(pass).gm"),
                               mixerGamma: gamma, mixerScale: scale)
        }
        let rowBytes = adapter.width * MemoryLayout<Float16>.stride
        guard let anchor = device.makeBuffer(length: rowBytes, options: .storageModeShared),
              let previous = device.makeBuffer(length: rowBytes, options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("loop.decode rows")
        }
        anchor.label = "loop.decode.anchor"
        previous.label = "loop.decode.previous_exit"
        self.decodeAnchor = anchor
        self.decodePreviousExit = previous
    }

    /// The largest power-of-two threadgroup the pipeline allows whose split
    /// fits the kernel's fixed arrays: width / threads <= 32 elements a
    /// thread, rank columns dividing the threads, and the inputs dividing
    /// into the resulting slices.
    private static func threads(for pipeline: MTLComputePipelineState,
                                adapter: CoreLoopAdapter, inputs: Int) throws -> Int {
        var threads = 1024
        while threads >= adapter.rank {
            if threads <= pipeline.maxTotalThreadsPerThreadgroup,
               adapter.width % threads == 0, adapter.width / threads <= 32,
               threads % adapter.rank == 0, inputs % (threads / adapter.rank) == 0,
               threads / adapter.rank * adapter.rank <= 1024, adapter.rank <= 256,
               adapter.streams <= 8 {
                return threads
            }
            threads /= 2
        }
        throw CoreLoopError.invalid(
            "no threadgroup size fits width \(adapter.width) and rank \(adapter.rank)")
    }

    func hasMixer(layer: Int) -> Bool { mixers[layer] != nil }

    /// Anchor and previous-exit rows for a prefill chunk of `rows` tokens.
    func prefillRows(_ rows: Int) throws -> (anchor: MTLBuffer, previousExit: MTLBuffer) {
        if let anchor = prefillAnchor, let previous = prefillPreviousExit,
           anchor.length >= rows * rowBytes {
            return (anchor, previous)
        }
        guard let anchor = device.makeBuffer(length: rows * rowBytes, options: .storageModePrivate),
              let previous = device.makeBuffer(length: rows * rowBytes, options: .storageModePrivate) else {
            throw MetalError.bufferAllocationFailed("loop.prefill rows")
        }
        anchor.label = "loop.prefill.anchor"
        previous.label = "loop.prefill.previous_exit"
        prefillAnchor = anchor
        prefillPreviousExit = previous
        return (anchor, previous)
    }

    /// `out` = the entry of pass `pass` (>= 1) for `rows` rows.
    func encodeEntry(commandBuffer: MTLCommandBuffer, anchor: MTLBuffer, previousExit: MTLBuffer,
                     out: MTLBuffer, pass: Int, rows: Int) throws {
        let gates = passes[pass - 1]
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.label = "loop.entry.p\(pass)"
        encoder.setComputePipelineState(entryPipeline)
        encoder.setBuffer(anchor, offset: 0, index: 0)
        encoder.setBuffer(previousExit, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBuffer(normS, offset: 0, index: 3)
        encoder.setBuffer(normA, offset: 0, index: 4)
        encoder.setBuffer(entryA, offset: 0, index: 5)
        encoder.setBuffer(entryB, offset: 0, index: 6)
        encoder.setBuffer(gates.stateGate, offset: 0, index: 7)
        encoder.setBuffer(gates.mixGate, offset: 0, index: 8)
        encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 9)
        encoder.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: entryThreads, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// `x` = layer `layer`'s mixer of pass `pass` (>= 1) applied to `x`, in place.
    func encodeMixer(commandBuffer: MTLCommandBuffer, x: MTLBuffer, previousExit: MTLBuffer,
                     layer: Int, pass: Int, rows: Int) throws {
        guard let mixer = mixers[layer],
              let gamma = passes[pass - 1].mixerGamma[layer],
              let scale = passes[pass - 1].mixerScale[layer] else {
            throw CoreLoopError.invalid("no mixer for layer \(layer)")
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.label = "loop.mixer\(layer).p\(pass)"
        encoder.setComputePipelineState(mixerPipeline)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(previousExit, offset: 0, index: 1)
        encoder.setBuffer(mixer.norm, offset: 0, index: 2)
        encoder.setBuffer(mixer.mixA, offset: 0, index: 3)
        encoder.setBuffer(mixer.mixB, offset: 0, index: 4)
        encoder.setBuffer(gamma, offset: 0, index: 5)
        encoder.setBuffer(scale, offset: 0, index: 6)
        encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 7)
        encoder.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: mixerThreads, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Copies `rows` residual rows from `source` to `destination`.
    func encodeCopy(commandBuffer: MTLCommandBuffer, from source: MTLBuffer,
                    to destination: MTLBuffer, rows: Int) throws {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        blit.label = "loop.copy"
        blit.copy(from: source, sourceOffset: 0, to: destination, destinationOffset: 0,
                  size: rows * rowBytes)
        blit.endEncoding()
    }
}
