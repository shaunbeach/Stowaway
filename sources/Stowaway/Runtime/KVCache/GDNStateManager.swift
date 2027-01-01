import Foundation
import Metal

/// Fixed-size recurrent state for gated-DeltaNet linear-attention layers
/// (`LayerKind.linear`). Unlike KV rows, this state does not grow with
/// context: each linear layer owns
///
///  - a delta-rule state `S`, FP32 `[numVHeads, valueHeadDim, keyHeadDim]`
///    (2 MiB per layer at Qwen 3.6's 32x128x128), and
///  - a causal-conv tail of the last `convKernelSize - 1` pre-activation
///    `mixed_qkv` rows, FP16 `[convKernelSize - 1, convDim]`.
///
/// Buffers are allocated once in `init`; the decode hot path never allocates.
/// `reset()` zero-fills explicitly — the recurrence and the conv both define
/// the empty-context state as zeros, and zeroing 60-odd MiB per generation
/// start is cheap next to a prefill.
public final class GDNStateManager {
    public let config: ArchConfig

    /// Non-nil only at indices whose layer mask is 2.
    private let stateBuffers: [MTLBuffer?]
    private let convTailBuffers: [MTLBuffer?]
    private let speculativeStateBuffers: [MTLBuffer?]
    private let speculativeConvTailBuffers: [MTLBuffer?]

    public let stateBytesPerLayer: Int
    public let convTailBytesPerLayer: Int

    /// How many independent sequences share this state. Each slot owns a
    /// contiguous region of every layer's state and conv-tail buffer, so a
    /// batched decode step advances one recurrence per sequence. Defaults to
    /// one, and at `slots == 1` every region is at offset 0 exactly as before.
    public let slots: Int

    /// Hard cap, mirroring `KVCacheManager.maximumSlots`, which carries the
    /// reasoning: a sanity bound on the argument, while the memory budget decides
    /// what a machine can really hold.
    public static let maximumSlots = KVCacheManager.maximumSlots

    private static let fp32Size = 4
    private static let fp16Size = 2
    /// Standard Q8_0 block geometry: 32 FP32 elements packed into a 2-byte
    /// little-endian FP16 scale followed by 32 signed Int8 quants (34 bytes).
    public static let q8BlockElements = 32
    public static let q8BlockBytes = 34

    /// Whether this layer's delta-rule state element count divides cleanly
    /// into 32-element Q8_0 blocks (true for every shipped GDN geometry).
    public var supportsQ8Snapshot: Bool {
        (stateBytesPerLayer / Self.fp32Size) % Self.q8BlockElements == 0
    }

    /// Bytes one linear layer's delta-rule state `S` occupies inside a
    /// snapshot at `precision`. Live buffers always stay FP32.
    public func stateSnapshotBytesPerLayer(precision: GDNSnapshotPrecision) -> Int {
        switch precision {
        case .fp32:
            return stateBytesPerLayer
        case .q8_0:
            let elements = stateBytesPerLayer / Self.fp32Size
            guard elements % Self.q8BlockElements == 0 else { return 0 }
            return (elements / Self.q8BlockElements) * Self.q8BlockBytes
        }
    }

    /// Worst-case bytes `slots` sequences' recurrent state and conv tails
    /// occupy. Unlike KV this does not grow with context: it is the same at
    /// load time and at the context limit.
    public static func worstCaseBytes(config: ArchConfig, slots: Int = 1) -> Int {
        precondition(slots > 0, "slots must be positive")
        let linear = config.linearAttention
        let stateBytes = linear.numVHeads * linear.valueHeadDim
            * linear.keyHeadDim * fp32Size
        let convTailBytes = max(0, linear.convKernelSize - 1)
            * linear.qkvDim * fp16Size
        let linearLayers = (0..<config.stateLayerCount)
            .filter { config.stateLayerIsLinear($0) }
            .count
        return slots * linearLayers * (stateBytes + convTailBytes)
    }

    public init(device: MTLDevice, config: ArchConfig,
                slots: Int = 1,
                enableSpeculativeCheckpoint: Bool = false) throws {
        precondition(slots > 0 && slots <= Self.maximumSlots,
                     "slots must be between 1 and \(Self.maximumSlots)")
        self.config = config
        self.slots = slots
        let la = config.linearAttention
        let stateBytes = la.numVHeads * la.valueHeadDim * la.keyHeadDim * Self.fp32Size
        let convTailBytes = max(0, la.convKernelSize - 1) * la.qkvDim * Self.fp16Size
        self.stateBytesPerLayer = stateBytes
        self.convTailBytesPerLayer = convTailBytes
        let stateBufferBytes = stateBytes * slots
        let convTailBufferBytes = convTailBytes * slots

        var states: [MTLBuffer?] = []
        var tails: [MTLBuffer?] = []
        var speculativeStates: [MTLBuffer?] = []
        var speculativeTails: [MTLBuffer?] = []
        states.reserveCapacity(config.stateLayerCount)
        tails.reserveCapacity(config.stateLayerCount)
        speculativeStates.reserveCapacity(config.stateLayerCount)
        speculativeTails.reserveCapacity(config.stateLayerCount)

        for layer in 0..<config.stateLayerCount {
            guard config.stateLayerIsLinear(layer) else {
                states.append(nil)
                tails.append(nil)
                speculativeStates.append(nil)
                speculativeTails.append(nil)
                continue
            }
            guard stateBytes > 0, convTailBytes > 0 else {
                throw ModelError.internalInconsistency(
                    detail: "linear layer \(layer) present but linearAttention config is empty")
            }
            guard let state = device.makeBuffer(length: stateBufferBytes,
                                                options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            state.label = "gdn.state.layer\(layer)"
            guard let tail = device.makeBuffer(length: convTailBufferBytes,
                                               options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            tail.label = "gdn.convtail.layer\(layer)"
            states.append(state)
            tails.append(tail)
            if enableSpeculativeCheckpoint {
                guard let speculativeState = device.makeBuffer(
                    length: stateBufferBytes,
                    options: .storageModeShared),
                      let speculativeTail = device.makeBuffer(
                    length: convTailBufferBytes,
                    options: .storageModeShared) else {
                    throw ModelError.residentBufferWrapFailed
                }
                speculativeState.label = "gdn.speculative-state.layer\(layer)"
                speculativeTail.label = "gdn.speculative-convtail.layer\(layer)"
                speculativeStates.append(speculativeState)
                speculativeTails.append(speculativeTail)
            } else {
                speculativeStates.append(nil)
                speculativeTails.append(nil)
            }
        }
        self.stateBuffers = states
        self.convTailBuffers = tails
        self.speculativeStateBuffers = speculativeStates
        self.speculativeConvTailBuffers = speculativeTails
        zeroAll()
    }

    /// Delta-rule state `S` for a linear layer.
    public func stateBuffer(layer: Int) -> MTLBuffer {
        guard let buffer = stateBuffers[layer] else {
            preconditionFailure("layer \(layer) is not a linear-attention layer")
        }
        return buffer
    }

    /// Rolling window of the last `convKernelSize - 1` mixed_qkv rows.
    public func convTailBuffer(layer: Int) -> MTLBuffer {
        guard let buffer = convTailBuffers[layer] else {
            preconditionFailure("layer \(layer) is not a linear-attention layer")
        }
        return buffer
    }

    func speculativeStateBuffer(layer: Int) -> MTLBuffer {
        guard let buffer = speculativeStateBuffers[layer] else {
            preconditionFailure("layer \(layer) is not a linear-attention layer")
        }
        return buffer
    }

    func speculativeConvTailBuffer(layer: Int) -> MTLBuffer {
        guard let buffer = speculativeConvTailBuffers[layer] else {
            preconditionFailure("layer \(layer) is not a linear-attention layer")
        }
        return buffer
    }

    /// Byte offset of slot `slot`'s delta-rule state in its layer's buffer.
    public func stateOffset(layer: Int, slot: Int) -> Int {
        validateSlot(slot)
        return slot * stateBytesPerLayer
    }

    /// Byte offset of slot `slot`'s conv tail in its layer's buffer.
    public func convTailOffset(layer: Int, slot: Int) -> Int {
        validateSlot(slot)
        return slot * convTailBytesPerLayer
    }

    /// Slot `slot`'s state buffer and the offset the kernel must bind it at.
    public func stateSlot(layer: Int, slot: Int) -> (buffer: MTLBuffer, offset: Int) {
        (stateBuffer(layer: layer), stateOffset(layer: layer, slot: slot))
    }

    /// Slot `slot`'s conv-tail buffer and the offset the kernel must bind it at.
    public func convTailSlot(layer: Int, slot: Int) -> (buffer: MTLBuffer, offset: Int) {
        (convTailBuffer(layer: layer), convTailOffset(layer: layer, slot: slot))
    }

    private func validateSlot(_ slot: Int) {
        precondition(slot >= 0 && slot < slots,
                     "slot \(slot) is out of range 0..<\(slots)")
    }

    public func isLinear(layer: Int) -> Bool { stateBuffers[layer] != nil }

    /// Reset all recurrent state to the empty-context value (zeros).
    public func reset() {
        zeroAll()
    }

    /// Reset one slot's recurrent state to zeros without touching the others.
    /// The recurrence and the conv both define the empty-context state as
    /// zeros, so a recycled batch slot starts clean.
    public func reset(slot: Int) {
        validateSlot(slot)
        let stateRange = slot * stateBytesPerLayer
        let tailRange = slot * convTailBytesPerLayer
        for layer in 0..<config.stateLayerCount {
            if let state = stateBuffers[layer] {
                memset(state.contents() + stateRange, 0, stateBytesPerLayer)
            }
            if let tail = convTailBuffers[layer] {
                memset(tail.contents() + tailRange, 0, convTailBytesPerLayer)
            }
        }
    }

    func snapshotSegmentLengths(precision: GDNSnapshotPrecision = .fp32) -> [Int] {
        let stateBytes = stateSnapshotBytesPerLayer(precision: precision)
        var lengths: [Int] = []
        lengths.reserveCapacity(config.numLayers * 2)
        for layer in 0..<config.stateLayerCount where stateBuffers[layer] != nil {
            lengths.append(stateBytes)
            lengths.append(convTailBytesPerLayer)
        }
        return lengths
    }

    func appendSnapshotPayload(to payload: inout Data,
                               segmentLengths: [Int],
                               precision: GDNSnapshotPrecision = .fp32) throws {
        guard precision == .fp32 || supportsQ8Snapshot else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        guard segmentLengths == snapshotSegmentLengths(precision: precision) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        var q8Scratch = precision == .q8_0
            ? [UInt8](repeating: 0, count: stateSnapshotBytesPerLayer(precision: .q8_0))
            : []
        let stateElementCount = stateBytesPerLayer / Self.fp32Size
        var segment = 0
        for layer in 0..<config.stateLayerCount {
            guard let state = stateBuffers[layer],
                  let tail = convTailBuffers[layer] else { continue }
            let stateLength = segmentLengths[segment]
            switch precision {
            case .fp32:
                payload.append(state.contents().assumingMemoryBound(to: UInt8.self),
                               count: stateLength)
            case .q8_0:
                let written = try q8Scratch.withUnsafeMutableBytes { raw -> Int in
                    guard let baseAddress = raw.baseAddress else {
                        throw InferenceStateSnapshotError.invalidLayout
                    }
                    return Self.packQ8_0(
                        from: state.contents().assumingMemoryBound(to: Float.self),
                        elementCount: stateElementCount,
                        to: baseAddress)
                }
                guard written == stateLength else {
                    throw InferenceStateSnapshotError.invalidLayout
                }
                payload.append(contentsOf: q8Scratch)
            }
            segment += 1
            let tailLength = segmentLengths[segment]
            payload.append(tail.contents().assumingMemoryBound(to: UInt8.self),
                           count: tailLength)
            segment += 1
        }
    }

    /// `appendSnapshotPayload` into memory the caller sized from
    /// `segmentLengths`. Returns the bytes written.
    func writeSnapshotPayload(to base: UnsafeMutableRawPointer,
                              segmentLengths: [Int],
                              precision: GDNSnapshotPrecision = .fp32) throws -> Int {
        guard precision == .fp32 || supportsQ8Snapshot else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        guard segmentLengths == snapshotSegmentLengths(precision: precision) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        let stateElementCount = stateBytesPerLayer / Self.fp32Size
        var segment = 0
        var offset = 0
        for layer in 0..<config.stateLayerCount {
            guard let state = stateBuffers[layer],
                  let tail = convTailBuffers[layer] else { continue }
            let stateLength = segmentLengths[segment]
            switch precision {
            case .fp32:
                memcpy(base + offset, state.contents(), stateLength)
            case .q8_0:
                let written = Self.packQ8_0(
                    from: state.contents().assumingMemoryBound(to: Float.self),
                    elementCount: stateElementCount,
                    to: base + offset)
                guard written == stateLength else {
                    throw InferenceStateSnapshotError.invalidLayout
                }
            }
            offset += stateLength
            segment += 1
            let tailLength = segmentLengths[segment]
            memcpy(base + offset, tail.contents(), tailLength)
            offset += tailLength
            segment += 1
        }
        return offset
    }

    /// Streams recurrent GDN state and conv tails directly into `writer`,
    /// reusing a single per-layer scratch buffer when `precision == .q8_0`.
    func writeSnapshotPayload(to writer: SnapshotStreamWriter,
                              segmentLengths: [Int],
                              precision: GDNSnapshotPrecision = .fp32) throws -> Int {
        guard precision == .fp32 || supportsQ8Snapshot else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        guard segmentLengths == snapshotSegmentLengths(precision: precision) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        var q8Scratch = precision == .q8_0
            ? [UInt8](repeating: 0, count: stateSnapshotBytesPerLayer(precision: .q8_0))
            : []
        let stateElementCount = stateBytesPerLayer / Self.fp32Size
        var segment = 0
        var total = 0
        for layer in 0..<config.stateLayerCount {
            guard let state = stateBuffers[layer],
                  let tail = convTailBuffers[layer] else { continue }
            let stateLength = segmentLengths[segment]
            switch precision {
            case .fp32:
                try writer.write(from: state.contents(), count: stateLength)
            case .q8_0:
                let written = try q8Scratch.withUnsafeMutableBytes { raw -> Int in
                    guard let baseAddress = raw.baseAddress else {
                        throw InferenceStateSnapshotError.invalidLayout
                    }
                    return Self.packQ8_0(
                        from: state.contents().assumingMemoryBound(to: Float.self),
                        elementCount: stateElementCount,
                        to: baseAddress)
                }
                guard written == stateLength else {
                    throw InferenceStateSnapshotError.invalidLayout
                }
                try q8Scratch.withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else {
                        throw InferenceStateSnapshotError.invalidLayout
                    }
                    try writer.write(from: base, count: stateLength)
                }
            }
            total += stateLength
            segment += 1
            let tailLength = segmentLengths[segment]
            try writer.write(from: tail.contents(), count: tailLength)
            total += tailLength
            segment += 1
        }
        return total
    }

    /// Streams recurrent GDN state and conv tails directly from `reader` into
    /// `.storageModeShared` buffers (using a single per-layer scratch for Q8_0).
    func restoreSnapshot(segmentLengths: [Int],
                         from reader: SnapshotStreamReader,
                         precision: GDNSnapshotPrecision = .fp32) throws {
        guard precision == .fp32 || supportsQ8Snapshot else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        guard segmentLengths == snapshotSegmentLengths(precision: precision) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        reset()
        var q8Scratch = precision == .q8_0
            ? [UInt8](repeating: 0, count: stateSnapshotBytesPerLayer(precision: .q8_0))
            : []
        let stateElementCount = stateBytesPerLayer / Self.fp32Size
        var segment = 0
        for layer in 0..<config.stateLayerCount {
            guard let state = stateBuffers[layer],
                  let tail = convTailBuffers[layer] else { continue }
            let stateLength = segmentLengths[segment]
            switch precision {
            case .fp32:
                guard stateLength <= state.length else {
                    throw InferenceStateSnapshotError.invalidLayout
                }
                try reader.read(into: state.contents(), count: stateLength)
            case .q8_0:
                guard stateElementCount * Self.fp32Size <= state.length,
                      stateLength == q8Scratch.count else {
                    throw InferenceStateSnapshotError.invalidLayout
                }
                try q8Scratch.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else {
                        throw InferenceStateSnapshotError.invalidLayout
                    }
                    try reader.read(into: base, count: stateLength)
                    Self.unpackQ8_0(
                        from: base,
                        elementCount: stateElementCount,
                        to: state.contents().assumingMemoryBound(to: Float.self))
                }
            }
            segment += 1
            let tailLength = segmentLengths[segment]
            guard tailLength <= tail.length else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            try reader.read(into: tail.contents(), count: tailLength)
            segment += 1
        }
    }

    /// Copy slot 0's state and convolution tails into the speculative
    /// buffers: the checkpoint a DFlash block takes after its last accepted
    /// row, before running the rows past it.
    func encodeSpeculativeCapture(commandBuffer: MTLCommandBuffer) throws {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        for layer in 0..<config.stateLayerCount where stateBuffers[layer] != nil {
            guard let state = stateBuffers[layer],
                  let tail = convTailBuffers[layer],
                  let speculativeState = speculativeStateBuffers[layer],
                  let speculativeTail = speculativeConvTailBuffers[layer] else {
                blit.endEncoding()
                throw InferenceStateSnapshotError.invalidLayout
            }
            blit.copy(from: state, sourceOffset: 0,
                      to: speculativeState, destinationOffset: 0,
                      size: stateBytesPerLayer)
            blit.copy(from: tail, sourceOffset: 0,
                      to: speculativeTail, destinationOffset: 0,
                      size: convTailBytesPerLayer)
        }
        blit.endEncoding()
    }

    /// Restore the on-GPU state captured immediately after the confirmed row
    /// of a two-token target verification batch.
    func encodeSpeculativeRestore(commandBuffer: MTLCommandBuffer) throws {
        for layer in 0..<config.stateLayerCount where stateBuffers[layer] != nil {
            guard speculativeStateBuffers[layer] != nil,
                  speculativeConvTailBuffers[layer] != nil else {
                throw InferenceStateSnapshotError.invalidLayout
            }
        }
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        for layer in 0..<config.stateLayerCount {
            guard let state = stateBuffers[layer],
                  let tail = convTailBuffers[layer],
                  let speculativeState = speculativeStateBuffers[layer],
                  let speculativeTail = speculativeConvTailBuffers[layer] else { continue }
            blit.copy(from: speculativeState, sourceOffset: 0,
                      to: state, destinationOffset: 0,
                      size: stateBytesPerLayer)
            blit.copy(from: speculativeTail, sourceOffset: 0,
                      to: tail, destinationOffset: 0,
                      size: convTailBytesPerLayer)
        }
        blit.endEncoding()
    }

    var speculativePayloadBytes: Int {
        speculativeStateBuffers.contains { $0 != nil }
            ? snapshotSegmentLengths().reduce(0, +) : 0
    }

    func restoreSnapshot(segmentLengths: [Int],
                         bytes: UnsafeRawBufferPointer,
                         offset: inout Int,
                         precision: GDNSnapshotPrecision = .fp32) throws {
        guard precision == .fp32 || supportsQ8Snapshot else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        guard segmentLengths == snapshotSegmentLengths(precision: precision) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        reset()
        let stateElementCount = stateBytesPerLayer / Self.fp32Size
        var segment = 0
        for layer in 0..<config.stateLayerCount {
            guard let state = stateBuffers[layer],
                  let tail = convTailBuffers[layer] else { continue }
            let stateLength = segmentLengths[segment]
            switch precision {
            case .fp32:
                try copySnapshotSegment(bytes: bytes,
                                        offset: &offset,
                                        length: stateLength,
                                        destination: state)
            case .q8_0:
                try unpackQ8SnapshotSegment(bytes: bytes,
                                            offset: &offset,
                                            length: stateLength,
                                            elementCount: stateElementCount,
                                            destination: state)
            }
            segment += 1
            try copySnapshotSegment(bytes: bytes,
                                    offset: &offset,
                                    length: segmentLengths[segment],
                                    destination: tail)
            segment += 1
        }
    }

    private func unpackQ8SnapshotSegment(bytes: UnsafeRawBufferPointer,
                                         offset: inout Int,
                                         length: Int,
                                         elementCount: Int,
                                         destination: MTLBuffer) throws {
        guard elementCount * Self.fp32Size <= destination.length,
              offset >= 0,
              length >= 0,
              offset <= bytes.count - length,
              let source = bytes.baseAddress?.advanced(by: offset) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        Self.unpackQ8_0(from: source,
                        elementCount: elementCount,
                        to: destination.contents().assumingMemoryBound(to: Float.self))
        offset += length
    }

    /// Packs `elementCount` FP32 values into standard 32-element Q8_0 blocks
    /// (2-byte little-endian FP16 scale followed by 32 signed Int8 quants).
    static func packQ8_0(from source: UnsafePointer<Float>,
                         elementCount: Int,
                         to destination: UnsafeMutableRawPointer) -> Int {
        precondition(elementCount % q8BlockElements == 0)
        let blocks = elementCount / q8BlockElements
        let dst = destination.assumingMemoryBound(to: UInt8.self)
        var outOffset = 0
        for block in 0..<blocks {
            let base = block * q8BlockElements
            var amax: Float = 0
            for i in 0..<q8BlockElements {
                let value = abs(source[base + i])
                if value.isFinite && value > amax { amax = value }
            }
            let scaleHalf: Float16
            let invScale: Float
            if amax > 0 {
                let rawHalf = Float16(amax / 127.0)
                scaleHalf = rawHalf.isFinite ? rawHalf : Float16.greatestFiniteMagnitude
                let storedScale = Float(scaleHalf)
                invScale = storedScale > 0 ? (1.0 / storedScale) : 0
            } else {
                scaleHalf = 0
                invScale = 0
            }
            let bits = scaleHalf.bitPattern.littleEndian
            dst[outOffset] = UInt8(truncatingIfNeeded: bits)
            dst[outOffset + 1] = UInt8(truncatingIfNeeded: bits >> 8)
            outOffset += 2
            if invScale > 0 {
                for i in 0..<q8BlockElements {
                    let v = source[base + i]
                    let clamped: Float = v.isFinite
                        ? min(127.0, max(-127.0, (v * invScale).rounded())) : 0
                    dst[outOffset + i] = UInt8(bitPattern: Int8(clamped))
                }
            } else {
                memset(dst + outOffset, 0, q8BlockElements)
            }
            outOffset += q8BlockElements
        }
        return outOffset
    }

    /// Unpacks `elementCount / 32` standard Q8_0 blocks back into `elementCount`
    /// FP32 values.
    static func unpackQ8_0(from source: UnsafeRawPointer,
                           elementCount: Int,
                           to destination: UnsafeMutablePointer<Float>) {
        precondition(elementCount % q8BlockElements == 0)
        let blocks = elementCount / q8BlockElements
        let src = source.assumingMemoryBound(to: UInt8.self)
        var inOffset = 0
        for block in 0..<blocks {
            let bits = UInt16(src[inOffset]) | (UInt16(src[inOffset + 1]) << 8)
            let scale = Float(Float16(bitPattern: bits))
            inOffset += 2
            let base = block * q8BlockElements
            for i in 0..<q8BlockElements {
                let q = Int8(bitPattern: src[inOffset + i])
                destination[base + i] = Float(q) * scale
            }
            inOffset += q8BlockElements
        }
    }

    private func copySnapshotSegment(bytes: UnsafeRawBufferPointer,
                                     offset: inout Int,
                                     length: Int,
                                     destination: MTLBuffer) throws {
        guard length <= destination.length,
              offset >= 0,
              length >= 0,
              offset <= bytes.count - length,
              let source = bytes.baseAddress?.advanced(by: offset) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        memcpy(destination.contents(), source, length)
        offset += length
    }

    private func zeroAll() {
        for buffer in stateBuffers {
            if let buffer { memset(buffer.contents(), 0, buffer.length) }
        }
        for buffer in convTailBuffers {
            if let buffer { memset(buffer.contents(), 0, buffer.length) }
        }
    }
}
