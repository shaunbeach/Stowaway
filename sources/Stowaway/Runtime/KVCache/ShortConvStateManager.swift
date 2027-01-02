import Foundation
import Metal

/// Per-sequence state of LFM2's short-convolution layers (mask 3): the last
/// `kernelSize - 1` gated inputs `B * x` of every channel, fp32
/// `[kernelSize - 1, hidden]` per layer per slot (16 KiB at LFM2.5's 2 x 2048).
///
/// Like the Gated-DeltaNet state it does not grow with context, it is zero
/// for the empty context, and the prompt cache snapshots it beside the KV
/// rows so a restored prefix resumes the convolution exactly.
public final class ShortConvStateManager {
    public let config: ArchConfig
    public let slots: Int
    public let bytesPerLayer: Int
    /// Non-nil only at indices whose layer mask is 3.
    private let buffers: [MTLBuffer?]
    private let speculativeBuffers: [MTLBuffer?]

    public init(device: MTLDevice, config: ArchConfig, slots: Int = 1,
                enableSpeculativeCheckpoint: Bool = false) throws {
        precondition(slots > 0 && slots <= KVCacheManager.maximumSlots,
                     "slots must be between 1 and \(KVCacheManager.maximumSlots)")
        self.config = config
        self.slots = slots
        let taps = config.shortConvKernelSize - 1
        guard taps > 0 else {
            throw ModelError.internalInconsistency(
                detail: "short-convolution layers present but shortConvKernelSize is \(config.shortConvKernelSize)")
        }
        self.bytesPerLayer = taps * config.hiddenSize * MemoryLayout<Float>.stride
        var made: [MTLBuffer?] = []
        var speculative: [MTLBuffer?] = []
        made.reserveCapacity(config.numLayers)
        speculative.reserveCapacity(config.numLayers)
        for layer in 0..<config.numLayers {
            guard config.layerIsShortConv(layer) else {
                made.append(nil)
                speculative.append(nil)
                continue
            }
            guard let buffer = device.makeBuffer(length: bytesPerLayer * slots,
                                                 options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            buffer.label = "shortconv.state.layer\(layer)"
            made.append(buffer)
            if enableSpeculativeCheckpoint {
                guard let spec = device.makeBuffer(length: bytesPerLayer,
                                                   options: .storageModeShared) else {
                    throw ModelError.residentBufferWrapFailed
                }
                spec.label = "shortconv.speculative.layer\(layer)"
                speculative.append(spec)
            } else {
                speculative.append(nil)
            }
        }
        self.buffers = made
        self.speculativeBuffers = speculative
        reset()
    }

    func encodeSpeculativeCapture(commandBuffer: MTLCommandBuffer) throws {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        for layer in buffers.indices where buffers[layer] != nil {
            guard let state = buffers[layer], let spec = speculativeBuffers[layer] else {
                blit.endEncoding()
                throw InferenceStateSnapshotError.invalidLayout
            }
            blit.copy(from: state, sourceOffset: 0,
                      to: spec, destinationOffset: 0,
                      size: bytesPerLayer)
        }
        blit.endEncoding()
    }

    func encodeSpeculativeRestore(commandBuffer: MTLCommandBuffer) throws {
        for layer in buffers.indices where buffers[layer] != nil {
            guard speculativeBuffers[layer] != nil else {
                throw InferenceStateSnapshotError.invalidLayout
            }
        }
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        for layer in buffers.indices {
            guard let state = buffers[layer], let spec = speculativeBuffers[layer] else { continue }
            blit.copy(from: spec, sourceOffset: 0,
                      to: state, destinationOffset: 0,
                      size: bytesPerLayer)
        }
        blit.endEncoding()
    }

    public func state(layer: Int, slot: Int) -> (buffer: MTLBuffer, offset: Int) {
        precondition(slot >= 0 && slot < slots, "slot \(slot) is out of range 0..<\(slots)")
        guard let buffer = buffers[layer] else {
            preconditionFailure("layer \(layer) is not a short-convolution layer")
        }
        return (buffer, slot * bytesPerLayer)
    }

    public func reset() {
        for buffer in buffers { if let buffer { memset(buffer.contents(), 0, buffer.length) } }
    }

    public func reset(slot: Int) {
        precondition(slot >= 0 && slot < slots, "slot \(slot) is out of range 0..<\(slots)")
        for buffer in buffers {
            if let buffer { memset(buffer.contents() + slot * bytesPerLayer, 0, bytesPerLayer) }
        }
    }

    /// Slot 0's state of every conv layer, in layer order, as the prompt
    /// cache's other recurrent segments are.
    func snapshotSegmentLengths() -> [Int] {
        buffers.compactMap { $0 == nil ? nil : bytesPerLayer }
    }

    func appendSnapshotPayload(to payload: inout Data, segmentLengths: [Int]) throws {
        guard segmentLengths == snapshotSegmentLengths() else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        for buffer in buffers {
            guard let buffer else { continue }
            payload.append(buffer.contents().assumingMemoryBound(to: UInt8.self),
                           count: bytesPerLayer)
        }
    }

    /// `appendSnapshotPayload` into memory the caller sized from
    /// `segmentLengths`. Returns the bytes written.
    func writeSnapshotPayload(to base: UnsafeMutableRawPointer,
                              segmentLengths: [Int]) throws -> Int {
        guard segmentLengths == snapshotSegmentLengths() else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        var offset = 0
        for buffer in buffers {
            guard let buffer else { continue }
            memcpy(base + offset, buffer.contents(), bytesPerLayer)
            offset += bytesPerLayer
        }
        return offset
    }

    func writeSnapshotPayload(to writer: SnapshotStreamWriter,
                              segmentLengths: [Int]) throws -> Int {
        guard segmentLengths == snapshotSegmentLengths() else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        var total = 0
        for buffer in buffers {
            guard let buffer else { continue }
            try writer.write(from: buffer.contents(), count: bytesPerLayer)
            total += bytesPerLayer
        }
        return total
    }

    func restoreSnapshot(segmentLengths: [Int],
                         from reader: SnapshotStreamReader) throws {
        guard segmentLengths == snapshotSegmentLengths() else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        reset()
        for buffer in buffers {
            guard let buffer else { continue }
            guard bytesPerLayer <= buffer.length else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            try reader.read(into: buffer.contents(), count: bytesPerLayer)
        }
    }

    func restoreSnapshot(segmentLengths: [Int], bytes: UnsafeRawBufferPointer,
                         offset: inout Int) throws {
        guard segmentLengths == snapshotSegmentLengths() else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        reset()
        for buffer in buffers {
            guard let buffer else { continue }
            guard offset >= 0, offset <= bytes.count - bytesPerLayer,
                  let source = bytes.baseAddress?.advanced(by: offset) else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            memcpy(buffer.contents(), source, bytesPerLayer)
            offset += bytesPerLayer
        }
    }
}
