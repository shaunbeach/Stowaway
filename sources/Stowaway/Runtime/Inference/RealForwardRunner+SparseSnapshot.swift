import Foundation
import Metal

/// The part of a Qwen4 snapshot beyond the K/V and recurrent state: the sparse
/// indexer's key caches and the n-gram block's carried state.
///
/// Without them a restore would leave the indexer ranking blocks pooled from
/// the previous conversation's keys, and the n-gram hash starting from its
/// last tokens: fluent and wrong, with no error anywhere. So the snapshot
/// carries both, copied as they stand, and a restore puts back exactly what a
/// live continuation of the same conversation would read.
struct SparseSnapshotLayout: Equatable {
    var indexerLayers: [Int] = []
    var indexerLengths: [Int] = []
    var pleLengths: [Int] = []

    var allLengths: [Int] { indexerLengths + pleLengths }
}

extension RealForwardRunner {
    /// What a snapshot at `position` carries for the indexer and the n-gram
    /// block; empty for a model with neither.
    func sparseSnapshotLayout(position: Int) throws -> SparseSnapshotLayout {
        var layout = SparseSnapshotLayout()
        if let indexer = qsaIndexer {
            layout.indexerLayers = indexer.snapshotLayers
            guard !layout.indexerLayers.isEmpty else {
                throw InferenceStateSnapshotError.stateNotInSnapshot("sparse-indexer")
            }
            layout.indexerLengths = try indexer.snapshotSegmentLengths(
                at: position, layers: layout.indexerLayers)
        }
        if let ple = pleBlock {
            layout.pleLengths = [ple.snapshotWindowBytes,
                                 pleContext.count * MemoryLayout<Int32>.stride]
        }
        return layout
    }

    /// Whether a capture must wait for the queue: the indexer's last key
    /// append and the n-gram window's advance are GPU writes.
    var snapshotNeedsDrain: Bool { qsaIndexer != nil || pleBlock != nil }

    /// Waits for every command buffer already committed on the queue.
    func drainQueueForSnapshot() throws {
        guard let cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb.label = "snapshot.drain"
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
    }

    /// Writes the indexer's and the n-gram block's state to `base` as
    /// `layout` describes it. Returns the bytes written.
    func writeSparseSnapshot(to base: UnsafeMutableRawPointer, position: Int,
                             layout: SparseSnapshotLayout) throws -> Int {
        var used = 0
        if let indexer = qsaIndexer {
            used += try indexer.writeSnapshotPayload(
                to: base, position: position, layers: layout.indexerLayers,
                segmentLengths: layout.indexerLengths)
        }
        if let ple = pleBlock {
            used += ple.writeSnapshotWindow(to: base + used)
            let contextBytes = pleContext.count * MemoryLayout<Int32>.stride
            pleContext.withUnsafeBytes { context in
                if let source = context.baseAddress { memcpy(base + used, source, contextBytes) }
            }
            used += contextBytes
        }
        return used
    }

    /// Puts back the indexer's and the n-gram block's state from `bytes` at
    /// `offset`. A model that has either refuses a snapshot without it, and a
    /// snapshot that carries one this model lacks does not fit it.
    func restoreSparseSnapshot(_ descriptor: InferenceStateSnapshotDescriptor,
                               bytes: UnsafeRawBufferPointer, offset: inout Int) throws {
        // Nothing still queued may write these buffers after they are filled.
        if snapshotNeedsDrain { try drainQueueForSnapshot() }
        if let indexer = qsaIndexer {
            guard let layers = descriptor.indexerLayers,
                  let lengths = descriptor.indexerSegmentLengths else {
                throw InferenceStateSnapshotError.stateNotInSnapshot("sparse-indexer")
            }
            try indexer.restoreSnapshot(position: descriptor.position, layers: layers,
                                        segmentLengths: lengths, bytes: bytes, offset: &offset)
        } else if descriptor.indexerLayers != nil || descriptor.indexerSegmentLengths != nil {
            throw InferenceStateSnapshotError.invalidLayout
        }
        if let ple = pleBlock, let hash = pleHash {
            guard let lengths = descriptor.pleSegmentLengths else {
                throw InferenceStateSnapshotError.stateNotInSnapshot("PLE")
            }
            let stride = MemoryLayout<Int32>.stride
            guard lengths.count == 2, lengths[0] == ple.snapshotWindowBytes,
                  lengths[1] >= 0, lengths[1] % stride == 0,
                  lengths[1] / stride <= hash.ngramSize,
                  offset >= 0, offset <= bytes.count - lengths[0] - lengths[1],
                  let window = bytes.baseAddress?.advanced(by: offset) else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            resetPLEState()
            ple.restoreSnapshotWindow(from: window)
            offset += lengths[0]
            let count = lengths[1] / stride
            pleContext = (0..<count).map {
                bytes.loadUnaligned(fromByteOffset: offset + $0 * stride, as: Int32.self)
            }
            offset += lengths[1]
        } else if descriptor.pleSegmentLengths != nil {
            throw InferenceStateSnapshotError.invalidLayout
        }
    }

    func writeSparseSnapshot(to writer: SnapshotStreamWriter, position: Int,
                             layout: SparseSnapshotLayout) throws -> Int {
        var used = 0
        if let indexer = qsaIndexer {
            used += try indexer.writeSnapshotPayload(
                to: writer, position: position, layers: layout.indexerLayers,
                segmentLengths: layout.indexerLengths)
        }
        if let ple = pleBlock {
            used += try ple.writeSnapshotWindow(to: writer)
            let contextBytes = pleContext.count * MemoryLayout<Int32>.stride
            try pleContext.withUnsafeBytes { context in
                if let source = context.baseAddress, contextBytes > 0 {
                    try writer.write(from: source, count: contextBytes)
                }
            }
            used += contextBytes
        }
        return used
    }

    func restoreSparseSnapshot(_ descriptor: InferenceStateSnapshotDescriptor,
                               from reader: SnapshotStreamReader) throws {
        if snapshotNeedsDrain { try drainQueueForSnapshot() }
        if let indexer = qsaIndexer {
            guard let layers = descriptor.indexerLayers,
                  let lengths = descriptor.indexerSegmentLengths else {
                throw InferenceStateSnapshotError.stateNotInSnapshot("sparse-indexer")
            }
            try indexer.restoreSnapshot(position: descriptor.position, layers: layers,
                                        segmentLengths: lengths, from: reader)
        } else if descriptor.indexerLayers != nil || descriptor.indexerSegmentLengths != nil {
            throw InferenceStateSnapshotError.invalidLayout
        }
        if let ple = pleBlock, let hash = pleHash {
            guard let lengths = descriptor.pleSegmentLengths else {
                throw InferenceStateSnapshotError.stateNotInSnapshot("PLE")
            }
            let stride = MemoryLayout<Int32>.stride
            guard lengths.count == 2, lengths[0] == ple.snapshotWindowBytes,
                  lengths[1] >= 0, lengths[1] % stride == 0,
                  lengths[1] / stride <= hash.ngramSize else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            resetPLEState()
            try ple.restoreSnapshotWindow(from: reader)
            let count = lengths[1] / stride
            var context = [Int32](repeating: 0, count: count)
            if lengths[1] > 0 {
                try context.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else {
                        throw InferenceStateSnapshotError.invalidLayout
                    }
                    try reader.read(into: base, count: lengths[1])
                }
            }
            pleContext = context
        } else if descriptor.pleSegmentLengths != nil {
            throw InferenceStateSnapshotError.invalidLayout
        }
    }
}
