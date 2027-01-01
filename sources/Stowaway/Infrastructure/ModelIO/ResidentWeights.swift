import Foundation
import Metal
import Synchronization

/// Where the token-embedding table sits in `model_weights.bin`, when it can be
/// read a row at a time instead of being held in RAM.
///
/// The table is the one large resident tensor a token barely touches: Qwen4's
/// is 515 MiB and a decode step reads 2 KB of it. Every other resident tensor
/// is read in full for each token, so only this one is worth leaving on disk.
public struct OffRAMEmbedding: Sendable, Equatable {
    /// Absolute file range of the codes, scales and biases together.
    let fileRange: Range<UInt64>
    let rows: Int
    let codeOffset: UInt64
    let codeRowBytes: Int
    let scaleOffset: UInt64
    let biasOffset: UInt64
    /// Bytes of one row's scales, and of its biases (the same width).
    let groupRowBytes: Int

    public var bytes: Int { Int(fileRange.upperBound - fileRange.lowerBound) }

    /// `STOWAWAY_EMBED_IN_RAM=1` keeps the table resident, as it was before.
    /// So does a DFlash drafter, whose blocks look up the target's table.
    static let disabled = {
        let env = ProcessInfo.processInfo.environment
        let drafter = ["STOWAWAY_DFLASH", "STOWAWAY_DFLASH_SHADOW"].contains {
            !["", "0"].contains(env[$0] ?? "")
        }
        return env["STOWAWAY_EMBED_IN_RAM"] == "1" || drafter
    }()

    /// The table's plan, or nil when it has to stay resident: a tied model
    /// reads all of it for the output head, and a layout that interleaves
    /// another tensor with it cannot be split around it.
    static func plan(config: ArchConfig, index: ResidentIndex,
                     disabled: Bool = Self.disabled) -> OffRAMEmbedding? {
        let schema = TensorSchema.schema(for: config.family)
        guard !disabled, !config.tieWordEmbeddings, schema.embedding != schema.lmHead,
              let table = index.entries[schema.embedding],
              let head = index.entries[schema.lmHead], head.fileOffset != table.fileOffset,
              table.scaleSize > 0, table.scaleSize == table.biasSize
        else { return nil }
        let rows = UInt64(table.shape.0)
        guard rows > 0, table.sizeBytes % rows == 0, table.scaleSize % rows == 0 else { return nil }
        let start = min(table.fileOffset, table.scaleOffset, table.biasOffset)
        let end = max(table.fileOffset + table.sizeBytes, table.scaleOffset + table.scaleSize,
                      table.biasOffset + table.biasSize)
        let range = start..<end
        for (name, entry) in index.entries where name != schema.embedding {
            for (offset, size) in [(entry.fileOffset, entry.sizeBytes),
                                   (entry.scaleOffset, entry.scaleSize),
                                   (entry.biasOffset, entry.biasSize)] where size > 0 {
                if offset < range.upperBound, offset + size > range.lowerBound { return nil }
            }
        }
        return OffRAMEmbedding(fileRange: range, rows: Int(rows), codeOffset: table.fileOffset,
                               codeRowBytes: Int(table.sizeBytes / rows),
                               scaleOffset: table.scaleOffset, biasOffset: table.biasOffset,
                               groupRowBytes: Int(table.scaleSize / rows))
    }

    /// Resident bytes an install gives back, for planning a RAM target before
    /// the model is loaded. 0 when the table stays resident or cannot be read.
    public static func plannedBytes(modelDirectory: URL, config: ArchConfig) -> Int {
        let weights = modelDirectory.appendingPathComponent("model_weights.bin")
        guard let index = try? ResidentIndexReader.load(fileURL: weights) else { return 0 }
        return plan(config: config, index: index)?.bytes ?? 0
    }
}

/// The embedding rows a lookup needs, and the ids to look them up by.
struct EmbeddingRows {
    let view: TensorView
    /// One id per token asked for, into `view`. An id outside the vocabulary
    /// stays outside `rowCount`, where the lookup kernels write zeros.
    let ids: [UInt32]
    let rowCount: UInt32
}

/// The resident tensors of `model_weights.bin`: one pinned mapping, or two
/// around an embedding table that stays on disk.
///
/// unchecked-invariant: immutable after `init` except `mappedTable`, which its
/// mutex guards. `pread` does not move the shared file offset.
final class ResidentWeights: @unchecked Sendable {
    private struct Segment {
        let start: UInt64
        let resident: ResidentBuffer
    }

    private let segments: [Segment]
    private let device: MTLDevice
    private let fileURL: URL
    private let fd: Int32
    let offRAMEmbedding: OffRAMEmbedding?
    /// Exact file byte ranges of `model_weights.bin` mapped into RAM (skipping
    /// any `OffRAMEmbedding` hole). Used to target `F_RDADVISE` so load-time
    /// read-ahead never pulls a skipped embedding table into the page cache.
    let mappedFileRanges: [Range<UInt64>]
    /// The whole table, mapped the first time something needs all of it (a
    /// MTP adapter that shares the target's embedding).
    private let mappedTable = Mutex<ResidentBuffer?>(nil)

    var residentBytes: Int { segments.reduce(0) { $0 + $1.resident.buffer.length } }

    init(fileURL: URL, header: ResidentIndexHeader, offRAMEmbedding: OffRAMEmbedding?,
         device: MTLDevice, fileDescriptor: Int32) throws {
        let start = header.indexSize
        let end = header.indexSize + header.residentSize
        var ranges = [start..<end]
        if let hole = offRAMEmbedding?.fileRange {
            // Cut on page boundaries inside the hole, so both mappings start
            // on a page; the table's first and last pages stay resident.
            let page = UInt64(getpagesize())
            let cut = min((hole.lowerBound + page - 1) / page * page, end)
            let resume = max(hole.upperBound / page * page, start)
            if cut > start, resume > cut {
                ranges = resume < end ? [start..<cut, resume..<end] : [start..<cut]
            }
        }
        self.mappedFileRanges = ranges
        self.segments = try ranges.map { range in
            Segment(start: range.lowerBound, resident: try ResidentBuffer(
                fileURL: fileURL, fileOffset: range.lowerBound,
                residentSize: range.upperBound - range.lowerBound,
                device: device, fileDescriptor: fileDescriptor))
        }
        self.device = device
        self.fileURL = fileURL
        self.offRAMEmbedding = ranges == [start..<end] ? nil : offRAMEmbedding
        self.fd = fcntl(fileDescriptor, F_DUPFD_CLOEXEC, 0)
        guard fd >= 0 else {
            throw ModelError.posixFailed(call: "fcntl(F_DUPFD_CLOEXEC)", errno: errno)
        }
    }

    deinit { close(fd) }

    /// The tensor an index entry describes, in whichever mapping holds it.
    func view(_ entry: ResidentIndexEntry) throws -> TensorView {
        let end = max(entry.fileOffset + entry.sizeBytes, entry.scaleOffset + entry.scaleSize,
                      entry.biasOffset + entry.biasSize)
        for segment in segments where entry.fileOffset >= segment.start
            && end <= segment.start + UInt64(segment.resident.buffer.length) {
            return Model.residentView(entry: entry, indexSize: segment.start,
                                      buffer: segment.resident.buffer)
        }
        guard let table = offRAMEmbedding, entry.fileOffset == table.codeOffset else {
            throw ModelError.indexCorrupt(detail: "\(entry.name) is outside the resident mappings")
        }
        let page = UInt64(getpagesize())
        let start = table.fileRange.lowerBound / page * page
        let mapped = try mappedTable.withLock { held in
            if let held { return held }
            let made = try ResidentBuffer(
                fileURL: fileURL, fileOffset: start,
                residentSize: table.fileRange.upperBound - start,
                device: device, fileDescriptor: fd)
            held = made
            return made
        }
        return Model.residentView(entry: entry, indexSize: start, buffer: mapped.buffer)
    }

    /// The rows `tokens` look up, read into a buffer of their own. A prompt
    /// repeats its words, so each distinct row is read once.
    ///
    /// The reads go through the page cache: the common words stay there while
    /// memory is free, and the kernel can drop them when it is not.
    func embeddingRows(for tokens: [Int32], entry: ResidentIndexEntry,
                       vocab: Int) throws -> EmbeddingRows {
        guard let table = offRAMEmbedding, !mappedTable.withLock({ $0 != nil }) else {
            return EmbeddingRows(view: try view(entry), ids: tokens.map { UInt32(bitPattern: $0) },
                                 rowCount: UInt32(vocab))
        }
        var slots: [Int32: UInt32] = [:]
        var distinct: [Int] = []
        for token in tokens
        where token >= 0 && Int(token) < min(table.rows, vocab) && slots[token] == nil {
            slots[token] = UInt32(distinct.count)
            distinct.append(Int(token))
        }
        let count = max(distinct.count, 1)
        let parts = [(table.codeOffset, table.codeRowBytes, 0),
                     (table.scaleOffset, table.groupRowBytes, count * table.codeRowBytes),
                     (table.biasOffset, table.groupRowBytes,
                      count * (table.codeRowBytes + table.groupRowBytes))]
        guard let staged = device.makeBuffer(
            length: count * (table.codeRowBytes + 2 * table.groupRowBytes),
            options: .storageModeShared) else {
            throw ModelError.residentBufferWrapFailed
        }
        staged.label = "embedding.rows"
        nonisolated(unsafe) let base = staged.contents()
        let failure = Mutex<Int32?>(nil)
        let descriptor = fd
        let wanted = distinct
        DispatchQueue.concurrentPerform(iterations: wanted.count * parts.count) { job in
            let (offset, width, destination) = parts[job % parts.count]
            let slot = job / parts.count
            let code = Self.readExactly(
                fd: descriptor, into: base + destination + slot * width, count: width,
                offset: offset + UInt64(wanted[slot]) * UInt64(width))
            if let code { failure.withLock { $0 = code } }
        }
        if let code = failure.withLock({ $0 }) {
            throw ModelError.posixFailed(call: "pread(embedding row)", errno: code)
        }
        return EmbeddingRows(
            view: TensorView(
                buffer: staged, offset: 0, length: UInt64(count * table.codeRowBytes),
                scaleOffset: UInt64(parts[1].2), scaleLength: UInt64(count * table.groupRowBytes),
                biasOffset: UInt64(parts[2].2), biasLength: UInt64(count * table.groupRowBytes),
                shape: (UInt32(count), entry.shape.1, entry.shape.2, entry.shape.3),
                dtype: entry.dtype),
            ids: tokens.map { slots[$0] ?? UInt32(count) }, rowCount: UInt32(count))
    }

    /// nil on success, else the errno (`EIO` for a file that ends early).
    private static func readExactly(fd: Int32, into destination: UnsafeMutableRawPointer,
                                    count: Int, offset: UInt64) -> Int32? {
        var done = 0
        while done < count {
            let got = pread(fd, destination + done, count - done, off_t(offset) + off_t(done))
            if got < 0, errno == EINTR { continue }
            if got < 0 { return errno }
            if got == 0 { return EIO }
            done += got
        }
        return nil
    }
}
