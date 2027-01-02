import Foundation
import StowawayFormat

/// Row gather over Qwen3.8-Flash-Next's n-gram embedding table.
///
/// The table is ~320M rows of `embedDim / heads` fp16 values — 102 GB at the
/// production geometry, far past anything that could be resident. Qwen4's
/// 20.5B-value table also installs from a GGUF as IQ4_NL blocks (4.5 bits a
/// value, 11.5 GB instead of 41): those rows are decoded to fp16 here, after
/// the read, so everything downstream of the gather is unchanged. It is read
/// the way routed experts are: bypassing the page cache, so the declared
/// memory budget stays the real footprint.
///
/// The gather is much friendlier than an expert miss, though, and the
/// difference is worth stating because it shapes how this should be scheduled:
/// a row id depends only on token ids (see `PLEHash`), never on router output
/// or any activation. The rows for token N+1 are therefore knowable the moment
/// token N is sampled, so this read can be issued entirely off the decode
/// critical path — where an expert miss cannot be, because routing is not
/// known until the layer runs.
///
/// unchecked-invariant: file descriptor and table geometry are immutable after
/// `init`, `pread` does not move a shared file offset, and the optional
/// `lruCache` synchronizes all internal state behind its own `NSLock`.
public final class NgramTableReader: @unchecked Sendable {
    /// Phase 3.3 (`STOWAWAY_PLE_LRU=0` disables, default `1`): bounded RAM LRU
    /// cache of decoded FP16 n-gram rows (`STOWAWAY_PLE_LRU_MIB`, default 16 MiB).
    public static let lruEnvironmentKey = "STOWAWAY_PLE_LRU"
    public static let lruBudgetMiBEnvironmentKey = "STOWAWAY_PLE_LRU_MIB"
    public static let defaultLRUBudgetBytes = 16 * 1_048_576

    public static func lruEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        environment[lruEnvironmentKey] != "0"
    }

    public static func lruBudgetBytes(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        guard lruEnabled(environment: environment) else { return 0 }
        if let raw = environment[lruBudgetMiBEnvironmentKey], let mib = Int(raw) {
            return max(1, min(mib, 128)) * 1_048_576
        }
        return defaultLRUBudgetBytes
    }

    /// Fixed-slab O(1) LRU cache storing decoded FP16 rows (`gatheredRowBytes`
    /// each) with zero per-entry allocations after init.
    private final class DecodedRowLRU {
        let capacity: Int
        let rowBytes: Int
        private let lock = NSLock()
        private let slab: UnsafeMutableRawPointer
        private var keys: [UInt32]
        private var prev: [Int]
        private var next: [Int]
        private var head = -1
        private var tail = -1
        private var usedCount = 0
        private var slotByKey: [UInt32: Int]
        private var hits: UInt64 = 0
        private var misses: UInt64 = 0

        init(capacity: Int, rowBytes: Int) {
            self.capacity = capacity
            self.rowBytes = rowBytes
            self.slab = UnsafeMutableRawPointer.allocate(
                byteCount: max(1, capacity * rowBytes), alignment: 16)
            self.keys = [UInt32](repeating: 0, count: capacity)
            self.prev = [Int](repeating: -1, count: capacity)
            self.next = [Int](repeating: -1, count: capacity)
            self.slotByKey = [:]
            self.slotByKey.reserveCapacity(capacity)
        }

        deinit { slab.deallocate() }

        var stats: (hits: UInt64, misses: UInt64, entries: Int, capacity: Int) {
            lock.lock()
            defer { lock.unlock() }
            return (hits, misses, usedCount, capacity)
        }

        /// Copies any cached rows into `destination + slotIndex[k] * rowBytes`
        /// and returns the indices into `uniqueRows` that missed.
        func lookupBatch(uniqueRows: [UInt32],
                         targetSlots: [Int],
                         destination: UnsafeMutableRawPointer) -> [Int] {
            lock.lock()
            defer { lock.unlock() }
            var missed: [Int] = []
            for k in 0..<uniqueRows.count {
                let row = uniqueRows[k]
                if let slot = slotByKey[row] {
                    memcpy(destination.advanced(by: targetSlots[k] * rowBytes),
                           slab.advanced(by: slot * rowBytes), rowBytes)
                    moveToHead(slot)
                    hits &+= 1
                } else {
                    misses &+= 1
                    missed.append(k)
                }
            }
            return missed
        }

        /// Inserts newly decoded rows from `destination + targetSlots[k] * rowBytes`.
        func insertBatch(uniqueRows: [UInt32],
                         missedIndices: [Int],
                         targetSlots: [Int],
                         source: UnsafeRawPointer) {
            lock.lock()
            defer { lock.unlock() }
            for k in missedIndices {
                let row = uniqueRows[k]
                let src = source.advanced(by: targetSlots[k] * rowBytes)
                if let existing = slotByKey[row] {
                    memcpy(slab.advanced(by: existing * rowBytes), src, rowBytes)
                    moveToHead(existing)
                    continue
                }
                let slot: Int
                if usedCount < capacity {
                    slot = usedCount
                    usedCount += 1
                    attachAtHead(slot)
                } else {
                    slot = tail
                    slotByKey.removeValue(forKey: keys[slot])
                    moveToHead(slot)
                }
                keys[slot] = row
                slotByKey[row] = slot
                memcpy(slab.advanced(by: slot * rowBytes), src, rowBytes)
            }
        }

        private func attachAtHead(_ slot: Int) {
            prev[slot] = -1
            next[slot] = head
            if head >= 0 { prev[head] = slot } else { tail = slot }
            head = slot
        }

        private func moveToHead(_ slot: Int) {
            guard slot != head else { return }
            let p = prev[slot]
            let n = next[slot]
            if p >= 0 { next[p] = n }
            if n >= 0 { prev[n] = p } else { tail = p }
            attachAtHead(slot)
        }
    }
    /// How a row is stored on disk. The gather always delivers fp16.
    public enum RowFormat: String, Sendable {
        /// `rowDim` fp16 values.
        case float16
        /// llama.cpp IQ4_NL blocks: per 32 values an fp16 scale and 16 bytes of
        /// 4-bit indices into `kvalues_iq4nl` (18 bytes). Unsloth ships Qwen4's
        /// table this way in every quant up to Q4_K_XL.
        case iq4NL = "iq4_nl"
        /// llama.cpp Q8_0: per 32 values an fp16 scale and 32 int8 (34 bytes).
        /// Unsloth's most precise quantized table (relative RMSE 0.005 against
        /// BF16, against IQ4_NL's 0.076), in their Q6/Q8 quants and `engram/`.
        case q8_0 = "q8_0"
        /// llama.cpp Q5_1: per 32 values fp16 scale and minimum, 4 bytes of
        /// high bits and 16 of low nibbles (24 bytes); relative RMSE 0.038.
        case q5_1 = "q5_1"

        /// Bytes one row of `rowDim` values occupies, or nil when the format
        /// cannot hold a row that wide.
        func rowBytes(rowDim: Int) -> Int? {
            switch self {
            case .float16:
                let (bytes, overflow) = rowDim.multipliedReportingOverflow(by: MemoryLayout<Float16>.stride)
                return overflow ? nil : bytes
            case .iq4NL, .q8_0, .q5_1:
                guard rowDim % 32 == 0 else { return nil }
                return rowDim / 32 * blockBytes
            }
        }

        /// Bytes per 32-value block of a GGUF row format.
        private var blockBytes: Int {
            switch self {
            case .float16: return 64
            case .iq4NL: return 18
            case .q8_0: return 34
            case .q5_1: return 24
            }
        }

        /// The GGUF type that decodes a row, or nil for raw fp16.
        var ggufType: GGUFType? {
            switch self {
            case .float16: return nil
            case .iq4NL: return .iq4NL
            case .q8_0: return .q8_0
            case .q5_1: return .q5_1
            }
        }
    }

    public enum Failure: Error, CustomStringConvertible {
        case openFailed(path: String, errno: Int32)
        case sizeMismatch(path: String, expected: UInt64, actual: UInt64)
        case invalidGeometry(rowDim: Int, rowCount: UInt64)
        case decodeFailed(row: UInt32, detail: String)
        case rowOutOfRange(row: UInt32, rowCount: UInt64)
        case readFailed(row: UInt32, errno: Int32)
        case shortRead(row: UInt32, expected: Int, got: Int)

        public var description: String {
            switch self {
            case .openFailed(let p, let e):
                return "n-gram table open(\(p)) failed: \(String(cString: strerror(e)))"
            case .sizeMismatch(let p, let expected, let actual):
                return "n-gram table \(p) is \(actual) bytes; expected at least "
                    + "\(expected) and at most 1 MiB of alignment padding past "
                    + "it. The table does not match the manifest's geometry"
            case .invalidGeometry(let rowDim, let count):
                return "n-gram table geometry is not usable: rowDim \(rowDim), "
                    + "rowCount \(count). Both come from ple_constants.json, so "
                    + "the sidecar is corrupt or built for another model"
            case .decodeFailed(let row, let detail):
                return "n-gram row \(row) could not be decoded: \(detail)"
            case .rowOutOfRange(let row, let count):
                return "n-gram row \(row) is outside the table's \(count) rows"
            case .readFailed(let row, let e):
                return "n-gram row \(row) read failed: \(String(cString: strerror(e)))"
            case .shortRead(let row, let expected, let got):
                return "n-gram row \(row) short read: expected \(expected), got \(got)"
            }
        }
    }

    private let fd: Int32
    public let path: String
    /// Values per row: `embedDim / totalHeads` (160 in production).
    public let rowDim: Int
    /// Bytes a row occupies on disk.
    public let rowBytes: Int
    /// Bytes a row occupies once gathered: `rowDim` fp16 values, whatever the
    /// format on disk. Stride a destination by this, never by `rowBytes`.
    public var gatheredRowBytes: Int { rowDim * MemoryLayout<Float16>.stride }
    public let format: RowFormat
    public let rowCount: UInt64
    private let lruCache: DecodedRowLRU?

    public var lruStats: (hits: UInt64, misses: UInt64, entries: Int, capacity: Int)? {
        lruCache?.stats
    }

    /// - Parameters:
    ///   - rowCount: expected rows, from the manifest's PLE geometry. The file
    ///     size is checked against it: a table that disagrees would otherwise
    ///     be read at plausible but wrong offsets, returning real embedding
    ///     data from the wrong rows.
    ///   - bypassCache: keep the gather out of the page cache. Default on,
    ///     because a bounded footprint is the point of streaming.
    ///   - format: how rows are stored; `ple_constants.json`'s `table_dtype`.
    ///   - lruBudgetBytes: override for `STOWAWAY_PLE_LRU` byte budget (nil
    ///     reads the environment; 0 disables the LRU cache).
    public init(path: String, rowDim: Int, rowCount: UInt64,
                format: RowFormat = .float16,
                bypassCache: Bool = true,
                lruBudgetBytes: Int? = nil) throws {
        // Thrown, not a precondition: both values come from `ple_constants.json`,
        // which is a file on disk rather than a fact of the build. A corrupt or
        // foreign sidecar used to abort the process here instead of reporting
        // itself.
        guard rowDim > 0, rowCount > 0 else {
            throw Failure.invalidGeometry(rowDim: rowDim, rowCount: rowCount)
        }
        // No symbolic link, like every other read of an install.
        let opened = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard opened >= 0 else {
            throw Failure.openFailed(path: path, errno: errno)
        }
        if bypassCache { _ = fcntl(opened, F_NOCACHE, 1) }
        var st = stat()
        guard fstat(opened, &st) == 0 else {
            let code = errno
            close(opened)
            throw Failure.openFailed(path: path, errno: code)
        }
        // Checked, not wrapping. `rowCount &* bytes` could wrap to a small
        // number, which collapses `expected` and lets the size guard below
        // accept a table built for a completely different geometry.
        guard let rowBytes = format.rowBytes(rowDim: rowDim), rowBytes > 0 else {
            close(opened)
            throw Failure.invalidGeometry(rowDim: rowDim, rowCount: rowCount)
        }
        let bytes = rowBytes
        let (expected, sizeOverflow) = rowCount.multipliedReportingOverflow(
            by: UInt64(bytes))
        guard !sizeOverflow else {
            close(opened)
            throw Failure.invalidGeometry(rowDim: rowDim, rowCount: rowCount)
        }
        // The checkpoint pads the table past its last addressable row (the
        // shipped one rounds up to a 512-row boundary), so an exact size is
        // the wrong check. What this must still catch is a table built for a
        // different geometry, and that differs by a whole head -- 20M rows,
        // 6.4 GB -- not by alignment. Allowing at most 1 MiB of surplus
        // separates the two by three orders of magnitude.
        let size = UInt64(st.st_size)
        let surplusLimit: UInt64 = 1 << 20
        guard size >= expected, size - expected <= surplusLimit,
              size % UInt64(bytes) == 0 else {
            close(opened)
            throw Failure.sizeMismatch(path: path, expected: expected,
                                       actual: size)
        }
        self.fd = opened
        self.path = path
        self.rowDim = rowDim
        self.rowBytes = bytes
        self.rowCount = rowCount
        self.format = format
        let outRowBytes = rowDim * MemoryLayout<Float16>.stride
        let budget = lruBudgetBytes ?? Self.lruBudgetBytes()
        let lruCapacity = outRowBytes > 0 ? budget / outRowBytes : 0
        self.lruCache = lruCapacity > 0
            ? DecodedRowLRU(capacity: lruCapacity, rowBytes: outRowBytes) : nil
    }

    deinit { close(fd) }

    /// Gathers `rows` into `destination`, which must hold
    /// `rows.count * rowDim` fp16 values. Rows land in the order given, which
    /// is head order — the caller concatenates them into the PLE input.
    public func gather(rows: [UInt32],
                       into destination: UnsafeMutableRawPointer) throws {
        if let lruCache {
            try gatherWithLRU(rows: rows, into: destination, lru: lruCache)
            return
        }
        let outBytes = gatheredRowBytes
        // The rows are scattered over a table far larger than the page cache,
        // so most reads go to the SSD: one at a time, a token's 16 cost ~1.4 ms
        // of decode on Qwen4. Issued together they cost about one read.
        var raw = [UInt8](repeating: 0, count: rows.count * rowBytes)
        let stride = rowBytes
        try raw.withUnsafeMutableBytes { buffer in
            let base = buffer.baseAddress!
            if format == .float16 {
                try readConcurrently(rows: rows) { i in destination.advanced(by: i * outBytes) }
            } else {
                try readConcurrently(rows: rows) { i in base.advanced(by: i * stride) }
            }
        }
        guard let type = format.ggufType else { return }
        for (i, row) in rows.enumerated() {
            let values: [Float]
            do {
                values = try GGUFDequant.decode(
                    type: type, bytes: raw[(i * stride)..<((i + 1) * stride)])
            } catch {
                throw Failure.decodeFailed(row: row, detail: "\(error)")
            }
            let out = destination.advanced(by: i * outBytes)
                .bindMemory(to: Float16.self, capacity: rowDim)
            for (j, value) in values.enumerated() { out[j] = Float16(value) }
        }
    }

    /// `gather` over a whole prefill chunk: `rows` token-major, row `i`
    /// landing at `destination + i * gatheredRowBytes`, exactly the bytes
    /// `gather` would put there. A document's n-grams repeat, so each
    /// distinct row is read and decoded once and copied to its repeats, and
    /// every read is in flight together rather than one token's 16 at a time
    /// (1,833 tokens took ~0.9 s that way, most of it waiting on the SSD).
    public func gatherMany(rows: [UInt32],
                           into destination: UnsafeMutableRawPointer) throws {
        if let lruCache {
            try gatherWithLRU(rows: rows, into: destination, lru: lruCache)
            return
        }
        let outBytes = gatheredRowBytes
        var firstIndex: [UInt32: Int] = [:]
        firstIndex.reserveCapacity(rows.count)
        var unique: [Int] = []
        unique.reserveCapacity(rows.count)
        for (i, row) in rows.enumerated() where firstIndex[row] == nil {
            firstIndex[row] = i
            unique.append(i)
        }
        let uniqueRows = unique.map { rows[$0] }
        if let type = format.ggufType {
            let stride = rowBytes
            let raw = UnsafeMutableRawPointer.allocate(byteCount: max(1, unique.count * stride),
                                                       alignment: 16)
            defer { raw.deallocate() }
            try readConcurrently(rows: uniqueRows) { k in raw.advanced(by: k * stride) }
            try decodeConcurrently(type: type, raw: raw, count: unique.count) { k in
                destination.advanced(by: unique[k] * outBytes)
            }
        } else {
            try readConcurrently(rows: uniqueRows) { k in destination.advanced(by: unique[k] * outBytes) }
        }
        for (i, row) in rows.enumerated() {
            let first = firstIndex[row] ?? i
            if first != i {
                memcpy(destination.advanced(by: i * outBytes),
                       destination.advanced(by: first * outBytes), outBytes)
            }
        }
    }

    /// Deduplicates `rows`, serves cached decoded FP16 rows from `lru`, reads
    /// and decodes only misses concurrently, updates `lru`, and fans out any
    /// duplicate positions. Returns byte-identical FP16 output to uncached
    /// `gather` / `gatherMany`.
    private func gatherWithLRU(rows: [UInt32],
                               into destination: UnsafeMutableRawPointer,
                               lru: DecodedRowLRU) throws {
        guard !rows.isEmpty else { return }
        let outBytes = gatheredRowBytes
        var firstIndex: [UInt32: Int] = [:]
        firstIndex.reserveCapacity(rows.count)
        var uniqueSlots: [Int] = []
        uniqueSlots.reserveCapacity(rows.count)
        for (i, row) in rows.enumerated() where firstIndex[row] == nil {
            firstIndex[row] = i
            uniqueSlots.append(i)
        }
        let uniqueRows = uniqueSlots.map { rows[$0] }
        let missed = lru.lookupBatch(
            uniqueRows: uniqueRows, targetSlots: uniqueSlots, destination: destination)
        if !missed.isEmpty {
            let missedRows = missed.map { uniqueRows[$0] }
            if let type = format.ggufType {
                let stride = rowBytes
                let raw = UnsafeMutableRawPointer.allocate(
                    byteCount: max(1, missedRows.count * stride), alignment: 16)
                defer { raw.deallocate() }
                try readConcurrently(rows: missedRows) { m in raw.advanced(by: m * stride) }
                try decodeConcurrently(type: type, raw: raw, count: missedRows.count) { m in
                    destination.advanced(by: uniqueSlots[missed[m]] * outBytes)
                }
            } else {
                try readConcurrently(rows: missedRows) { m in
                    destination.advanced(by: uniqueSlots[missed[m]] * outBytes)
                }
            }
            lru.insertBatch(
                uniqueRows: uniqueRows, missedIndices: missed,
                targetSlots: uniqueSlots, source: destination)
        }
        for (i, row) in rows.enumerated() {
            let first = firstIndex[row] ?? i
            if first != i {
                memcpy(destination.advanced(by: i * outBytes),
                       destination.advanced(by: first * outBytes), outBytes)
            }
        }
    }

    /// Decodes `count` stored rows laid end to end at `raw` into fp16 at the
    /// targets, in parallel. The same decode `gather` runs, row for row.
    private func decodeConcurrently(type: GGUFType, raw: UnsafeMutableRawPointer, count: Int,
                                    target: (Int) -> UnsafeMutableRawPointer) throws {
        guard count > 0 else { return }
        let chunks = min(count, 64)
        var failures = [Error?](repeating: nil, count: chunks)
        let stride = rowBytes, dim = rowDim
        failures.withUnsafeMutableBufferPointer { slots in
            // As in `readConcurrently`: `parallelFor` returns only after every
            // chunk has, and each chunk writes only its own rows and slot.
            nonisolated(unsafe) let slots = slots
            nonisolated(unsafe) let targets = (0..<count).map(target)
            nonisolated(unsafe) let source = raw
            parallelFor(iterations: chunks) { c in
                var k = c
                while k < count {
                    do {
                        let values = try GGUFDequant.decode(
                            type: type,
                            bytes: UnsafeRawBufferPointer(start: source.advanced(by: k * stride),
                                                          count: stride))
                        let out = targets[k].bindMemory(to: Float16.self, capacity: dim)
                        for (j, value) in values.enumerated() { out[j] = Float16(value) }
                    } catch {
                        slots[c] = error
                        return
                    }
                    k += chunks
                }
            }
        }
        if let failure = failures.first(where: { $0 != nil }) ?? nil {
            throw Failure.decodeFailed(row: 0, detail: "\(failure)")
        }
    }

    /// Reads every row into the target its index names, the reads in flight
    /// together. The first failure (by row order) is rethrown.
    private func readConcurrently(rows: [UInt32],
                                  target: (Int) -> UnsafeMutableRawPointer) throws {
        if rows.count <= 1 {
            for (i, row) in rows.enumerated() { try read(row: row, into: target(i)) }
            return
        }
        var failures = [Error?](repeating: nil, count: rows.count)
        failures.withUnsafeMutableBufferPointer { slots in
            // `parallelFor` returns only after every iteration has, so the
            // pointers outlive the closure; Swift cannot see that and unsafe
            // pointers are not `Sendable`, which these bindings record. Each
            // iteration writes only its own row's bytes and its own slot.
            nonisolated(unsafe) let slots = slots
            nonisolated(unsafe) let targets = (0..<rows.count).map(target)
            let reader = self
            parallelFor(iterations: rows.count) { i in
                do { try reader.read(row: rows[i], into: targets[i]) } catch { slots[i] = error }
            }
        }
        if let failure = failures.first(where: { $0 != nil }) ?? nil { throw failure }
    }

    /// One row's stored bytes, `rowBytes` of them, into `target`.
    private func read(row: UInt32, into target: UnsafeMutableRawPointer) throws {
        guard UInt64(row) < rowCount else {
            throw Failure.rowOutOfRange(row: row, rowCount: rowCount)
        }
        let offset = UInt64(row) &* UInt64(rowBytes)
        var moved = 0
        while moved < rowBytes {
            let n = pread(fd, target.advanced(by: moved),
                          rowBytes - moved, off_t(offset) + off_t(moved))
            if n < 0 {
                if errno == EINTR { continue }
                throw Failure.readFailed(row: row, errno: errno)
            }
            if n == 0 {
                throw Failure.shortRead(row: row, expected: rowBytes, got: moved)
            }
            moved += n
        }
    }

    /// Bytes one token's gather moves, for budgeting. At the production
    /// geometry this is 16 x 320 B = 5 KiB per token — three orders of
    /// magnitude under a routed-expert token's traffic (Qwen4's IQ4_NL table:
    /// 16 x 72 B).
    public func gatherBytes(headCount: Int) -> Int { headCount * rowBytes }
}
