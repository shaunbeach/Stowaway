import Foundation
import Testing
@testable import Stowaway

/// Row gather over the n-gram table, against a synthetic file whose contents
/// encode their own row index so a misaddressed read is detectable rather than
/// merely wrong-looking.
@Suite("N-gram table reader")
struct NgramTableReaderTests {
    private static let rowDim = 8
    private static let rowCount: UInt64 = 64

    /// Row r is filled with the value r, so reading row r must yield r in
    /// every lane. An off-by-one or a wrong stride lands on a different row and
    /// fails loudly instead of returning plausible embedding data.
    private static func makeTable() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("ngram-\(UUID().uuidString).bin")
        var bytes = [Float16]()
        bytes.reserveCapacity(Int(rowCount) * rowDim)
        for r in 0..<Int(rowCount) {
            bytes += [Float16](repeating: Float16(r), count: rowDim)
        }
        try bytes.withUnsafeBufferPointer {
            try Data(buffer: $0).write(to: url)
        }
        return url
    }

    private static func reader(_ url: URL) throws -> NgramTableReader {
        // Page cache left on for the test: the synthetic file is tiny and
        // F_NOCACHE on a just-written temp file measures nothing useful.
        try NgramTableReader(path: url.path, rowDim: rowDim,
                             rowCount: rowCount, bypassCache: false)
    }

    @Test("Gathers the requested rows in the requested order")
    func gathersInOrder() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let r = try Self.reader(url)
        let want: [UInt32] = [7, 0, 63, 31, 7]
        var out = [Float16](repeating: 0, count: want.count * Self.rowDim)
        try out.withUnsafeMutableBytes { try r.gather(rows: want, into: $0.baseAddress!) }
        for (i, row) in want.enumerated() {
            for lane in 0..<Self.rowDim {
                #expect(out[i * Self.rowDim + lane] == Float16(row),
                        "slot \(i) lane \(lane) should hold row \(row)")
            }
        }
    }

    @Test("fp16 rows gathered at once land where one at a time puts them")
    func gatherManyFloat16() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let reader = try Self.reader(url)
        let rows: [UInt32] = [3, 9, 3, 63, 0, 9, 9, 41]
        var out = [Float16](repeating: .nan, count: rows.count * Self.rowDim)
        try out.withUnsafeMutableBytes { try reader.gatherMany(rows: rows, into: $0.baseAddress!) }
        for (slot, row) in rows.enumerated() {
            #expect(out[(slot * Self.rowDim)..<((slot + 1) * Self.rowDim)].allSatisfy { $0 == Float16(row) })
        }
    }

    @Test("A row past the end is refused, not read out of bounds")
    func rejectsOutOfRange() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let r = try Self.reader(url)
        var out = [Float16](repeating: 0, count: Self.rowDim)
        #expect(throws: NgramTableReader.Failure.self) {
            try out.withUnsafeMutableBytes {
                try r.gather(rows: [UInt32(Self.rowCount)], into: $0.baseAddress!)
            }
        }
    }

    @Test("A table whose size disagrees with the geometry is refused at open")
    func rejectsSizeMismatch() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        // Claiming more rows than the file holds would otherwise read
        // plausible values from wrong offsets rather than failing.
        #expect(throws: NgramTableReader.Failure.self) {
            _ = try NgramTableReader(path: url.path, rowDim: Self.rowDim,
                                     rowCount: Self.rowCount + 1,
                                     bypassCache: false)
        }
        // A wrong row width is the same class of error.
        #expect(throws: NgramTableReader.Failure.self) {
            _ = try NgramTableReader(path: url.path, rowDim: Self.rowDim * 2,
                                     rowCount: Self.rowCount,
                                     bypassCache: false)
        }
    }

    @Test("A missing table fails at open rather than at first gather")
    func rejectsMissingFile() {
        #expect(throws: NgramTableReader.Failure.self) {
            _ = try NgramTableReader(path: "/nonexistent/ngram_table.bin",
                                     rowDim: 160, rowCount: 1, bypassCache: false)
        }
    }

    @Test("Production geometry moves ~5 KiB per token")
    func productionGatherBudget() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let r = try Self.reader(url)
        // 160 fp16 x 16 heads at the real geometry; the fixture's rowDim is
        // smaller, so compute against the real numbers directly.
        let realRowBytes = 160 * MemoryLayout<Float16>.stride
        #expect(realRowBytes == 320)
        #expect(16 * realRowBytes == 5120)
        // And the reader reports its own geometry consistently.
        #expect(r.gatherBytes(headCount: 16) == 16 * r.rowBytes)
    }

    @Test("STOWAWAY_PLE_LRU defaults on, honors =0 and budget, caches hits and evicts LRU tail")
    func lruCacheDefaultsOnMatchesUncachedAndEvictsTail() throws {
        #expect(NgramTableReader.lruEnabled(environment: [:]))
        #expect(NgramTableReader.lruBudgetBytes(environment: [:])
            == NgramTableReader.defaultLRUBudgetBytes)
        #expect(!NgramTableReader.lruEnabled(
            environment: [NgramTableReader.lruEnvironmentKey: "0"]))
        #expect(NgramTableReader.lruBudgetBytes(
            environment: [NgramTableReader.lruEnvironmentKey: "0"]) == 0)
        #expect(NgramTableReader.lruBudgetBytes(
            environment: [NgramTableReader.lruEnvironmentKey: "1"])
            == NgramTableReader.defaultLRUBudgetBytes)
        #expect(NgramTableReader.lruBudgetBytes(
            environment: [NgramTableReader.lruBudgetMiBEnvironmentKey: "8"])
            == 8 * 1_048_576)

        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let uncached = try NgramTableReader(
            path: url.path, rowDim: Self.rowDim, rowCount: Self.rowCount,
            bypassCache: false, lruBudgetBytes: 0)
        #expect(uncached.lruStats == nil)

        // Capacity = 4 rows (4 * 16 bytes = 64 bytes).
        let cached = try NgramTableReader(
            path: url.path, rowDim: Self.rowDim, rowCount: Self.rowCount,
            bypassCache: false, lruBudgetBytes: 4 * Self.rowDim * MemoryLayout<Float16>.stride)
        let stats0 = try #require(cached.lruStats)
        #expect(stats0.capacity == 4 && stats0.entries == 0)

        func readBoth(_ rows: [UInt32]) throws -> ([UInt16], [UInt16]) {
            var a = [Float16](repeating: .nan, count: rows.count * Self.rowDim)
            var b = [Float16](repeating: .nan, count: rows.count * Self.rowDim)
            try a.withUnsafeMutableBytes { try uncached.gather(rows: rows, into: $0.baseAddress!) }
            try b.withUnsafeMutableBytes { try cached.gather(rows: rows, into: $0.baseAddress!) }
            return (a.map(\.bitPattern), b.map(\.bitPattern))
        }

        // Fill capacity with [0, 1, 2, 3] -> 4 misses.
        let (ref1, got1) = try readBoth([0, 1, 2, 3])
        #expect(got1 == ref1)
        let s1 = try #require(cached.lruStats)
        #expect(s1.hits == 0 && s1.misses == 4 && s1.entries == 4)

        // Touch row 0 (making 1 the LRU tail) and duplicate row 0 -> 1 hit.
        let (ref2, got2) = try readBoth([0, 0])
        #expect(got2 == ref2)
        let s2 = try #require(cached.lruStats)
        #expect(s2.hits == 1 && s2.misses == 4)

        // Insert row 4 -> evicts row 1 (not row 0).
        let (ref3, got3) = try readBoth([4])
        #expect(got3 == ref3)
        let s3 = try #require(cached.lruStats)
        #expect(s3.hits == 1 && s3.misses == 5 && s3.entries == 4)

        // Row 0 must hit; row 1 must miss (was evicted).
        let (ref4, got4) = try readBoth([0, 1])
        #expect(got4 == ref4)
        let s4 = try #require(cached.lruStats)
        #expect(s4.hits == 2 && s4.misses == 6)

        // gatherMany also matches uncached bit-identically.
        let batch: [UInt32] = [10, 0, 10, 4, 22, 0]
        var ma = [Float16](repeating: .nan, count: batch.count * Self.rowDim)
        var mb = [Float16](repeating: .nan, count: batch.count * Self.rowDim)
        try ma.withUnsafeMutableBytes { try uncached.gatherMany(rows: batch, into: $0.baseAddress!) }
        try mb.withUnsafeMutableBytes { try cached.gatherMany(rows: batch, into: $0.baseAddress!) }
        #expect(mb.map(\.bitPattern) == ma.map(\.bitPattern))
    }
}

extension NgramTableReaderTests {
    /// Geometry comes from `ple_constants.json`, a file on disk, not a fact of
    /// the build — so an unusable one is reported, not trapped on.
    @Test("Unusable geometry is refused, not trapped on")
    func refusesUnusableGeometry() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }

        for (rowDim, rowCount) in [(0, UInt64(64)), (8, UInt64(0))] {
            #expect(throws: NgramTableReader.Failure.self) {
                _ = try NgramTableReader(path: url.path, rowDim: rowDim,
                                         rowCount: rowCount, bypassCache: false)
            }
        }
        // The multiplication that sizes the table must not wrap: with a row
        // count near `UInt64.max` a wrapping product collapses `expected` to a
        // small number and the size guard below would accept a table built for
        // a different geometry.
        #expect(throws: NgramTableReader.Failure.self) {
            _ = try NgramTableReader(path: url.path, rowDim: Int.max,
                                     rowCount: UInt64.max, bypassCache: false)
        }
    }
}

/// Qwen4's table as Unsloth ships it: IQ4_NL blocks, decoded to fp16 by the
/// gather. Each row's scale is its own row index plus one and its indices run
/// through all sixteen levels, so a wrong row, a wrong block or a swapped
/// nibble half each produce a value no correct decode can.
@Suite("N-gram table reader, IQ4_NL rows")
struct NgramTableReaderIQ4NLTests {
    private static let rowDim = 64            // two 32-value blocks a row
    private static let rowCount: UInt64 = 40
    private static let levels: [Float] = [-127, -104, -83, -65, -49, -35, -22, -10,
                                          1, 13, 25, 38, 53, 69, 89, 113]

    /// Index of value `j` (0..<32) of block `b` in row `r`.
    private static func index(row r: Int, block b: Int, value j: Int) -> Int { (r + b + j) % 16 }

    private static func makeTable(paddingRows: Int = 0) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("ngram-iq4nl-\(UUID().uuidString).bin")
        var bytes: [UInt8] = []
        for r in 0..<(Int(rowCount) + paddingRows) {
            for b in 0..<(rowDim / 32) {
                let scale = Float16(Float(r + 1) / 64).bitPattern
                bytes += [UInt8(scale & 0xFF), UInt8(scale >> 8)]
                // Byte k: value k in the low nibble, value k + 16 in the high.
                for k in 0..<16 {
                    let lo = UInt8(index(row: r, block: b, value: k))
                    let hi = UInt8(index(row: r, block: b, value: k + 16))
                    bytes.append(lo | (hi << 4))
                }
            }
        }
        try Data(bytes).write(to: url)
        return url
    }

    private static func expected(row r: Int) -> [Float16] {
        var out: [Float16] = []
        for b in 0..<(rowDim / 32) {
            let scale = Float(Float16(Float(r + 1) / 64))
            for j in 0..<32 { out.append(Float16(scale * levels[index(row: r, block: b, value: j)])) }
        }
        return out
    }

    @Test("Rows decode to scale x level, in the order asked")
    func decodesRows() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let reader = try NgramTableReader(path: url.path, rowDim: Self.rowDim, rowCount: Self.rowCount,
                                          format: .iq4NL, bypassCache: false)
        #expect(reader.rowBytes == 36)
        let want: [UInt32] = [5, 0, 39, 17, 5]
        var out = [Float16](repeating: 0, count: want.count * Self.rowDim)
        try out.withUnsafeMutableBytes { try reader.gather(rows: want, into: $0.baseAddress!) }
        for (slot, row) in want.enumerated() {
            let got = Array(out[(slot * Self.rowDim)..<((slot + 1) * Self.rowDim)])
            #expect(got == Self.expected(row: Int(row)), "slot \(slot) should hold row \(row)")
        }
    }

    /// A prefill chunk's rows, token-major, with repeats: the batched gather
    /// must leave exactly the bytes the per-token gather leaves.
    @Test("A chunk gathered at once matches one token at a time, repeats included")
    func gatherManyMatchesGather() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let reader = try NgramTableReader(path: url.path, rowDim: Self.rowDim, rowCount: Self.rowCount,
                                          format: .iq4NL, bypassCache: false)
        let heads = 4
        let chunk: [UInt32] = (0..<300).map { UInt32(($0 * 7 + $0 / 5) % 23) }   // many repeats
        let rowValues = heads * Self.rowDim
        var oneByOne = [Float16](repeating: .nan, count: chunk.count * Self.rowDim)
        try oneByOne.withUnsafeMutableBytes { buffer in
            for token in 0..<(chunk.count / heads) {
                try reader.gather(rows: Array(chunk[(token * heads)..<((token + 1) * heads)]),
                                  into: buffer.baseAddress!.advanced(by: token * rowValues * 2))
            }
        }
        var atOnce = [Float16](repeating: .nan, count: chunk.count * Self.rowDim)
        try atOnce.withUnsafeMutableBytes { try reader.gatherMany(rows: chunk, into: $0.baseAddress!) }
        #expect(atOnce.map(\.bitPattern) == oneByOne.map(\.bitPattern))
        #expect(Array(atOnce[0..<Self.rowDim]) == Self.expected(row: Int(chunk[0])))
    }

    @Test("A row past the end fails the batched gather too")
    func gatherManyRejectsOutOfRange() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let reader = try NgramTableReader(path: url.path, rowDim: Self.rowDim, rowCount: Self.rowCount,
                                          format: .iq4NL, bypassCache: false)
        var out = [Float16](repeating: 0, count: 3 * Self.rowDim)
        #expect(throws: NgramTableReader.Failure.self) {
            try out.withUnsafeMutableBytes {
                try reader.gatherMany(rows: [1, UInt32(Self.rowCount), 1], into: $0.baseAddress!)
            }
        }
    }

    @Test("Alignment padding past the last row is accepted, a short table is not")
    func paddingAndSize() throws {
        // Unsloth's table rounds its rows up to a multiple of 512.
        let padded = try Self.makeTable(paddingRows: 7)
        defer { try? FileManager.default.removeItem(at: padded) }
        _ = try NgramTableReader(path: padded.path, rowDim: Self.rowDim, rowCount: Self.rowCount,
                                 format: .iq4NL, bypassCache: false)
        #expect(throws: NgramTableReader.Failure.self) {
            _ = try NgramTableReader(path: padded.path, rowDim: Self.rowDim, rowCount: Self.rowCount + 8,
                                     format: .iq4NL, bypassCache: false)
        }
    }

    @Test("A row width that is not whole IQ4_NL blocks is refused")
    func refusesPartialBlocks() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: NgramTableReader.Failure.self) {
            _ = try NgramTableReader(path: url.path, rowDim: 48, rowCount: 1, format: .iq4NL, bypassCache: false)
        }
    }

    @Test("ple_constants.json table_dtype selects the format")
    func constantsSelectFormat() throws {
        func constants(_ dtype: String?) throws -> PLEConstants {
            var object: [String: Any] = [
                "layer_multipliers": [1, 3, 5], "ngram_heads_offsets": [0],
                "ngram_heads_vocab_sizes": [7], "eos_token_id": 2, "ngram_size": 3,
                "heads_per_ngram": 1, "ple_n_heads": 2, "ple_head_dim": 64,
            ]
            if let dtype { object["table_dtype"] = dtype }
            return try JSONDecoder().decode(PLEConstants.self,
                                            from: JSONSerialization.data(withJSONObject: object))
        }
        #expect(try constants(nil).tableRowFormat() == .float16)
        #expect(try constants("float16").tableRowFormat() == .float16)
        #expect(try constants("iq4_nl").tableRowFormat() == .iq4NL)
        #expect(try constants("q8_0").tableRowFormat() == .q8_0)
        #expect(try constants("q5_1").tableRowFormat() == .q5_1)
        #expect(throws: (any Error).self) { try constants("q4_k").tableRowFormat() }
    }
}

/// Unsloth's more precise tables (`engram/`): Q8_0 and Q5_1 blocks, decoded
/// to fp16 by the gather. Values depend on row, block and position, so a wrong
/// row, block or bit placement produces a value no correct decode can.
@Suite("N-gram table reader, Q8_0 and Q5_1 rows")
struct NgramTableReaderQ8Q5Tests {
    private static let rowDim = 64
    private static let rowCount: UInt64 = 24

    private static func fp16(_ v: Float) -> [UInt8] {
        let bits = Float16(v).bitPattern
        return [UInt8(bits & 0xFF), UInt8(bits >> 8)]
    }

    private static func write(_ bytes: [UInt8], _ tag: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("ngram-\(tag)-\(UUID().uuidString).bin")
        try Data(bytes).write(to: url)
        return url
    }

    /// Q8_0 value j of block b in row r: a signed level spanning -128...127.
    private static func q8(_ r: Int, _ b: Int, _ j: Int) -> Int8 { Int8(truncatingIfNeeded: (r * 37 + b * 11 + j * 9) % 256 - 128) }
    /// Q5_1 level (0...31).
    private static func q5(_ r: Int, _ b: Int, _ j: Int) -> UInt8 { UInt8((r * 7 + b * 5 + j * 3) % 32) }
    private static func scale(_ r: Int, _ b: Int) -> Float { Float(Float16(Float(r + 1) / 128 + Float(b) / 512)) }
    private static func minimum(_ r: Int, _ b: Int) -> Float { Float(Float16(-Float(r) / 16 - Float(b) / 8)) }

    private static func gather(_ url: URL, _ format: NgramTableReader.RowFormat, _ rows: [UInt32]) throws -> [Float16] {
        let reader = try NgramTableReader(path: url.path, rowDim: rowDim, rowCount: rowCount,
                                          format: format, bypassCache: false)
        var out = [Float16](repeating: 0, count: rows.count * rowDim)
        try out.withUnsafeMutableBytes { try reader.gather(rows: rows, into: $0.baseAddress!) }
        return out
    }

    @Test("Q8_0 rows decode to scale x level")
    func q8Rows() throws {
        var bytes: [UInt8] = []
        for r in 0..<Int(Self.rowCount) {
            for b in 0..<(Self.rowDim / 32) {
                bytes += Self.fp16(Self.scale(r, b))
                for j in 0..<32 { bytes.append(UInt8(bitPattern: Self.q8(r, b, j))) }
            }
        }
        let url = try Self.write(bytes, "q8")
        defer { try? FileManager.default.removeItem(at: url) }
        let rows: [UInt32] = [3, 23, 0, 3]
        let got = try Self.gather(url, .q8_0, rows)
        for (slot, r) in rows.enumerated() {
            for b in 0..<(Self.rowDim / 32) {
                for j in 0..<32 {
                    let want = Float16(Self.scale(Int(r), b) * Float(Self.q8(Int(r), b, j)))
                    #expect(got[slot * Self.rowDim + b * 32 + j] == want, "row \(r) block \(b) value \(j)")
                }
            }
        }
    }

    @Test("Q5_1 rows decode to scale x level + minimum")
    func q5Rows() throws {
        var bytes: [UInt8] = []
        for r in 0..<Int(Self.rowCount) {
            for b in 0..<(Self.rowDim / 32) {
                bytes += Self.fp16(Self.scale(r, b)) + Self.fp16(Self.minimum(r, b))
                var qh: UInt32 = 0
                for j in 0..<32 where Self.q5(r, b, j) & 0x10 != 0 { qh |= 1 << UInt32(j) }
                bytes += [UInt8(qh & 0xFF), UInt8((qh >> 8) & 0xFF), UInt8((qh >> 16) & 0xFF), UInt8(qh >> 24)]
                for k in 0..<16 {
                    bytes.append((Self.q5(r, b, k) & 0x0F) | ((Self.q5(r, b, k + 16) & 0x0F) << 4))
                }
            }
        }
        let url = try Self.write(bytes, "q5")
        defer { try? FileManager.default.removeItem(at: url) }
        let rows: [UInt32] = [9, 1, 22]
        let got = try Self.gather(url, .q5_1, rows)
        for (slot, r) in rows.enumerated() {
            for b in 0..<(Self.rowDim / 32) {
                for j in 0..<32 {
                    let want = Float16(Self.scale(Int(r), b) * Float(Self.q5(Int(r), b, j)) + Self.minimum(Int(r), b))
                    #expect(got[slot * Self.rowDim + b * 32 + j] == want, "row \(r) block \(b) value \(j)")
                }
            }
        }
    }
}
