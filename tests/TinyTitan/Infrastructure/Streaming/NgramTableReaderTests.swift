import Foundation
import Testing
@testable import TinyTitan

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
        #expect(throws: (any Error).self) { try constants("q8_0").tableRowFormat() }
    }
}
