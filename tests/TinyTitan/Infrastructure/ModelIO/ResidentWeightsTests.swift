import Testing
import Foundation
import Metal
@testable import TinyTitan

/// The embedding table read from disk a row at a time must hand the lookup
/// kernels exactly the bytes the resident table would have.
@Suite struct ResidentWeightsTests {
    private static let rows = 40
    private static let codeWidth = 1024
    private static let groupWidth = 32
    private static let indexSize: UInt64 = 16_384

    private struct Fixture {
        let url: URL
        let index: ResidentIndex
        let config: ArchConfig
        let bytes: [UInt8]
    }

    private func entry(_ name: String, _ offset: UInt64, _ size: Int, scales: UInt64 = 0,
                       biases: UInt64 = 0, groups: Int = 0) -> ResidentIndexEntry {
        ResidentIndexEntry(name: name, dtype: 0, fileOffset: offset, sizeBytes: UInt64(size),
                           shape: (UInt32(Self.rows), UInt32(Self.codeWidth), 0, 0),
                           scaleOffset: scales, scaleSize: UInt64(groups),
                           biasOffset: biases, biasSize: UInt64(groups))
    }

    /// head | embedding codes, scales, biases | norm, none of them on a page
    /// boundary, over bytes with no period the offsets could hide behind.
    private func fixture(gap: Int = 100) throws -> Fixture {
        let config = ArchConfig.qwen38FlashNext
        let schema = TensorSchema.schema(for: config.family)
        let codes = Self.rows * Self.codeWidth, groups = Self.rows * Self.groupWidth
        let head = Self.indexSize
        let table = head + UInt64(codes + 2 * groups + gap)
        let scales = table + UInt64(codes), biases = scales + UInt64(groups)
        let norm = biases + UInt64(groups)
        let entries = [
            entry(schema.lmHead, head, codes, scales: head + UInt64(codes),
                  biases: head + UInt64(codes + groups), groups: groups),
            entry(schema.embedding, table, codes, scales: scales, biases: biases, groups: groups),
            entry("norm", norm, 512),
        ]
        let end = Int(norm) + 512
        var state: UInt64 = 0x9E37_79B9
        let bytes = (0..<end).map { _ -> UInt8 in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return UInt8(truncatingIfNeeded: state >> 33)
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("stowaway-resident-\(UUID().uuidString).bin")
        try Data(bytes).write(to: url)
        let index = ResidentIndex(
            header: ResidentIndexHeader(indexSize: Self.indexSize,
                                        residentSize: UInt64(end) - Self.indexSize,
                                        entryCount: UInt64(entries.count)),
            entries: Dictionary(uniqueKeysWithValues: entries.map { ($0.name, $0) }))
        return Fixture(url: url, index: index, config: config, bytes: bytes)
    }

    private func load(_ fixture: Fixture, offRAM: Bool = true) throws -> ResidentWeights {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let fd = open(fixture.url.path, O_RDONLY)
        defer { close(fd) }
        let plan = OffRAMEmbedding.plan(config: fixture.config, index: fixture.index,
                                        disabled: !offRAM)
        #expect((plan != nil) == offRAM)
        return try ResidentWeights(fileURL: fixture.url, header: fixture.index.header,
                                   offRAMEmbedding: plan, device: device, fileDescriptor: fd)
    }

    private func bytes(_ buffer: MTLBuffer, _ offset: UInt64, _ count: Int) -> [UInt8] {
        Array(UnsafeRawBufferPointer(start: buffer.contents() + Int(offset), count: count))
    }

    private func file(_ fixture: Fixture, _ offset: UInt64, _ count: Int) -> [UInt8] {
        Array(fixture.bytes[Int(offset)..<Int(offset) + count])
    }

    @Test func rowsMatchTheFileAndRepeatsShareOne() throws {
        let fixture = try fixture()
        defer { try? FileManager.default.removeItem(at: fixture.url) }
        let weights = try load(fixture)
        let table = try #require(fixture.index.entries[
            TensorSchema.schema(for: fixture.config.family).embedding])
        let tokens: [Int32] = [39, 0, 7, 39, 0, 21]
        let rows = try weights.embeddingRows(for: tokens, entry: table, vocab: Self.rows)
        #expect(rows.rowCount == 4)
        #expect(rows.ids == [0, 1, 2, 0, 1, 3])
        for (token, id) in zip(tokens, rows.ids) {
            let t = UInt64(token), i = UInt64(id)
            let code = UInt64(Self.codeWidth), group = UInt64(Self.groupWidth)
            #expect(bytes(rows.view.buffer, rows.view.offset + i * code, Self.codeWidth)
                    == file(fixture, table.fileOffset + t * code, Self.codeWidth))
            #expect(bytes(rows.view.buffer, rows.view.scaleOffset + i * group, Self.groupWidth)
                    == file(fixture, table.scaleOffset + t * group, Self.groupWidth))
            #expect(bytes(rows.view.buffer, rows.view.biasOffset + i * group, Self.groupWidth)
                    == file(fixture, table.biasOffset + t * group, Self.groupWidth))
        }
    }

    /// The kernels write zeros for an id past the row count they are given.
    @Test func tokensOutsideTheVocabularyStayOutside() throws {
        let fixture = try fixture()
        defer { try? FileManager.default.removeItem(at: fixture.url) }
        let weights = try load(fixture)
        let table = try #require(fixture.index.entries[
            TensorSchema.schema(for: fixture.config.family).embedding])
        let rows = try weights.embeddingRows(for: [-1, 5, 40, 30], entry: table, vocab: 30)
        #expect(rows.rowCount == 1)
        #expect(rows.ids == [1, 0, 1, 1])
        let none = try weights.embeddingRows(for: [-1], entry: table, vocab: 30)
        #expect(none.ids[0] >= none.rowCount)
    }

    @Test func everyOtherTensorReadsTheSameAroundTheHole() throws {
        let fixture = try fixture()
        defer { try? FileManager.default.removeItem(at: fixture.url) }
        let weights = try load(fixture), whole = try load(fixture, offRAM: false)
        #expect(weights.residentBytes < whole.residentBytes)
        for entry in fixture.index.entries.values {
            for side in [weights, whole] {
                let view = try side.view(entry)
                #expect(bytes(view.buffer, view.offset, Int(entry.sizeBytes))
                        == file(fixture, entry.fileOffset, Int(entry.sizeBytes)), "\(entry.name)")
                #expect(bytes(view.buffer, view.scaleOffset, Int(entry.scaleSize))
                        == file(fixture, entry.scaleOffset, Int(entry.scaleSize)), "\(entry.name)")
                #expect(bytes(view.buffer, view.biasOffset, Int(entry.biasSize))
                        == file(fixture, entry.biasOffset, Int(entry.biasSize)), "\(entry.name)")
            }
        }
    }

    @Test func tablesThatMustStayResidentDo() throws {
        let fixture = try fixture()
        defer { try? FileManager.default.removeItem(at: fixture.url) }
        // The head is the same tensor, so a token reads all of it.
        let tied = ArchConfig.gemma4_26B_A4B
        #expect(OffRAMEmbedding.plan(config: tied, index: fixture.index, disabled: false) == nil)
        // Another tensor sits between the codes and the biases.
        let schema = TensorSchema.schema(for: fixture.config.family)
        let table = try #require(fixture.index.entries[schema.embedding])
        var entries = fixture.index.entries
        entries["inside"] = entry("inside", table.scaleOffset, 16)
        let mixed = ResidentIndex(header: fixture.index.header, entries: entries)
        #expect(OffRAMEmbedding.plan(config: fixture.config, index: mixed, disabled: false) == nil)
    }
}
