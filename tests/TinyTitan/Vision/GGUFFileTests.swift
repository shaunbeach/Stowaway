import Foundation
import Testing
@testable import TinyTitan

/// The mmproj header reader against headers no real converter writes: sizes
/// that do not fit an integer, and arrays nested without end. Each must throw;
/// before these checks the first two trapped and the last ran out of stack.
@Suite struct GGUFFileTests {
    private typealias Writer = VisionEncoderTests.GGUFWriter

    /// A file with one tensor, whose dimensions and offset are whatever the
    /// test asks for, over `payload` bytes of data.
    private static func file(dimensions: [UInt64], type: UInt32 = 1, offset: UInt64 = 0,
                             payload: Int = 64) -> Data {
        var out = Writer()
        out.header(tensorCount: 1, metadataCount: 0)
        out.str("t")
        out.u32(UInt32(dimensions.count))
        for d in dimensions { out.u64(d) }
        out.u32(type)
        out.u64(offset)
        while out.data.count % 32 != 0 { out.data.append(0) }
        out.data.append(Data(repeating: 0, count: payload))
        return out.data
    }

    /// A file with no tensors and one metadata value: a u8 under `levels`
    /// arrays.
    private static func nested(levels: Int) -> Data {
        var out = Writer()
        out.header(tensorCount: 0, metadataCount: 1)
        out.str("k")
        out.u32(levels == 0 ? 0 : 9)
        for level in 0..<levels {
            out.u32(level == levels - 1 ? 0 : 9)
            out.u64(1)
        }
        out.data.append(7)
        return out.data
    }

    @Test func aTensorThatFillsTheFileIsRead() throws {
        let file = try GGUFFile(data: Self.file(dimensions: [8, 4]))
        #expect(file.tensors["t"]?.elementCount == 32)
        #expect(throws: GGUFFile.ReadError.truncated("tensor t")) {
            _ = try GGUFFile(data: Self.file(dimensions: [8, 4], offset: 1))
        }
    }

    /// The element count overflows, for a type this reader loads and for one
    /// it only lists (`elementCount` is public and is asked of both).
    @Test(arguments: [UInt32(1), UInt32(12)])
    func dimensionsThatOverflowAreRefused(type: UInt32) {
        for dimensions in [[1 << 32, 1 << 32], [UInt64(Int.max), 2], [1 << 20, 1 << 20, 1 << 20, 1 << 20]] {
            #expect(throws: GGUFFile.ReadError.invalid("tensor t has more elements than fit an integer")) {
                _ = try GGUFFile(data: Self.file(dimensions: dimensions, type: type))
            }
        }
    }

    /// The element count fits, but its bytes, or their end in the file, do not.
    @Test func sizesAndOffsetsThatOverflowAreRefused() {
        #expect(throws: GGUFFile.ReadError.truncated("tensor t")) {
            _ = try GGUFFile(data: Self.file(dimensions: [UInt64(Int.max)]))
        }
        #expect(throws: GGUFFile.ReadError.truncated("tensor t")) {
            _ = try GGUFFile(data: Self.file(dimensions: [1], offset: UInt64(Int.max)))
        }
        #expect(throws: GGUFFile.ReadError.truncated("tensor t")) {
            _ = try GGUFFile(data: Self.file(dimensions: [UInt64(Int.max) / 2], offset: 64))
        }
    }

    @Test func arraysNestToTheLimitAndNoFurther() throws {
        var value = try #require(try GGUFFile(data: Self.nested(levels: 8)).metadata["k"])
        for _ in 0..<8 { value = try #require(value.array?.first) }
        #expect(value == .unsigned(7))
        for levels in [9, 1_000_000] {
            #expect(throws: GGUFFile.ReadError.invalid("metadata arrays nested more than 8 deep")) {
                _ = try GGUFFile(data: Self.nested(levels: levels))
            }
        }
    }

    /// A count the file cannot back ends as a truncated file, without first
    /// allocating room for it.
    @Test func anArrayLongerThanTheFileIsTruncated() {
        var out = Writer()
        out.header(tensorCount: 0, metadataCount: 1)
        out.str("k")
        out.u32(9); out.u32(0); out.u64((1 << 24) - 1)
        #expect(throws: GGUFFile.ReadError.truncated("u8")) { _ = try GGUFFile(data: out.data) }
    }
}
