import Foundation

/// A read-only view of a GGUF file: its metadata, its tensor directory, and
/// where the tensor data starts. Enough to load an mmproj; nothing here writes
/// GGUF or understands quantized blocks.
///
/// The format is llama.cpp's (`gguf.md`): magic, version, tensor count,
/// metadata count, the metadata key/values, the tensor infos, padding to
/// `general.alignment` (32 by default), then the data. Everything is
/// little-endian.
public struct GGUFFile: Sendable {
    public enum Value: Sendable, Equatable {
        case unsigned(UInt64)
        case signed(Int64)
        case float(Double)
        case bool(Bool)
        case string(String)
        case array([Value])

        public var int: Int? {
            switch self {
            case .unsigned(let v): Int(exactly: v)
            case .signed(let v): Int(exactly: v)
            default: nil
            }
        }

        public var double: Double? {
            switch self {
            case .float(let v): v
            case .unsigned(let v): Double(v)
            case .signed(let v): Double(v)
            default: nil
            }
        }

        public var string: String? {
            if case .string(let v) = self { return v }
            return nil
        }

        public var bool: Bool? {
            if case .bool(let v) = self { return v }
            return nil
        }

        public var array: [Value]? {
            if case .array(let v) = self { return v }
            return nil
        }
    }

    /// The ggml tensor types this reader can hand to a kernel as-is.
    public enum TensorType: UInt32, Sendable {
        case f32 = 0
        case f16 = 1
        case bf16 = 30

        public var bytesPerElement: Int {
            switch self {
            case .f32: 4
            case .f16, .bf16: 2
            }
        }
    }

    public struct TensorInfo: Sendable, Equatable {
        public let name: String
        /// ggml order: `dimensions[0]` is the fastest-varying (a Linear
        /// weight [out, in] is `[in, out]`).
        public let dimensions: [Int]
        /// Raw ggml type id; `type` is nil for one this reader does not load.
        public let rawType: UInt32
        /// Offset from the start of the data section.
        public let offset: Int

        public var type: TensorType? { TensorType(rawValue: rawType) }
        /// Cannot overflow in a tensor of a parsed file: `GGUFFile.init`
        /// refuses one whose dimensions multiply past `Int`.
        public var elementCount: Int { dimensions.reduce(1, *) }

        /// Where the data ends in the file, counting no bytes for a type this
        /// reader does not load. Nil if that does not fit an `Int`.
        fileprivate func end(dataOffset: Int) -> Int? {
            var bytes = type?.bytesPerElement ?? 0
            for dimension in dimensions {
                let (product, overflow) = bytes.multipliedReportingOverflow(by: dimension)
                guard !overflow else { return nil }
                bytes = product
            }
            let start = dataOffset.addingReportingOverflow(offset)
            let end = start.partialValue.addingReportingOverflow(bytes)
            return start.overflow || end.overflow ? nil : end.partialValue
        }
    }

    public enum ReadError: Error, Equatable, CustomStringConvertible {
        case notGGUF
        case unsupportedVersion(UInt32)
        case truncated(String)
        case invalid(String)

        public var description: String {
            switch self {
            case .notGGUF: "not a GGUF file"
            case .unsupportedVersion(let v): "unsupported GGUF version \(v)"
            case .truncated(let what): "GGUF file ends inside \(what)"
            case .invalid(let what): "invalid GGUF: \(what)"
            }
        }
    }

    public let metadata: [String: Value]
    public let tensors: [String: TensorInfo]
    /// Absolute file offset of the data section.
    public let dataOffset: Int
    public let fileSize: Int

    /// Parse the header of `url`. The file is memory-mapped, so a 1 GB mmproj
    /// costs only the pages the header touches.
    public init(url: URL) throws {
        let data = try Data(contentsOf: url, options: .alwaysMapped)
        try self.init(data: data)
    }

    public init(data: Data) throws {
        var reader = Reader(data: data)
        guard try reader.u32("magic") == 0x4655_4747 else { throw ReadError.notGGUF }
        let version = try reader.u32("version")
        guard version == 2 || version == 3 else { throw ReadError.unsupportedVersion(version) }
        let tensorCount = try reader.u64("tensor count")
        let metadataCount = try reader.u64("metadata count")
        // Sanity bounds so a corrupt count cannot ask for billions of entries.
        guard tensorCount < 1 << 20, metadataCount < 1 << 20 else {
            throw ReadError.invalid("implausible tensor or metadata count")
        }

        var metadata: [String: Value] = [:]
        for _ in 0..<metadataCount {
            let key = try reader.string("metadata key")
            let type = try reader.u32("metadata type")
            metadata[key] = try reader.value(type: type)
        }

        var tensors: [String: TensorInfo] = [:]
        for _ in 0..<tensorCount {
            let name = try reader.string("tensor name")
            let rank = try reader.u32("tensor rank")
            guard rank >= 1, rank <= 4 else { throw ReadError.invalid("tensor \(name) has rank \(rank)") }
            var dimensions: [Int] = []
            for _ in 0..<rank {
                guard let d = Int(exactly: try reader.u64("tensor dimension")), d > 0 else {
                    throw ReadError.invalid("tensor \(name) has an invalid dimension")
                }
                dimensions.append(d)
            }
            var elements = 1
            for dimension in dimensions {
                let (product, overflow) = elements.multipliedReportingOverflow(by: dimension)
                guard !overflow else {
                    throw ReadError.invalid("tensor \(name) has more elements than fit an integer")
                }
                elements = product
            }
            let type = try reader.u32("tensor type")
            guard let offset = Int(exactly: try reader.u64("tensor offset")) else {
                throw ReadError.invalid("tensor \(name) offset")
            }
            tensors[name] = TensorInfo(name: name, dimensions: dimensions, rawType: type, offset: offset)
        }

        let alignment = metadata["general.alignment"]?.int ?? 32
        guard alignment > 0, alignment.nonzeroBitCount == 1 else {
            throw ReadError.invalid("alignment \(alignment)")
        }
        let dataOffset = (reader.position + alignment - 1) / alignment * alignment
        for info in tensors.values {
            guard info.type != nil else { continue }
            guard let end = info.end(dataOffset: dataOffset), end <= data.count else {
                throw ReadError.truncated("tensor \(info.name)")
            }
        }
        self.metadata = metadata
        self.tensors = tensors
        self.dataOffset = dataOffset
        self.fileSize = data.count
    }

    private struct Reader {
        /// Arrays may hold arrays, and each level is one more stack frame.
        /// The same limit as the installer's reader (`GGUFParser`).
        static let maximumArrayDepth = 8

        let data: Data
        var position = 0

        init(data: Data) { self.data = data }

        mutating func bytes(_ count: Int, _ what: String) throws -> Data {
            guard count >= 0, position + count <= data.count else { throw ReadError.truncated(what) }
            let start = data.startIndex + position
            position += count
            return data[start..<(start + count)]
        }

        mutating func scalar<T: FixedWidthInteger>(_ type: T.Type, _ what: String) throws -> T {
            let raw = try bytes(MemoryLayout<T>.size, what)
            var value: T = 0
            _ = withUnsafeMutableBytes(of: &value) { raw.copyBytes(to: $0) }
            return T(littleEndian: value)
        }

        mutating func u32(_ what: String) throws -> UInt32 { try scalar(UInt32.self, what) }
        mutating func u64(_ what: String) throws -> UInt64 { try scalar(UInt64.self, what) }

        mutating func string(_ what: String) throws -> String {
            let length = try u64(what)
            guard length < 1 << 24 else { throw ReadError.invalid("\(what) length \(length)") }
            let raw = try bytes(Int(length), what)
            guard let s = String(data: raw, encoding: .utf8) else { throw ReadError.invalid("\(what) is not UTF-8") }
            return s
        }

        mutating func value(type: UInt32, depth: Int = 0) throws -> Value {
            switch type {
            case 0: return .unsigned(UInt64(try scalar(UInt8.self, "u8")))
            case 1: return .signed(Int64(try scalar(Int8.self, "i8")))
            case 2: return .unsigned(UInt64(try scalar(UInt16.self, "u16")))
            case 3: return .signed(Int64(try scalar(Int16.self, "i16")))
            case 4: return .unsigned(UInt64(try scalar(UInt32.self, "u32")))
            case 5: return .signed(Int64(try scalar(Int32.self, "i32")))
            case 6: return .float(Double(Float(bitPattern: try scalar(UInt32.self, "f32"))))
            case 7: return .bool(try scalar(UInt8.self, "bool") != 0)
            case 8: return .string(try string("string value"))
            case 9:
                guard depth < Self.maximumArrayDepth else {
                    throw ReadError.invalid("metadata arrays nested more than \(Self.maximumArrayDepth) deep")
                }
                let elementType = try u32("array type")
                let count = try u64("array count")
                guard count < 1 << 24 else { throw ReadError.invalid("array count \(count)") }
                var values: [Value] = []
                // The count is the file's claim: do not allocate for it up front.
                values.reserveCapacity(min(Int(count), 4096))
                for _ in 0..<count { values.append(try value(type: elementType, depth: depth + 1)) }
                return .array(values)
            case 10: return .unsigned(try scalar(UInt64.self, "u64"))
            case 11: return .signed(try scalar(Int64.self, "i64"))
            case 12: return .float(Double(bitPattern: try scalar(UInt64.self, "f64")))
            default: throw ReadError.invalid("metadata type \(type)")
            }
        }
    }
}
