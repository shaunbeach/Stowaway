import Foundation

/// Writes one safetensors file whose tensor list and sizes are known up front:
/// the header is written first, then each tensor's bytes in declaration order,
/// and the writer refuses a tensor whose byte count differs from what it
/// declared.
final class GGUFSafetensorsWriter {
    struct Entry {
        let name: String
        let dtype: String
        let shape: [Int]
        let bytes: Int
    }

    private let handle: FileHandle
    private let path: String
    private let entries: [Entry]
    private var next = 0
    private var writtenInCurrent = 0

    init(path: String, entries: [Entry]) throws {
        self.path = path
        self.entries = entries
        var header: [String: Any] = [:]
        var offset = 0
        for entry in entries {
            header[entry.name] = ["dtype": entry.dtype, "shape": entry.shape,
                                  "data_offsets": [offset, offset + entry.bytes]]
            offset += entry.bytes
        }
        var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        // Pad the header with spaces to 8 bytes, as the format recommends.
        while json.count % 8 != 0 { json.append(0x20) }
        FileManager.default.createFile(atPath: path, contents: nil)
        guard let handle = FileHandle(forWritingAtPath: path) else {
            throw RepackError.configurationInvalid(detail: "cannot create \(path)")
        }
        self.handle = handle
        var length = UInt64(json.count).littleEndian
        try handle.write(contentsOf: Data(bytes: &length, count: 8))
        try handle.write(contentsOf: json)
    }

    /// Appends bytes of the current tensor; a tensor may arrive in pieces.
    func write(_ data: Data, for name: String) throws {
        guard next < entries.count, entries[next].name == name else {
            throw RepackError.configurationInvalid(
                detail: "\(path): \(name) written out of declaration order")
        }
        guard writtenInCurrent + data.count <= entries[next].bytes else {
            throw RepackError.configurationInvalid(
                detail: "\(path): \(name) is larger than declared (\(entries[next].bytes) bytes)")
        }
        try handle.write(contentsOf: data)
        writtenInCurrent += data.count
        if writtenInCurrent == entries[next].bytes {
            next += 1
            writtenInCurrent = 0
        }
    }

    func finish() throws {
        guard next == entries.count else {
            throw RepackError.configurationInvalid(
                detail: "\(path): \(entries.count - next) tensor(s) not written")
        }
        try handle.synchronize()
        try handle.close()
    }
}
