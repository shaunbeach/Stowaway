import Foundation
import Testing

@testable import TinyTitan
@testable import TinyTitanFormat

/// Opt-in: reads real GGUF files end to end. `TINYTITAN_GGUF_FILES` is a
/// colon-separated list of paths; each file's directory must parse, every
/// tensor must lie inside the file, and the first block of one tensor of every
/// decodable type must decode to finite values.
@Suite struct GGUFRealFileTests {
    @Test func realFilesParseAndDecode() throws {
        guard let list = ProcessInfo.processInfo.environment["TINYTITAN_GGUF_FILES"] else { return }
        for path in list.split(separator: ":").map(String.init) {
            let url = URL(fileURLWithPath: path)
            let shard = try GGUFReader.read(shardAt: url)
            var byType: [GGUFType: GGUFTensor] = [:]
            for tensor in shard.tensors where byType[tensor.type] == nil { byType[tensor.type] = tensor }
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            var decoded: [String] = []
            for (type, tensor) in byType.sorted(by: { $0.key.rawValue < $1.key.rawValue }) {
                let blockBytes = Int(type.blockBytes)
                try handle.seek(toOffset: shard.dataOffset + tensor.offset)
                let bytes = [UInt8](try #require(try handle.read(upToCount: blockBytes)))
                guard let values = try? GGUFDequant.decode(type: type, bytes: bytes) else { continue }
                let finite = values.allSatisfy { $0.isFinite }
                #expect(finite, "\(path) \(tensor.name)")
                decoded.append(type.name)
            }
            print("GGUF \(url.lastPathComponent): arch=\(shard.metadata["general.architecture"]?.string ?? "?") "
                  + "tensors=\(shard.tensors.count) types=\(byType.keys.map(\.name).sorted()) "
                  + "decoded=\(decoded)")
            #expect(!shard.tensors.isEmpty)
        }
    }
}
