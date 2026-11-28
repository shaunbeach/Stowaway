import Foundation
import Synchronization
import TinyTitanFormat

/// Turns a GGUF of an architecture Stowaway runs into a local snapshot the
/// installer imports (`--input-snapshot`): routed experts keep the GGUF's
/// blocks byte for byte, declared per tensor as `gguf_<format>` in
/// `config.json`; every other matrix is requantized to 8-bit group-64 affine
/// (near-lossless) and the vectors are stored as bf16. The tokenizer and
/// `config.json` come from the original model's repository (`configDir`).
///
/// docs/gguf-import-plan.md has the route and why it was chosen.
public enum GGUFSnapshotConverter {
    public struct Result: Sendable {
        public let tensorCount: Int
        public let expertLayers: [Int: String]
        public let skippedTensors: [String]
    }

    /// Nominal bits a format is named for, recorded in the manifest.
    static func nominalBits(_ format: GGUFExpertBlockFormat) -> Int {
        switch format {
        case .q3K: 3
        case .q4K: 4
        case .q5K: 5
        case .q6K: 6
        case .q8_0: 8
        }
    }

    public static func convert(gguf: String, configDir: String, stagingDir: String,
                               log: (String) -> Void = { print($0) }) throws -> Result {
        let model = try GGUFModelReader.read(modelAt: URL(fileURLWithPath: gguf))
        let configPath = (configDir as NSString).appendingPathComponent("config.json")
        let configData = try Data(contentsOf: URL(fileURLWithPath: configPath))
        guard var config = try JSONSerialization.jsonObject(with: configData) as? [String: Any] else {
            throw RepackError.configJsonInvalid(path: configPath, detail: "not a JSON object")
        }
        let text = (config["text_config"] as? [String: Any]) ?? config
        guard let numLayers = text["num_hidden_layers"] as? Int else {
            throw RepackError.configJsonInvalid(path: configPath, detail: "missing num_hidden_layers")
        }
        try crossCheck(model: model, text: text, numLayers: numLayers)
        let geometry = try GGUFQwen35MoEMap.geometry(model)
        let (tensors, skipped) = try GGUFQwen35MoEMap.plan(model: model, numLayers: numLayers)
        try FileManager.default.createDirectory(atPath: stagingDir, withIntermediateDirectories: true)

        var weightMap: [String: String] = [:]
        let groups = Dictionary(grouping: tensors) { $0.layer ?? -1 }
        for key in groups.keys.sorted() {
            let shard = key < 0 ? "model-global.safetensors" : String(format: "model-layer%02d.safetensors", key)
            try writeShard(groups[key]!, path: (stagingDir as NSString).appendingPathComponent(shard),
                           model: model, geometry: geometry)
            for entry in shardEntries(groups[key]!) { weightMap[entry.name] = shard }
            log("[gguf] wrote \(shard)")
        }
        var expertLayers: [Int: String] = [:]
        config["quantization"] = quantization(tensors, expertLayers: &expertLayers)
        config.removeValue(forKey: "quantization_config")
        try writeJSON(config, to: (stagingDir as NSString).appendingPathComponent("config.json"))
        try writeJSON(["metadata": ["format": "pt", "source": "gguf"], "weight_map": weightMap],
                      to: (stagingDir as NSString).appendingPathComponent("model.safetensors.index.json"))
        try copySidecars(from: configDir, to: stagingDir)
        return Result(tensorCount: tensors.count, expertLayers: expertLayers, skippedTensors: skipped)
    }

    /// The GGUF's own metadata against the original config, so a GGUF of a
    /// different model or variant is refused before anything is written.
    static func crossCheck(model: GGUFModel, text: [String: Any], numLayers: Int) throws {
        let pairs: [(String, String)] = [
            ("embedding_length", "hidden_size"), ("expert_count", "num_experts"),
            ("expert_used_count", "num_experts_per_tok"),
            ("expert_feed_forward_length", "moe_intermediate_size"),
            ("attention.head_count", "num_attention_heads"),
            ("attention.head_count_kv", "num_key_value_heads"),
            ("attention.key_length", "head_dim"),
            ("ssm.group_count", "linear_num_key_heads"),
            ("ssm.time_step_rank", "linear_num_value_heads"),
            ("ssm.state_size", "linear_key_head_dim"),
        ]
        for (key, configKey) in pairs {
            guard let value = model.architectureValue(key)?.integer else {
                throw GGUFImportError.metadata("missing \(key)")
            }
            guard let expected = text[configKey] as? Int, Int(value) == expected else {
                throw GGUFImportError.mismatch("\(key) is \(value), config \(configKey) is \(text[configKey] ?? "absent")")
            }
        }
        let blocks = Int(model.architectureValue("block_count")?.integer ?? 0)
        let mtp = Int(model.architectureValue("nextn_predict_layers")?.integer ?? 0)
        guard blocks - mtp == numLayers else {
            throw GGUFImportError.mismatch("\(blocks) blocks (\(mtp) MTP), config has \(numLayers) layers")
        }
        if let vocab = text["vocab_size"] as? Int,
           let embed = model.tensor(named: "token_embd.weight")?.tensor,
           embed.dimensions.count == 2, Int(embed.dimensions[1]) != vocab {
            throw GGUFImportError.mismatch("token_embd has \(embed.dimensions[1]) rows, vocab_size is \(vocab)")
        }
    }

    struct ShardEntry {
        let name: String
        let dtype: String
        let shape: [Int]
        let bytes: Int
    }

    static func shardEntries(_ tensors: [GGUFImportTensor]) -> [ShardEntry] {
        var entries: [ShardEntry] = []
        for tensor in tensors {
            switch tensor.kind {
            case .affine8(let rows, let columns):
                let stem = String(tensor.name.dropLast(".weight".count))
                let groups = columns / GGUFAffineQuantizer.groupSize
                entries.append(ShardEntry(name: tensor.name, dtype: "U32", shape: [rows, columns / 4],
                                          bytes: rows * columns))
                entries.append(ShardEntry(name: stem + ".scales", dtype: "BF16", shape: [rows, groups],
                                          bytes: rows * groups * 2))
                entries.append(ShardEntry(name: stem + ".biases", dtype: "BF16", shape: [rows, groups],
                                          bytes: rows * groups * 2))
            case .bf16(let shape):
                entries.append(ShardEntry(name: tensor.name, dtype: "BF16", shape: shape,
                                          bytes: shape.reduce(1, *) * 2))
            case .experts(let format, let rows, let columns, let experts):
                // [experts, rows, row bytes / 4]: the installer reads routed
                // matrices as rank-3 U32. Every row width these formats take
                // here is a multiple of four bytes (checked in `plan`).
                let rowBytes = format.rowBytes(columns: columns)!
                entries.append(ShardEntry(name: tensor.name, dtype: "U32", shape: [experts, rows, rowBytes / 4],
                                          bytes: experts * rows * rowBytes))
            }
        }
        return entries
    }

    static func writeShard(_ tensors: [GGUFImportTensor], path: String, model: GGUFModel,
                           geometry: GGUFLinearAttentionGeometry) throws {
        let entries = shardEntries(tensors)
        let writer = try GGUFSafetensorsWriter(
            path: path, entries: entries.map {
                GGUFSafetensorsWriter.Entry(name: $0.name, dtype: $0.dtype, shape: $0.shape, bytes: $0.bytes)
            })
        let reader = try GGUFTensorReader(model: model)
        for tensor in tensors {
            try autoreleasepool {
                try writeTensor(tensor, model: model, reader: reader, writer: writer, geometry: geometry)
            }
        }
        try writer.finish()
    }

    static func writeTensor(_ tensor: GGUFImportTensor, model: GGUFModel, reader: GGUFTensorReader,
                            writer: GGUFSafetensorsWriter, geometry: GGUFLinearAttentionGeometry) throws {
        let source = model.tensors[tensor.source]!.tensor
        switch tensor.kind {
        case .experts(let format, let rows, let columns, let experts):
            guard source.byteCount == UInt64(experts * rows * format.rowBytes(columns: columns)!) else {
                throw GGUFImportError.mismatch("\(tensor.source) holds \(source.byteCount) bytes")
            }
            try reader.copyRaw(tensor.source) { try writer.write($0, for: tensor.name) }
        case .affine8(let rows, let columns):
            try writeAffine(tensor, rows: rows, columns: columns, reader: reader,
                            writer: writer, geometry: geometry)
        case .bf16(let shape):
            let rows = source.dimensions.count > 1 ? Int(source.dimensions[1]) : 1
            var values = try reader.decode(tensor.source, rows: 0..<rows)
            try GGUFQwen35MoEMap.apply(tensor.transforms, to: &values, rows: rows,
                                       columns: Int(source.dimensions[0]), geometry: geometry)
            guard values.count == shape.reduce(1, *) else {
                throw GGUFImportError.mismatch(
                    "\(tensor.source) has \(values.count) values, \(tensor.name) wants \(shape)")
            }
            let bits = values.map { GGUFAffineQuantizer.bf16Bits($0) }
            try writer.write(bits.withUnsafeBytes { Data($0) }, for: tensor.name)
        }
    }

    /// A matrix in row chunks when it needs no reordering (the 248,320-row
    /// embedding would be 2 GB of floats at once), whole otherwise.
    static func writeAffine(_ tensor: GGUFImportTensor, rows: Int, columns: Int,
                            reader: GGUFTensorReader, writer: GGUFSafetensorsWriter,
                            geometry: GGUFLinearAttentionGeometry) throws {
        let stem = String(tensor.name.dropLast(".weight".count))
        let chunkRows = tensor.transforms.isEmpty ? max(1, (1 << 23) / columns) : rows
        var scales: [UInt16] = []
        var biases: [UInt16] = []
        var start = 0
        while start < rows {
            let end = min(rows, start + chunkRows)
            try autoreleasepool {
                var values = try reader.decode(tensor.source, rows: start..<end)
                try GGUFQwen35MoEMap.apply(tensor.transforms, to: &values, rows: end - start,
                                           columns: columns, geometry: geometry)
                let q = values.withUnsafeBufferPointer {
                    GGUFAffineQuantizer.quantize8($0, rows: end - start, columns: columns)
                }
                try writer.write(q.codes.withUnsafeBytes { Data($0) }, for: tensor.name)
                scales += q.scales
                biases += q.biases
            }
            start = end
        }
        try writer.write(scales.withUnsafeBytes { Data($0) }, for: stem + ".scales")
        try writer.write(biases.withUnsafeBytes { Data($0) }, for: stem + ".biases")
    }

    /// MLX's quantization table: base 4 bits (the routed-expert slot), every
    /// affine matrix overridden to 8, and each expert matrix declared in its
    /// GGUF format.
    static func quantization(_ tensors: [GGUFImportTensor],
                             expertLayers: inout [Int: String]) -> [String: Any] {
        var table: [String: Any] = ["group_size": 64, "bits": 4, "mode": "affine"]
        for tensor in tensors {
            let stem = String(tensor.name.dropLast(".weight".count))
            switch tensor.kind {
            case .affine8:
                table[stem] = ["group_size": 64, "bits": 8]
            case .experts(let format, _, _, _):
                table[stem] = ["group_size": format.blockValues, "bits": nominalBits(format),
                               "mode": format.scheme]
                if let layer = tensor.layer {
                    let role = tensor.name.contains("down_proj") ? "down" : "gate/up"
                    let note = "\(role) \(format.kernelSuffix)"
                    expertLayers[layer] = expertLayers[layer].map { $0.contains(note) ? $0 : $0 + ", " + note } ?? note
                }
            case .bf16:
                continue
            }
        }
        return table
    }

    static func writeJSON(_ object: Any, to path: String) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: URL(fileURLWithPath: path), options: .atomic)
    }

    /// Tokenizer files and the chat template; the weights of the original
    /// repository, if any are there, are not copied.
    static func copySidecars(from configDir: String, to stagingDir: String) throws {
        let names = try FileManager.default.contentsOfDirectory(atPath: configDir)
        for name in names where name != "config.json"
            && !name.hasSuffix(".safetensors") && !name.hasSuffix(".safetensors.index.json")
            && !name.hasSuffix(".gguf") && !name.hasPrefix(".")
            && (name.hasSuffix(".json") || name.hasSuffix(".jinja") || name.hasSuffix(".txt")
                || name.hasSuffix(".model")) {
            let destination = (stagingDir as NSString).appendingPathComponent(name)
            try? FileManager.default.removeItem(atPath: destination)
            try FileManager.default.copyItem(atPath: (configDir as NSString).appendingPathComponent(name),
                                             toPath: destination)
        }
    }
}

/// Reads tensor bytes out of a GGUF set and decodes them on the CPU.
final class GGUFTensorReader {
    private let model: GGUFModel
    private let handles: [FileHandle]

    init(model: GGUFModel) throws {
        self.model = model
        self.handles = try model.shards.map { try FileHandle(forReadingFrom: $0.url) }
    }

    deinit { for handle in handles { try? handle.close() } }

    private func location(_ name: String) -> (FileHandle, UInt64, GGUFTensor) {
        let location = model.tensors[name]!
        let shard = model.shards[location.shardIndex]
        return (handles[location.shardIndex], shard.dataOffset + location.tensor.offset, location.tensor)
    }

    /// Streams a tensor's raw bytes in 64 MiB pieces.
    func copyRaw(_ name: String, into sink: (Data) throws -> Void) throws {
        let (handle, offset, tensor) = location(name)
        var done: UInt64 = 0
        while done < tensor.byteCount {
            let count = Int(min(64 << 20, tensor.byteCount - done))
            // FileHandle's reads are autoreleased; without a pool per piece a
            // command-line run keeps every piece of every expert tensor alive
            // until it exits (16.9 GB footprint for a 17 GB GGUF).
            try autoreleasepool {
                try handle.seek(toOffset: offset + done)
                guard let data = try handle.read(upToCount: count), data.count == count else {
                    throw GGUFImportError.mismatch("\(name): short read at \(done)")
                }
                try sink(data)
            }
            done += UInt64(count)
        }
    }

    /// Decodes rows `rows` of a matrix (or the whole of a vector) to floats.
    func decode(_ name: String, rows: Range<Int>) throws -> [Float] {
        let (handle, offset, tensor) = location(name)
        let columns = Int(tensor.dimensions[0])
        let rowBytes = Int(tensor.type.blockBytes) * columns / Int(tensor.type.blockSize)
        try handle.seek(toOffset: offset + UInt64(rows.lowerBound * rowBytes))
        let count = rows.count * rowBytes
        guard let data = try handle.read(upToCount: count), data.count == count else {
            throw GGUFImportError.mismatch("\(name): short read")
        }
        // Split across cores by rows; every row is whole blocks.
        let pieces = max(1, min(rows.count, ProcessInfo.processInfo.activeProcessorCount * 2))
        let rowsPerPiece = (rows.count + pieces - 1) / pieces
        var out = [Float](repeating: 0, count: rows.count * columns)
        let failure = Mutex<(any Error)?>(nil)
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            try out.withUnsafeMutableBufferPointer { dst in
                let dstBase = dst.baseAddress!
                DispatchQueue.concurrentPerform(iterations: pieces) { piece in
                    let first = piece * rowsPerPiece
                    let last = min(rows.count, first + rowsPerPiece)
                    guard first < last else { return }
                    do {
                        let slice = UnsafeRawBufferPointer(rebasing: raw[(first * rowBytes)..<(last * rowBytes)])
                        let values = try GGUFDequant.decode(type: tensor.type, bytes: slice)
                        values.withUnsafeBufferPointer {
                            (dstBase + first * columns).update(from: $0.baseAddress!, count: values.count)
                        }
                    } catch {
                        failure.withLock { $0 = error }
                    }
                }
                if let error = failure.withLock({ $0 }) { throw error }
            }
        }
        return out
    }
}
