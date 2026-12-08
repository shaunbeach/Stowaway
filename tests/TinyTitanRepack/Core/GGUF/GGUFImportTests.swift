import Foundation
import Testing
import TinyTitanFormat

@testable import TinyTitanRepackCore

@Suite struct GGUFImportTests {
    /// Every value lands within half a step of its group's grid, and the bf16
    /// scale and bias never leave a value outside 0...255.
    @Test func affineQuantizationStaysWithinHalfAStep() {
        var state: UInt64 = 0x1234
        func unit() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float(state >> 40) / Float(1 << 24) * 2 - 1
        }
        let rows = 7, columns = 256
        var values = (0..<(rows * columns)).map { _ in unit() * 0.08 }
        values[3] = 0.4          // an outlier group
        for i in 64..<128 { values[i] = 0.25 }  // a constant group
        let q = values.withUnsafeBufferPointer {
            GGUFAffineQuantizer.quantize8($0, rows: rows, columns: columns)
        }
        for g in 0..<(rows * columns / 64) {
            let scale = GGUFAffineQuantizer.float(bf16: q.scales[g])
            let bias = GGUFAffineQuantizer.float(bf16: q.biases[g])
            for i in 0..<64 {
                let index = g * 64 + i
                let back = Float(q.codes[index]) * scale + bias
                #expect(abs(back - values[index]) <= scale * 0.5001 + 1e-7,
                        "group \(g) value \(i): \(values[index]) came back as \(back)")
            }
        }
    }

    /// llama.cpp tiles value heads (GGUF head i*Hk + k is Hugging Face head
    /// k*r + i); the import undoes it on rows, on columns, and leaves the
    /// leading q/k rows of the qkv projection alone.
    @Test func untilingInvertsLlamaCppsValueHeadOrder() throws {
        let g = GGUFLinearAttentionGeometry(keyHeads: 2, valueHeads: 6, keyHeadDim: 1, valueHeadDim: 2)
        let skip = 3, headDim = 2, columns = 2
        let rows = skip + g.valueHeads * headDim
        // Hugging Face order: row value = row index.
        let hf = (0..<(rows * columns)).map { Float($0 / columns) }
        // Tile it the way the converter does.
        var tiled = hf
        for i in 0..<g.tiling {
            for k in 0..<g.keyHeads {
                for d in 0..<headDim {
                    for c in 0..<columns {
                        tiled[(skip + (i * g.keyHeads + k) * headDim + d) * columns + c] =
                            hf[(skip + (k * g.tiling + i) * headDim + d) * columns + c]
                    }
                }
            }
        }
        #expect(tiled != hf)
        var back = tiled
        try GGUFQwen35MoEMap.apply([.untileRows(headDim: headDim, skipRows: skip)], to: &back,
                                   rows: rows, columns: columns, geometry: g)
        #expect(back == hf)

        // Columns: one row whose columns are six heads of one value.
        let hfColumns = (0..<6).map { Float($0) }
        var tiledColumns = hfColumns
        for i in 0..<g.tiling { for k in 0..<g.keyHeads { tiledColumns[i * g.keyHeads + k] = hfColumns[k * g.tiling + i] } }
        try GGUFQwen35MoEMap.apply([.untileColumns(headDim: 1)], to: &tiledColumns,
                                   rows: 1, columns: 6, geometry: g)
        #expect(tiledColumns == hfColumns)
    }

    @Test func aLogIsRecoveredFromTheStoredDecay() throws {
        let aLog: [Float] = [-1.5, 0, 0.7, 2.2]
        var stored = aLog.map { -exp($0) }
        let g = GGUFLinearAttentionGeometry(keyHeads: 1, valueHeads: 4, keyHeadDim: 1, valueHeadDim: 1)
        try GGUFQwen35MoEMap.apply([.logOfNegated], to: &stored, rows: 1, columns: 4, geometry: g)
        for (a, b) in zip(stored, aLog) { #expect(abs(a - b) < 1e-6) }
        var positive: [Float] = [0.5]
        #expect(throws: GGUFImportError.self) {
            try GGUFQwen35MoEMap.apply([.logOfNegated], to: &positive, rows: 1, columns: 1, geometry: g)
        }
    }

    private func snapshot(quantization: [String: Any]) throws -> String {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("gguf-index-\(UUID().uuidString)").path
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let index = ["weight_map": ["x.weight": "model.safetensors"]]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: URL(fileURLWithPath: dir + "/model.safetensors.index.json"))
        try JSONSerialization.data(withJSONObject: ["quantization": quantization])
            .write(to: URL(fileURLWithPath: dir + "/config.json"))
        return dir
    }

    @Test func indexLoaderAcceptsGGUFExpertSchemesAtTheirBlockSize() throws {
        let stem = "language_model.model.layers.0.mlp.switch_mlp.gate_proj"
        let ok = try snapshot(quantization: [
            "bits": 4, "group_size": 64, "mode": "affine",
            stem: ["bits": 3, "group_size": 256, "mode": "gguf_q3_k"],
        ])
        let meta = try IndexLoader.load(snapshotDir: ok)
        #expect(IndexLoader.quantSpec(forTensor: stem + ".weight", meta: meta) == QuantSpec(bits: 3, mode: "gguf_q3_k"))

        for bad in [["bits": 3, "group_size": 64, "mode": "gguf_q3_k"],
                    ["bits": 1, "group_size": 256, "mode": "gguf_tq1_0"]] as [[String: Any]] {
            let dir = try snapshot(quantization: ["bits": 4, "group_size": 64, stem: bad])
            #expect(throws: RepackError.self) { try IndexLoader.load(snapshotDir: dir) }
        }
    }
}

/// A GGUF import packs each layer at its own stride; the layout's
/// `expertStride` is the widest layer's.
@Suite struct PerLayerStrideTests {
    private func layout(strides: [UInt64?], widest: UInt64) -> GTurboPackedExpertsLayoutV1 {
        let layers = strides.enumerated().map { index, override -> GTurboLayerV1 in
            let stride = override ?? widest
            let experts = (0..<2).map { e in
                GTurboExpertV1(expert: e, physicalRank: e, offset: UInt64(e) * stride, size: stride,
                               tensors: ["gate": GTurboSubTensorV1(offset: 0, size: 16, dtype: "U32",
                                                                  shape: [4, 256], bits: nil)])
            }
            return GTurboLayerV1(layer: index, file: "layer_\(index).bin", experts: experts,
                                 expertStride: override)
        }
        return GTurboPackedExpertsLayoutV1(expertStride: widest, numLayers: strides.count,
                                           expertsPerLayer: 2, layers: layers)
    }

    @Test func aNarrowerLayerValidatesAtItsOwnStride() throws {
        let page = GTurboFormatV1.alignmentBytes
        let ok = layout(strides: [nil, 2 * page], widest: 3 * page)
        try GTurboV1StructuralValidator.validate(ok)
        try GTurboV1StructuralValidator.crossValidate(
            manifestNumLayers: 2, manifestExpertsPerLayer: 2, manifestExpertStride: 3 * page,
            manifestFileSizes: ["packed_experts/layer_0.bin": 6 * page, "packed_experts/layer_1.bin": 4 * page],
            layout: ok)
        #expect(throws: TinyTitanFormatError.self) {
            try GTurboV1StructuralValidator.crossValidate(
                manifestNumLayers: 2, manifestExpertsPerLayer: 2, manifestExpertStride: 3 * page,
                manifestFileSizes: ["packed_experts/layer_0.bin": 6 * page, "packed_experts/layer_1.bin": 6 * page],
                layout: ok)
        }
        for bad in [layout(strides: [nil, 4 * page], widest: 3 * page),
                    layout(strides: [nil, page + 16], widest: 3 * page)] {
            #expect(throws: TinyTitanFormatError.self) { try GTurboV1StructuralValidator.validate(bad) }
        }
    }
}
