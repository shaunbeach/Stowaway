import Metal
import Testing
import TinyTitanFormat
import TinyTitanValidationSupport

@testable import TinyTitan

extension PrefillGroupedRoutedMoETests {
  /// GGUF-block experts on the simdgroup-matrix prefill kernels (function
  /// constant 122), against a CPU reference built from the CPU decoders
  /// (which match ggml bit for bit). Q3_K gate/up with Q4_K down, the pair a
  /// Q3_K_M file mixes; same skewed routing as the NVFP4 test.
  @Test(arguments: [
    GGUFExpertFormats(gateUp: .q3K, down: .q4K),
    GGUFExpertFormats(gateUp: .q6K, down: .q8_0),
    GGUFExpertFormats(gateUp: .iq3XXS, down: .iq4XS),
    GGUFExpertFormats(gateUp: .iq2S, down: .iq4NL),
    GGUFExpertFormats(gateUp: .iq1S, down: .q2_0),
    GGUFExpertFormats(gateUp: .iq1M, down: .iq3S),
  ])
  func sgmmGGUFMatchesReference(formats: GGUFExpertFormats) throws {
    let d = 512
    let f = 256
    let rows = 150
    let topK = 4
    let numExperts = 16
    var rng = SeedTree(0x6A11).key("routed-sgmm-gguf-\(formats.gateUp.rawValue)")
    var pairs: [PrefillTokenExpertPair] = []
    for token in 0..<rows {
      var chosen = Set<Int>()
      while chosen.count < topK {
        let e = rng.uniform(0, 1) < 0.6 ? Int(rng.uniform(0, 3.999)) : Int(rng.uniform(0, 15.999))
        chosen.insert(e)
      }
      for (rank, e) in chosen.sorted().enumerated() {
        pairs.append(Self.pair(token: UInt32(token), expert: UInt32(e), rank: UInt32(rank)))
      }
    }
    let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
      pairs, queryCount: rows, topK: topK, numExperts: numExperts, tileExpertCount: 16)

    let gateBytes = f * formats.gateUp.rowBytes(columns: d)!
    let downBytes = d * formats.down.rowBytes(columns: f)!
    let upOff = (gateBytes + 15) / 16 * 16
    let downOff = upOff + (gateBytes + 15) / 16 * 16
    let stride = (downOff + downBytes + 15) / 16 * 16
    let offsets = MoEExpertOffsets(gateWOff: 0, gateSOff: 0, gateBOff: 0,
                                   upWOff: UInt32(upOff), upSOff: 0, upBOff: 0,
                                   downWOff: UInt32(downOff), downSOff: 0, downBOff: 0)
    var kernelRng = GGUFExpertKernelTests.Rng(state: 0x51 + UInt64(formats.down.rawValue))
    var bytes = [UInt8](repeating: 0, count: numExperts * stride)
    var gate: [[Float]] = [], up: [[Float]] = [], down: [[Float]] = []
    for expert in 0..<numExperts {
      let base = expert * stride
      let g = GGUFExpertKernelTests.randomRows(formats.gateUp, rows: f, columns: d, rng: &kernelRng)
      let u = GGUFExpertKernelTests.randomRows(formats.gateUp, rows: f, columns: d, rng: &kernelRng)
      let dn = GGUFExpertKernelTests.randomRows(formats.down, rows: d, columns: f, rng: &kernelRng)
      bytes.replaceSubrange(base..<(base + g.count), with: g)
      bytes.replaceSubrange((base + upOff)..<(base + upOff + u.count), with: u)
      bytes.replaceSubrange((base + downOff)..<(base + downOff + dn.count), with: dn)
      gate.append(try GGUFExpertKernelTests.decodeCPU(formats.gateUp, g[...]))
      up.append(try GGUFExpertKernelTests.decodeCPU(formats.gateUp, u[...]))
      down.append(try GGUFExpertKernelTests.decodeCPU(formats.down, dn[...]))
    }
    let pool = SyntheticExpertPool(bytes: bytes, offsets: offsets, stride: stride, weightBits: 4)

    let hidden = (0..<(rows * d)).map { _ in Float16(rng.uniform(-1, 1)) }
    var expected = [Float](repeating: 0, count: rows * topK * d)
    for pair in routes.sortedPairs {
      let e = Int(pair.expert)
      let x = (0..<d).map { Double(hidden[Int(pair.token) * d + $0]) }
      var act = [Double](repeating: 0, count: f)
      for row in 0..<f {
        var g = 0.0, u = 0.0
        for c in 0..<d {
          g += Double(gate[e][row * d + c]) * x[c]
          u += Double(up[e][row * d + c]) * x[c]
        }
        act[row] = Double(Float16(MoeRef.geluTanh([Float(g)])[0] * Float(u)))
      }
      let outBase = (Int(pair.token) * topK + Int(pair.rank)) * d
      for row in 0..<d {
        var v = 0.0
        for c in 0..<f { v += Double(down[e][row * f + c]) * act[c] }
        expected[outBase + row] = Float(v)
      }
    }

    let ctx = try MetalContext()
    let grouped = try PrefillGroupedRoutedMoE(context: ctx, weightBits: 4)
    let expertIDs = Array(0..<numExperts)
    let binding = try PrefillStreamedTileBinding(
      expertIDs: expertIDs,
      views: Self.streamedViewsWithNonzeroOffsets(device: ctx.device, pool: pool, expertIDs: expertIDs))
    let params = PrefillGroupedRoutedMoEStreamedParams(
      pairStart: 0, pairCount: UInt32(routes.sortedPairs.count), d: UInt32(d),
      routedIntermediate: UInt32(f), topK: UInt32(topK), hiddenStrideElements: UInt32(d),
      binding: binding, offsets: offsets)
    guard let hiddenBuffer = Fp16Buffer.make(ctx.device, halves: hidden),
      let pairBuffer = ctx.device.makeBuffer(
        bytes: routes.sortedPairs,
        length: routes.sortedPairs.count * MemoryLayout<PrefillTokenExpertPair>.stride,
        options: .storageModeShared),
      let out = Fp16Buffer.make(ctx.device, halves: [Float16](repeating: -77, count: rows * topK * d)),
      let cb = ctx.queue.makeCommandBuffer()
    else { throw PrefillGroupedRoutedMoEError.allocationFailed("test") }
    let argumentBuffer = try grouped.makeStreamedArgumentBuffer(device: ctx.device, binding: binding)
    let used = try grouped.encodeStreamedSgmm(
      commandBuffer: cb, hidden: hiddenBuffer, sortedPairs: pairBuffer,
      hostPairs: routes.sortedPairs, routePartials: out,
      argumentBuffer: argumentBuffer, binding: binding, params: params, gguf: formats)
    #expect(used)
    cb.commit()
    cb.waitUntilCompleted()
    if let error = cb.error { throw error }
    let got = Fp16Buffer.readHalf(out, count: rows * topK * d).map { Float($0) }
    #expect(!got.contains(-77), "some route partial was never written")
    let rel = RelError.compute(actual: got, reference: expected)
    #expect(rel <= 5e-3, "gguf \(formats) sgmm rel=\(rel)")
    print("[gguf-sgmm] \(formats) rel \(rel)")
  }
}
