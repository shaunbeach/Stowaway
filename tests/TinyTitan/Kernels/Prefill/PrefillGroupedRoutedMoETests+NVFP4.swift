import Metal
import Testing
import TinyTitanValidationSupport

@testable import TinyTitan

extension PrefillGroupedRoutedMoETests {
  /// NVFP4 experts on the simdgroup-matrix prefill kernels (function constant
  /// 121), against a CPU reference decoding the same bytes as
  /// tools/prepare_inkling2.py's dequant_nvfp4. Same skewed routing as the
  /// affine test, so runs exceed 64 rows and split.
  @Test func sgmmNVFP4MatchesReference() throws {
    let d = 256
    let f = 128
    let rows = 150
    let topK = 4
    let numExperts = 16
    var rng = SeedTree(0x5C3B).key("routed-sgmm-nvfp4")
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

    // One NVFP4 expert: gate, up (f x d), down (d x f): codes then E4M3
    // block scales, then the three fp32 matrix scales.
    let gateS = f * d / 2, upW = gateS + f * d / 16, upS = upW + f * d / 2
    let downW = upS + f * d / 16, downS = downW + d * f / 2, gateG = downS + d * f / 16
    let stride = gateG + 16
    let offsets = MoEExpertOffsets(gateWOff: 0, gateSOff: UInt32(gateS), gateBOff: UInt32(gateG),
                                   upWOff: UInt32(upW), upSOff: UInt32(upS), upBOff: UInt32(gateG + 4),
                                   downWOff: UInt32(downW), downSOff: UInt32(downS), downBOff: UInt32(gateG + 8))
    var bytes = [UInt8](repeating: 0, count: numExperts * stride)
    for expert in 0..<numExperts {
      let base = expert * stride
      for i in 0..<gateG { bytes[base + i] = UInt8(rng.uniform(0, 255.999)) }
      for region in [(gateS, f * d / 16), (upS, f * d / 16), (downS, d * f / 16)] {
        for i in 0..<region.1 {
          let e = UInt8(5 + Int(rng.uniform(0, 3.999))), m = UInt8(rng.uniform(0, 7.999))
          bytes[base + region.0 + i] = (e << 3) | m
        }
      }
      for g in 0..<3 {
        var v = Float(rng.uniform(0.01, 0.03))
        withUnsafeBytes(of: &v) { for i in 0..<4 { bytes[base + gateG + 4 * g + i] = $0[i] } }
      }
    }
    let pool = SyntheticExpertPool(bytes: bytes, offsets: offsets, stride: stride, weightBits: 4)

    func weight(_ base: Int, w: Int, s: Int, g: Int, cols: Int, row: Int, col: Int) -> Double {
      let byte = bytes[base + w + row * cols / 2 + col / 2]
      let nibble = col % 2 == 0 ? byte & 0xF : byte >> 4
      let scale = bytes[base + s + row * cols / 16 + col / 16]
      let global = bytes[(base + g)..<(base + g + 4)].withUnsafeBytes { Double($0.loadUnaligned(as: Float.self)) }
      return NVFP4ExpertKernelTests.e2m1(nibble) * NVFP4ExpertKernelTests.e4m3(scale) * global
    }
    let hidden = (0..<(rows * d)).map { _ in Float16(rng.uniform(-1, 1)) }
    var expected = [Float](repeating: 0, count: rows * topK * d)
    for pair in routes.sortedPairs {
      let base = Int(pair.expert) * stride
      let x = (0..<d).map { Double(hidden[Int(pair.token) * d + $0]) }
      var act = [Double](repeating: 0, count: f)
      for row in 0..<f {
        var g = 0.0, u = 0.0
        for c in 0..<d {
          g += weight(base, w: 0, s: gateS, g: gateG, cols: d, row: row, col: c) * x[c]
          u += weight(base, w: upW, s: upS, g: gateG + 4, cols: d, row: row, col: c) * x[c]
        }
        act[row] = Double(Float16(MoeRef.geluTanh([Float(g)])[0] * Float(u)))
      }
      let outBase = (Int(pair.token) * topK + Int(pair.rank)) * d
      for row in 0..<d {
        var v = 0.0
        for c in 0..<f { v += weight(base, w: downW, s: downS, g: gateG + 8, cols: f, row: row, col: c) * act[c] }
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
      argumentBuffer: argumentBuffer, binding: binding, params: params, nvfp4: true)
    #expect(used)
    cb.commit()
    cb.waitUntilCompleted()
    if let error = cb.error { throw error }
    let got = Fp16Buffer.readHalf(out, count: rows * topK * d).map { Float($0) }
    #expect(!got.contains(-77), "some route partial was never written")
    let rel = RelError.compute(actual: got, reference: expected)
    #expect(rel <= 5e-3, "nvfp4 sgmm rel=\(rel)")
  }
}
