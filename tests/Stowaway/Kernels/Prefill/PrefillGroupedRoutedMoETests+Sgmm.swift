import Metal
import Testing
import StowawayValidationSupport

@testable import Stowaway

extension PrefillGroupedRoutedMoETests {
  @Test func sgmmKernelsCompile() throws {
    let ctx = try MetalContext()
    _ = try ctx.pipeline("prefill_routed_moe_sgmm_phase1")
    _ = try ctx.pipeline("prefill_routed_moe_sgmm_down")
  }

  /// Many tokens over a few experts, so runs exceed 64 rows and split, plus
  /// partial runs; compared with the CPU reference and the batched kernels.
  @Test(arguments: [4, 8])
  func sgmmMatchesReferenceAndBatchedKernels(weightBits: Int) throws {
    let d = 256
    let f = 128
    let rows = 150
    let topK = 4
    let numExperts = 16
    var rng = SeedTree(0x5C3A).key("routed-sgmm-\(weightBits)")
    var pairs: [PrefillTokenExpertPair] = []
    for token in 0..<rows {
      var chosen = Set<Int>()
      while chosen.count < topK {
        // Skewed so experts 0-3 get far more than 64 rows.
        let e = rng.uniform(0, 1) < 0.6 ? Int(rng.uniform(0, 3.999)) : Int(rng.uniform(0, 15.999))
        chosen.insert(e)
      }
      for (rank, e) in chosen.sorted().enumerated() {
        pairs.append(Self.pair(token: UInt32(token), expert: UInt32(e), rank: UInt32(rank)))
      }
    }
    let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
      pairs, queryCount: rows, topK: topK, numExperts: numExperts, tileExpertCount: 16)
    let pool = Self.makeSyntheticExpertPool(numExperts: numExperts, d: d, f: f,
                                            weightBits: weightBits)
    let hidden = (0..<(rows * d)).map { _ in Float16(rng.uniform(-1, 1)) }
    let expected = Self.cpuSyntheticRoutePartials(
      routes: routes, hidden: hidden, hiddenStride: d, pool: pool, topK: topK, d: d, f: f)

    let ctx = try MetalContext()
    let grouped = try PrefillGroupedRoutedMoE(context: ctx, weightBits: weightBits)
    let expertIDs = Array(0..<numExperts)
    let binding = try PrefillStreamedTileBinding(
      expertIDs: expertIDs,
      views: Self.streamedViewsWithNonzeroOffsets(device: ctx.device, pool: pool,
                                                  expertIDs: expertIDs))
    let params = PrefillGroupedRoutedMoEStreamedParams(
      pairStart: 0, pairCount: UInt32(routes.sortedPairs.count), d: UInt32(d),
      routedIntermediate: UInt32(f), topK: UInt32(topK), hiddenStrideElements: UInt32(d),
      binding: binding, offsets: pool.offsets)
    let entries = PrefillGroupedRoutedMoE.sgmmEntries(
      pairs: routes.sortedPairs, pairStart: 0, pairCount: routes.sortedPairs.count,
      binding: binding)
    #expect(entries.contains { $0.rows == 64 } && entries.contains { $0.rows < 64 }
            && entries.contains { $0.rows <= 56 })
    #expect(entries.reduce(0) { $0 + Int($1.rows) } == routes.sortedPairs.count)

    func run(sgmm: Bool) throws -> [Float16] {
      grouped.sgmmEnabled = sgmm
      guard let hiddenBuffer = Fp16Buffer.make(ctx.device, halves: hidden),
        let pairBuffer = ctx.device.makeBuffer(
          bytes: routes.sortedPairs,
          length: routes.sortedPairs.count * MemoryLayout<PrefillTokenExpertPair>.stride,
          options: .storageModeShared),
        let out = Fp16Buffer.make(ctx.device,
                                  halves: [Float16](repeating: -77, count: rows * topK * d)),
        let actScratch = ctx.device.makeBuffer(length: 3 * 32 * f * 2, options: .storageModePrivate),
        let downScratch = ctx.device.makeBuffer(length: 32 * d * 2, options: .storageModePrivate),
        let cb = ctx.queue.makeCommandBuffer()
      else { throw PrefillGroupedRoutedMoEError.allocationFailed("test") }
      let argumentBuffer = try grouped.makeStreamedArgumentBuffer(device: ctx.device, binding: binding)
      let used = try grouped.encodeStreamedSgmm(
        commandBuffer: cb, hidden: hiddenBuffer, sortedPairs: pairBuffer,
        hostPairs: routes.sortedPairs, routePartials: out,
        argumentBuffer: argumentBuffer, binding: binding, params: params)
      #expect(used == sgmm)
      if !used {
        _ = try grouped.encodeStreamedBatched(
          commandBuffer: cb, hidden: hiddenBuffer, sortedPairs: pairBuffer,
          routePartials: out, gateUpActScratch: actScratch, downScratch: downScratch,
          argumentBuffer: argumentBuffer, binding: binding, params: params,
          pairMicrobatchRows: 32)
      }
      cb.commit()
      cb.waitUntilCompleted()
      if let error = cb.error { throw error }
      return Fp16Buffer.readHalf(out, count: rows * topK * d)
    }
    let sgmm = try run(sgmm: true)
    let batched = try run(sgmm: false)
    let toFloat = { (v: [Float16]) in v.map { Float($0) } }
    let relRef = RelError.compute(actual: toFloat(sgmm), reference: toFloat(expected))
    let relBatchedRef = RelError.compute(actual: toFloat(batched), reference: toFloat(expected))
    let relVsBatched = RelError.compute(actual: toFloat(sgmm), reference: toFloat(batched))
    #expect(!sgmm.contains(Float16(-77)), "some route partial was never written")
    #expect(relRef <= 5e-3,
            "bits=\(weightBits) sgmm rel=\(relRef) batched rel=\(relBatchedRef) vs batched=\(relVsBatched)")
    #expect(relVsBatched <= 5e-3, "bits=\(weightBits) vs batched=\(relVsBatched)")
  }

  /// Phase 3.2 (STOWAWAY_PREFILL_SMALL_ROW_MOE, default 1): small-row (1..8)
  /// kernels, dual-half phase-1 loader, and `out_d` TG union must match the
  /// baseline SGMM kernels bit-identically across small and large expert runs.
  @Test(arguments: [4, 8])
  func smallRowMoEMatchesDefaultSgmmBitIdentically(weightBits: Int) throws {
    #expect(PrefillGroupedRoutedMoE.smallRowMoEFlag(environment: [:]))
    #expect(!PrefillGroupedRoutedMoE.smallRowMoEFlag(
      environment: [PrefillGroupedRoutedMoE.smallRowMoEEnvironmentKey: "0"]))
    #expect(PrefillGroupedRoutedMoE.smallRowMoEFlag(
      environment: [PrefillGroupedRoutedMoE.smallRowMoEEnvironmentKey: "1"]))

    let d = 256
    let f = 128
    let numExperts = 8
    // Deterministic per-expert row counts covering every edge: 1, 2, 4, 7, 8
    // (small-row path) and 9, 17, 64 (dual-half / down-union path).
    let expertRowCounts = [1, 2, 4, 7, 8, 9, 17, 64]
    let totalRows = expertRowCounts.reduce(0, +)
    var rng = SeedTree(0x9A71).key("small-row-moe-\(weightBits)")
    var pairs: [PrefillTokenExpertPair] = []
    var tok: UInt32 = 0
    for (expert, count) in expertRowCounts.enumerated() {
      for _ in 0..<count {
        pairs.append(Self.pair(token: tok, expert: UInt32(expert), rank: 0))
        tok += 1
      }
    }
    let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
      pairs, queryCount: totalRows, topK: 1, numExperts: numExperts, tileExpertCount: 8)
    let pool = Self.makeSyntheticExpertPool(
      numExperts: numExperts, d: d, f: f, weightBits: weightBits)
    let hidden = (0..<(totalRows * d)).map { _ in Float16(rng.uniform(-1, 1)) }

    let ctx = try MetalContext()
    let grouped = try PrefillGroupedRoutedMoE(context: ctx, weightBits: weightBits)
    let expertIDs = Array(0..<numExperts)
    let binding = try PrefillStreamedTileBinding(
      expertIDs: expertIDs,
      views: Self.streamedViewsWithNonzeroOffsets(
        device: ctx.device, pool: pool, expertIDs: expertIDs))
    let params = PrefillGroupedRoutedMoEStreamedParams(
      pairStart: 0, pairCount: UInt32(routes.sortedPairs.count), d: UInt32(d),
      routedIntermediate: UInt32(f), topK: 1, hiddenStrideElements: UInt32(d),
      binding: binding, offsets: pool.offsets)

    func run(smallRow: Bool) throws -> [UInt16] {
      grouped.sgmmEnabled = true
      grouped.smallRowMoEOverride = smallRow
      guard let hiddenBuffer = Fp16Buffer.make(ctx.device, halves: hidden),
            let pairBuffer = ctx.device.makeBuffer(
              bytes: routes.sortedPairs,
              length: routes.sortedPairs.count * MemoryLayout<PrefillTokenExpertPair>.stride,
              options: .storageModeShared),
            let out = Fp16Buffer.make(ctx.device,
                                      halves: [Float16](repeating: -77, count: totalRows * d)),
            let cb = ctx.queue.makeCommandBuffer()
      else { throw PrefillGroupedRoutedMoEError.allocationFailed("test") }
      let argumentBuffer = try grouped.makeStreamedArgumentBuffer(device: ctx.device, binding: binding)
      let used = try grouped.encodeStreamedSgmm(
        commandBuffer: cb, hidden: hiddenBuffer, sortedPairs: pairBuffer,
        hostPairs: routes.sortedPairs, routePartials: out,
        argumentBuffer: argumentBuffer, binding: binding, params: params)
      #expect(used)
      cb.commit()
      cb.waitUntilCompleted()
      if let error = cb.error { throw error }
      return Fp16Buffer.readHalf(out, count: totalRows * d).map(\.bitPattern)
    }

    let refBits = try run(smallRow: false)
    let optBits = try run(smallRow: true)
    #expect(optBits == refBits, "bits=\(weightBits): small-row / dual-half / down-union must be bit-identical to default SGMM")
  }
}
