import Foundation
import Metal
import StowawayKernelsC

/// Lock-free, zero-allocation binary event ring buffer stamping GPU, CPU, and
/// NVMe decode spans onto one `mach_absolute_time()` timeline.
///
/// Gated by `STOWAWAY_CAUSAL_PROFILE` (`1` for in-memory summary, or a file
/// path to also dump raw 24-byte binary records). When disabled, every static
/// hot-path helper exits on one constant boolean check with zero allocations
/// and zero atomics.
///
/// unchecked-invariant: `ring` is an immutable C handle whose `record` and
/// `copy_since` operations use lock-free atomics over a fixed-capacity buffer.
public final class CausalProfiler: @unchecked Sendable {
    public enum EventKind: UInt32, Sendable {
        case gpuCBStart = 1
        case gpuCBEnd = 2
        case routerPublishObserved = 3
        case slotResolveStart = 4
        case slotResolveEnd = 5
        case nvmePreadStart = 6
        case nvmePreadEnd = 7
        case sharedEventSignal = 8
        case tokenStart = 9
        case tokenEnd = 10
    }

    public enum GPUTimingRole: UInt32, Sendable {
        case embed = 1
        case attn = 2
        case tailRouter = 3
        case sharedExpert = 4
        case routedMoE = 5
        case singleCBLayer = 6
        case head = 7
    }

    public struct LayerSummary: Sendable, Equatable {
        public let layer: Int
        public let samples: Int
        public let hitSamples: Int
        public let missSamples: Int
        public let preSatisfiedHits: Int
        public let preSatisfiedMisses: Int
        public let routerToSignalMedianUs: Double
        public let routerToSignalP95Us: Double
    }

    public struct Summary: Sendable, Equatable {
        public let totalEvents: Int
        public let droppedEvents: UInt64
        public let tokenCount: Int
        public let routerToSignalSamples: Int
        public let routerToSignalMedianUs: Double
        public let routerToSignalP95Us: Double
        public let routerToSignalMeanUs: Double
        public let hitRouterToSignalMedianUs: Double
        public let missRouterToSignalMedianUs: Double
        public let slotResolveMedianUs: Double
        public let slotResolveP95Us: Double
        public let nvmePreadCount: Int
        public let nvmePreadMedianUs: Double
        public let nvmePreadP95Us: Double
        public let totalSignals: Int
        public let hitSignals: Int
        public let missSignals: Int
        public let preSatisfiedTotal: Int
        public let preSatisfiedHits: Int
        public let preSatisfiedMisses: Int
        public let gpuStallCount: Int
        public let gpuStallTotalMs: Double
        public let gpuCBSpanCount: Int
        public let gpuCBSpanMeanUs: Double
        public let perLayer: [LayerSummary]

        public var preSatisfiedRate: Double {
            totalSignals > 0 ? Double(preSatisfiedTotal) / Double(totalSignals) : 0
        }
        public var preSatisfiedHitRate: Double {
            hitSignals > 0 ? Double(preSatisfiedHits) / Double(hitSignals) : 0
        }
        public var preSatisfiedMissRate: Double {
            missSignals > 0 ? Double(preSatisfiedMisses) / Double(missSignals) : 0
        }
    }

    public static let eventByteSize = MemoryLayout<stowaway_causal_event_t>.size
    public static let binaryMagic: [UInt8] = Array("SWCP0001".utf8)
    public static let binaryHeaderSize = 32
    public static let globalLayerSentinel: UInt32 = 0xFFFF_FFFF

    private static let envRaw: String? = {
        guard let raw = ProcessInfo.processInfo.environment["STOWAWAY_CAUSAL_PROFILE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty,
              raw != "0",
              raw.lowercased() != "false",
              raw.lowercased() != "off" else {
            return nil
        }
        return raw
    }()

    public static let isEnabled: Bool = envRaw != nil

    public static let traceOutputPath: String? = {
        guard let raw = envRaw else { return nil }
        let lower = raw.lowercased()
        if lower == "1" || lower == "true" || lower == "yes" { return nil }
        return raw
    }()

    public static let shared: CausalProfiler? = isEnabled
        ? CausalProfiler(capacityPowerOf2: 18) : nil

    private static let timebase: (numer: UInt32, denom: UInt32) = {
        var n: UInt32 = 1
        var d: UInt32 = 1
        stowaway_causal_timebase(&n, &d)
        return (n, max(d, 1))
    }()

    private let ring: OpaquePointer

    public init?(capacityPowerOf2: UInt32 = 18) {
        guard let r = stowaway_causal_ring_create(capacityPowerOf2) else { return nil }
        self.ring = r
    }

    deinit {
        stowaway_causal_ring_destroy(ring)
    }

    public var capacity: Int { Int(stowaway_causal_ring_capacity(ring)) }
    public var cursor: UInt64 { stowaway_causal_ring_cursor(ring) }

    public func reset() {
        stowaway_causal_ring_reset(ring)
    }

    @inline(__always)
    public func record(_ kind: EventKind, layer: UInt32, aux0: UInt32 = 0, aux1: UInt32 = 0) {
        stowaway_causal_ring_record(ring, kind.rawValue, layer, aux0, aux1)
    }

    @inline(__always)
    public func recordAt(machTicks: UInt64, kind: EventKind, layer: UInt32,
                         aux0: UInt32 = 0, aux1: UInt32 = 0) {
        stowaway_causal_ring_record_at(ring, machTicks, kind.rawValue, layer, aux0, aux1)
    }

    /// Converts `MTLCommandBuffer.gpuStartTime` / `gpuEndTime` (seconds in the
    /// `CACurrentMediaTime()` domain) to `mach_absolute_time()` ticks.
    @inline(__always)
    public static func gpuSecondsToMachTicks(_ seconds: Double) -> UInt64 {
        guard seconds > 0 else { return 0 }
        let nanos = seconds * 1_000_000_000.0
        let ticks = nanos * Double(timebase.denom) / Double(timebase.numer)
        return ticks > 0 ? UInt64(ticks) : 0
    }

    @inline(__always)
    public static func ticksToMicros(_ ticks: UInt64) -> Double {
        Double(ticks) * Double(timebase.numer) / Double(timebase.denom) / 1_000.0
    }

    @inline(__always)
    public static func packSignalAux(preSatisfied: Bool, missCount: Int, measured: Bool) -> UInt32 {
        let clampedMiss = UInt32(max(0, min(missCount, 0xFFFF)))
        return (preSatisfied ? 1 : 0) | (measured ? 2 : 0) | (clampedMiss << 8)
    }

    @inline(__always)
    public static func unpackSignalAux(_ aux0: UInt32) -> (preSatisfied: Bool, measured: Bool, missCount: Int) {
        ((aux0 & 1) != 0, (aux0 & 2) != 0, Int(aux0 >> 8))
    }

    // MARK: - Zero-overhead global hot-path helpers

    @inline(__always)
    public static func recordGlobal(_ kind: EventKind, layer: UInt32,
                                    aux0: UInt32 = 0, aux1: UInt32 = 0) {
        guard isEnabled, let profiler = shared else { return }
        profiler.record(kind, layer: layer, aux0: aux0, aux1: aux1)
    }

    @inline(__always)
    public static func recordGlobalGPU(role: GPUTimingRole, layer: UInt32,
                                       position: UInt32, commandBuffer: MTLCommandBuffer) {
        guard isEnabled, let profiler = shared else { return }
        let start = commandBuffer.gpuStartTime
        let end = commandBuffer.gpuEndTime
        guard start > 0, end >= start else { return }
        profiler.recordAt(machTicks: gpuSecondsToMachTicks(start),
                          kind: .gpuCBStart, layer: layer,
                          aux0: role.rawValue, aux1: position)
        profiler.recordAt(machTicks: gpuSecondsToMachTicks(end),
                          kind: .gpuCBEnd, layer: layer,
                          aux0: role.rawValue, aux1: position)
    }

    public func copyEvents(sinceCursor: UInt64 = 0)
        -> (events: [stowaway_causal_event_t], dropped: UInt64) {
        let cap = capacity
        guard cap > 0 else { return ([], 0) }
        var buf = [stowaway_causal_event_t](
            repeating: stowaway_causal_event_t(ts_mach: 0, kind: 0, layer: 0, aux0: 0, aux1: 0),
            count: cap)
        var dropped: UInt64 = 0
        let count = buf.withUnsafeMutableBufferPointer { ptr in
            stowaway_causal_ring_copy_since(ring, sinceCursor, ptr.baseAddress, cap, &dropped)
        }
        if count < buf.count {
            buf.removeLast(buf.count - count)
        }
        return (buf, dropped)
    }

    /// Writes a binary trace file: 32-byte header (`SWCP0001`, timebase, counts)
    /// followed by raw 24-byte `stowaway_causal_event_t` records.
    @discardableResult
    public func dumpBinary(to path: String, sinceCursor: UInt64 = 0) throws -> Int {
        let (events, dropped) = copyEvents(sinceCursor: sinceCursor)
        var data = Data(capacity: Self.binaryHeaderSize + events.count * Self.eventByteSize)
        data.append(contentsOf: Self.binaryMagic)
        var numer = Self.timebase.numer.littleEndian
        var denom = Self.timebase.denom.littleEndian
        var count = UInt64(events.count).littleEndian
        var drop = dropped.littleEndian
        withUnsafeBytes(of: &numer) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &denom) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &count) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &drop) { data.append(contentsOf: $0) }
        events.withUnsafeBytes { raw in
            if let base = raw.baseAddress, !raw.isEmpty {
                data.append(base.assumingMemoryBound(to: UInt8.self), count: raw.count)
            }
        }
        let url = URL(fileURLWithPath: path)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
        return events.count
    }

    /// Summarizes timeline events since `sinceCursor`.
    /// lint:allow-long single linear pass correlating start/end event pairs into summary percentiles.
    public func summarize(sinceCursor: UInt64 = 0) -> Summary {
        let (events, dropped) = copyEvents(sinceCursor: sinceCursor)
        var tokenCount = 0
        var routerObsByLayer: [UInt32: UInt64] = [:]
        var resolveStartByLayer: [UInt32: UInt64] = [:]
        var preadStartByLayer: [UInt32: UInt64] = [:]
        var gpuStartByKey: [UInt64: UInt64] = [:]

        var allR2S: [Double] = []
        var hitR2S: [Double] = []
        var missR2S: [Double] = []
        var resolveUs: [Double] = []
        var preadUs: [Double] = []
        var gpuSpansUs: [Double] = []

        var layerR2S: [Int: [Double]] = [:]
        var layerHitCounts: [Int: (total: Int, preSat: Int)] = [:]
        var layerMissCounts: [Int: (total: Int, preSat: Int)] = [:]

        var totalSignals = 0
        var hitSignals = 0
        var missSignals = 0
        var preSatisfiedTotal = 0
        var preSatisfiedHits = 0
        var preSatisfiedMisses = 0
        var gpuStallCount = 0
        var gpuStallTotalUs = 0.0

        for ev in events {
            switch EventKind(rawValue: ev.kind) {
            case .tokenStart:
                tokenCount += 1
            case .routerPublishObserved:
                routerObsByLayer[ev.layer] = ev.ts_mach
            case .slotResolveStart:
                resolveStartByLayer[ev.layer] = ev.ts_mach
            case .slotResolveEnd:
                if let t0 = resolveStartByLayer.removeValue(forKey: ev.layer), ev.ts_mach >= t0 {
                    resolveUs.append(Self.ticksToMicros(ev.ts_mach - t0))
                }
            case .nvmePreadStart:
                preadStartByLayer[ev.layer] = ev.ts_mach
            case .nvmePreadEnd:
                if let t0 = preadStartByLayer.removeValue(forKey: ev.layer), ev.ts_mach >= t0 {
                    preadUs.append(Self.ticksToMicros(ev.ts_mach - t0))
                }
            case .sharedEventSignal:
                let sig = Self.unpackSignalAux(ev.aux0)
                let layerIdx = Int(ev.layer)
                if sig.measured {
                    totalSignals += 1
                    if sig.preSatisfied { preSatisfiedTotal += 1 }
                    if sig.missCount == 0 {
                        hitSignals += 1
                        if sig.preSatisfied { preSatisfiedHits += 1 }
                        var cur = layerHitCounts[layerIdx] ?? (0, 0)
                        cur.total += 1
                        if sig.preSatisfied { cur.preSat += 1 }
                        layerHitCounts[layerIdx] = cur
                    } else {
                        missSignals += 1
                        if sig.preSatisfied { preSatisfiedMisses += 1 }
                        var cur = layerMissCounts[layerIdx] ?? (0, 0)
                        cur.total += 1
                        if sig.preSatisfied { cur.preSat += 1 }
                        layerMissCounts[layerIdx] = cur
                    }
                }
                if let t0 = routerObsByLayer.removeValue(forKey: ev.layer), ev.ts_mach >= t0 {
                    let us = Self.ticksToMicros(ev.ts_mach - t0)
                    allR2S.append(us)
                    layerR2S[layerIdx, default: []].append(us)
                    if sig.missCount == 0 { hitR2S.append(us) } else { missR2S.append(us) }
                    if sig.measured && !sig.preSatisfied {
                        gpuStallCount += 1
                        gpuStallTotalUs += us
                    }
                }
            case .gpuCBStart:
                let key = (UInt64(ev.layer) << 32) | UInt64(ev.aux0)
                gpuStartByKey[key] = ev.ts_mach
            case .gpuCBEnd:
                let key = (UInt64(ev.layer) << 32) | UInt64(ev.aux0)
                if let t0 = gpuStartByKey.removeValue(forKey: key), ev.ts_mach >= t0 {
                    gpuSpansUs.append(Self.ticksToMicros(ev.ts_mach - t0))
                }
            case .tokenEnd, .none:
                break
            }
        }

        let layers = Set(layerR2S.keys)
            .union(layerHitCounts.keys)
            .union(layerMissCounts.keys)
            .sorted()
        let perLayer: [LayerSummary] = layers.map { layer in
            let vals = layerR2S[layer] ?? []
            let hc = layerHitCounts[layer] ?? (0, 0)
            let mc = layerMissCounts[layer] ?? (0, 0)
            return LayerSummary(
                layer: layer,
                samples: vals.count,
                hitSamples: hc.total,
                missSamples: mc.total,
                preSatisfiedHits: hc.preSat,
                preSatisfiedMisses: mc.preSat,
                routerToSignalMedianUs: Self.percentile(vals, p: 0.50),
                routerToSignalP95Us: Self.percentile(vals, p: 0.95))
        }

        let r2sMean = allR2S.isEmpty ? 0 : allR2S.reduce(0, +) / Double(allR2S.count)
        let gpuMean = gpuSpansUs.isEmpty ? 0 : gpuSpansUs.reduce(0, +) / Double(gpuSpansUs.count)
        return Summary(
            totalEvents: events.count,
            droppedEvents: dropped,
            tokenCount: tokenCount,
            routerToSignalSamples: allR2S.count,
            routerToSignalMedianUs: Self.percentile(allR2S, p: 0.50),
            routerToSignalP95Us: Self.percentile(allR2S, p: 0.95),
            routerToSignalMeanUs: r2sMean,
            hitRouterToSignalMedianUs: Self.percentile(hitR2S, p: 0.50),
            missRouterToSignalMedianUs: Self.percentile(missR2S, p: 0.50),
            slotResolveMedianUs: Self.percentile(resolveUs, p: 0.50),
            slotResolveP95Us: Self.percentile(resolveUs, p: 0.95),
            nvmePreadCount: preadUs.count,
            nvmePreadMedianUs: Self.percentile(preadUs, p: 0.50),
            nvmePreadP95Us: Self.percentile(preadUs, p: 0.95),
            totalSignals: totalSignals,
            hitSignals: hitSignals,
            missSignals: missSignals,
            preSatisfiedTotal: preSatisfiedTotal,
            preSatisfiedHits: preSatisfiedHits,
            preSatisfiedMisses: preSatisfiedMisses,
            gpuStallCount: gpuStallCount,
            gpuStallTotalMs: gpuStallTotalUs / 1_000.0,
            gpuCBSpanCount: gpuSpansUs.count,
            gpuCBSpanMeanUs: gpuMean,
            perLayer: perLayer)
    }

    public func formatSummary(sinceCursor: UInt64 = 0) -> String {
        let s = summarize(sinceCursor: sinceCursor)
        let tokens = max(1, s.tokenCount)
        let header = String(
            format: "Stowaway causal events=%d dropped=%llu tokens=%d "
                + "r2s_med_us=%.1f r2s_p95_us=%.1f r2s_mean_us=%.1f "
                + "hit_r2s_med_us=%.1f miss_r2s_med_us=%.1f "
                + "resolve_med_us=%.1f resolve_p95_us=%.1f "
                + "nvme_count=%d nvme_med_us=%.1f nvme_p95_us=%.1f "
                + "presat_all=%.1f%% (%d/%d) presat_hit=%.1f%% (%d/%d) presat_miss=%.1f%% (%d/%d) "
                + "stalls=%d stall_ms_per_tok=%.3f gpu_cb_count=%d gpu_cb_mean_us=%.1f",
            s.totalEvents, s.droppedEvents, s.tokenCount,
            s.routerToSignalMedianUs, s.routerToSignalP95Us, s.routerToSignalMeanUs,
            s.hitRouterToSignalMedianUs, s.missRouterToSignalMedianUs,
            s.slotResolveMedianUs, s.slotResolveP95Us,
            s.nvmePreadCount, s.nvmePreadMedianUs, s.nvmePreadP95Us,
            s.preSatisfiedRate * 100.0, s.preSatisfiedTotal, s.totalSignals,
            s.preSatisfiedHitRate * 100.0, s.preSatisfiedHits, s.hitSignals,
            s.preSatisfiedMissRate * 100.0, s.preSatisfiedMisses, s.missSignals,
            s.gpuStallCount, s.gpuStallTotalMs / Double(tokens),
            s.gpuCBSpanCount, s.gpuCBSpanMeanUs)
        guard !s.perLayer.isEmpty else { return header }
        let layerLines = s.perLayer.map { l in
            let hitPct = l.hitSamples > 0
                ? Double(l.preSatisfiedHits) / Double(l.hitSamples) * 100.0 : 0.0
            return String(
                format: "L%d(med=%.0fus,p95=%.0fus,hit_ps=%.0f%%,h=%d,m=%d)",
                l.layer, l.routerToSignalMedianUs, l.routerToSignalP95Us,
                hitPct, l.hitSamples, l.missSamples)
        }.joined(separator: " ")
        return "\(header)\nStowaway causal_layers \(layerLines)"
    }

    private static func percentile(_ values: [Double], p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let idx = min(sorted.count - 1, max(0, Int(Double(sorted.count - 1) * p)))
        return sorted[idx]
    }
}
