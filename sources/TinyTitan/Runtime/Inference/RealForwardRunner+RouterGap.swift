import Foundation
import Metal
import QuartzCore

/// One decode layer's timeline between the router and the routed experts,
/// for `TINYTITAN_ROUTER_GAP=1`. Host times are seconds in the base the
/// command buffers' GPU timestamps use (`CACurrentMediaTime`).
struct RouterGapRecord {
    let tail: MTLCommandBuffer
    let shared: MTLCommandBuffer?
    let hit: MTLCommandBuffer?
    let routed: MTLCommandBuffer
    /// The CPU began waiting for the router, and the wait returned.
    let waitStart: Double, waitEnd: Double
    /// `encodeDecodeRoutedMoE` entered; prefetches awaited; stand-ins
    /// applied; cache planned, pinned and storage begun.
    let entry: Double, ready: Double, hotrod: Double, planned: Double
    /// The hit-only phase-1 buffer committed (when there is one), and the
    /// storage wait around the misses.
    let hitCommitted: Double?, ioStart: Double, ioEnd: Double
    /// The next layer's prefetch begun; the routed buffer's encoding began
    /// and it was committed.
    let prefetchBegun: Double, encodeStart: Double, committed: Double
}

/// Totals over resolved layers, in seconds.
struct RouterGapStats {
    var layers = 0
    var sums: [String: Double] = [:]
    var idle: [Double] = []
    var wake: [Double] = []
    var launch: [Double] = []
    mutating func add(_ key: String, _ value: Double) { sums[key, default: 0] += value }
}

extension RealForwardRunner {
    static let routerGapEnabled =
        ProcessInfo.processInfo.environment["TINYTITAN_ROUTER_GAP"] == "1"

    /// The order the summary prints its parts in: the critical path from the
    /// router finishing on the GPU to the routed experts starting there.
    static let routerGapParts = ["idle", "idle_pos", "wake", "pre", "ready", "hotrod", "plan",
                                 "hit_or_advise", "io", "prefetch_begin", "encode", "launch",
                                 "shared_run", "shared_end_after_tail", "cpu_to_commit",
                                 "sched_queue", "sched_driver", "gpu_frontend"]

    /// Folds the records whose buffers have all completed into the totals;
    /// with `waitForAll`, waits for the rest first (they are complete or
    /// nearly so once a request has finished).
    func resolveRouterGapRecords(waitForAll: Bool) {
        guard !routerGapRecords.isEmpty else { return }
        var pending: [RouterGapRecord] = []
        for r in routerGapRecords {
            let buffers = [r.tail, r.routed] + [r.shared, r.hit].compactMap { $0 }
            if waitForAll {
                buffers.forEach { $0.waitUntilCompleted() }
            } else if buffers.contains(where: { $0.status != .completed }) {
                pending.append(r)
                continue
            }
            let tailEnd = r.tail.gpuEndTime
            let sharedEnd = r.shared?.gpuEndTime ?? tailEnd
            let readyFrom = max(tailEnd, sharedEnd)
            let firstRouted = min(r.hit?.gpuStartTime ?? .infinity, r.routed.gpuStartTime)
            let idle = firstRouted - readyFrom
            var s = routerGapStats
            s.layers += 1
            s.idle.append(idle)
            s.add("idle", idle)
            s.add("idle_pos", max(0, idle))
            s.add("wake", r.waitEnd - tailEnd)
            s.add("pre", r.entry - r.waitEnd)
            s.add("ready", r.ready - r.entry)
            s.add("hotrod", r.hotrod - r.ready)
            s.add("plan", r.planned - r.hotrod)
            s.add("hit_or_advise", r.ioStart - r.planned)
            s.add("io", r.ioEnd - r.ioStart)
            s.add("prefetch_begin", r.prefetchBegun - r.ioEnd)
            s.add("encode", r.committed - r.encodeStart)
            let first = r.hit ?? r.routed
            let committed = r.hitCommitted ?? r.committed
            s.add("launch", firstRouted - committed)
            s.wake.append(r.waitEnd - tailEnd)
            s.launch.append(firstRouted - committed)
            // Metal's own split of the launch: commit to the CPU starting to
            // schedule the buffer, the scheduling, and scheduled to running.
            s.add("sched_queue", first.kernelStartTime - committed)
            s.add("sched_driver", first.kernelEndTime - first.kernelStartTime)
            s.add("gpu_frontend", first.gpuStartTime - first.kernelEndTime)
            s.add("cpu_to_commit", (r.hitCommitted ?? r.committed) - r.waitEnd)
            if let shared = r.shared {
                s.add("shared_run", shared.gpuEndTime - shared.gpuStartTime)
                s.add("shared_end_after_tail", shared.gpuEndTime - tailEnd)
            }
            routerGapStats = s
        }
        routerGapRecords = pending
    }

    /// One line of per-token means (ms) and the per-layer idle distribution
    /// (µs), or nil when the trace is off or saw nothing. Resets the totals.
    public func routerGapSummary(tokens: Int) -> String? {
        guard Self.routerGapEnabled else { return nil }
        resolveRouterGapRecords(waitForAll: true)
        let s = routerGapStats
        routerGapStats = RouterGapStats()
        guard s.layers > 0 else { return nil }
        let perToken = Double(max(1, tokens))
        var line = "Stowaway routergap layers=\(s.layers) tokens=\(tokens) per_token_ms:"
        for key in Self.routerGapParts {
            line += String(format: " %@=%.3f", key, (s.sums[key] ?? 0) * 1000 / perToken)
        }
        for (name, samples) in [("idle", s.idle), ("wake", s.wake), ("launch", s.launch)] {
            let sorted = samples.sorted()
            guard !sorted.isEmpty else { continue }
            func pct(_ p: Double) -> Double {
                sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * p))] * 1_000_000
            }
            line += String(format: " %@_us_per_layer: min=%.0f p10=%.0f p50=%.0f p90=%.0f p99=%.0f",
                           name, sorted[0] * 1_000_000, pct(0.1), pct(0.5), pct(0.9), pct(0.99))
        }
        return line
    }
}
