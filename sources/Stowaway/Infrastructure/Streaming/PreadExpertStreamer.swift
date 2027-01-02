import Darwin
import Foundation
import Metal
import Synchronization

/// Where a speculative read writes, and the Metal buffers that memory belongs to.
/// Held by the read itself: the prefetch ring can be released while a read is still
/// queued, and the bytes then went to freed memory.
/// unchecked-invariant: immutable after init; the memory is written only by the one
/// read that holds this.
private final class PrefetchDestinations: @unchecked Sendable {
    let values: [UnsafeMutableRawPointer]
    private let owners: [any MTLBuffer]

    init(_ values: [UnsafeMutableRawPointer], owners: [any MTLBuffer]) {
        self.values = values
        self.owners = owners
    }
}

/// One cache slot's memory: the bytes and the Metal buffer that wraps them.
///
/// Fixed for the streamer's life unless slots are elastic, where a retired
/// slot holds neither and a restored one gets a fresh mapping. Both fields
/// change only under the streamer's `cacheLock`, and only for a slot that is
/// retired or being restored: one no plan holds, since a slot is retired only
/// when nothing is loading into it or pinning it, and a retired slot is never
/// assigned. Readers outside the lock touch only the slots their own plan
/// holds, so they never see a field change.
private final class SlotMemory {
    var pointer: UnsafeMutableRawPointer?
    var buffer: MTLBuffer?
    /// Whether this memory is locked in RAM. Kept per slot because `mlock`
    /// calls stack: locking a slot that already is would take two `munlock`
    /// calls to undo. Read and written only on the model's streamer queue.
    var isWired = false

    init(pointer: UnsafeMutableRawPointer, buffer: MTLBuffer) {
        self.pointer = pointer
        self.buffer = buffer
    }
}

/// SSD-backed routed-expert streamer with a fixed per-layer slot cache.
/// unchecked-invariant: the expert cache bookkeeping is guarded by `cacheLock`,
/// which is what lets `parallelFor` fan the misses out
/// across threads. Slot state is published only after all direct reads finish,
/// so concurrent planners never treat partial bytes as resident.
public final class PreadExpertStreamer: @unchecked Sendable {
    public static let scratchAlignment = 2 * 1024 * 1024
    public static var cachePolicyDefault: ExpertCachePolicy { .lfu }

    /// Elastic expert slots (`STOWAWAY_ELASTIC_SLOTS=1`, off by default):
    /// the cache can give slots back while the conversation's K/V grows past
    /// what the `--ram` plan covered, and take them again when it shrinks
    /// (`setRetiredSlots`). Each slot is then its own anonymous mapping,
    /// unmapped when its buffer goes and mapped afresh when it comes back.
    ///
    /// Mapped directly rather than through `malloc`, so returning a slot is
    /// an unmap the streamer makes, not a release whose timing is `malloc`'s
    /// business. (`malloc` gave freed 1.75 MiB slot blocks back and reused
    /// them cleanly in a probe, but it may cache large blocks with
    /// `MADV_FREE_REUSABLE`, which cannot be undone safely here: on memory
    /// the GPU has used, `MADV_FREE_REUSE` returns success and leaves the
    /// pages reusable, so the kernel could later discard live expert bytes;
    /// measured 2026-12-07.) Neither `MADV_FREE_REUSABLE` nor Metal's
    /// purgeable `.empty` can return a slot that stays in place: the first
    /// has that reuse problem, and the second left both the footprint and
    /// the contents as they were.
    public static let elasticSlotsEnabled =
        ProcessInfo.processInfo.environment["STOWAWAY_ELASTIC_SLOTS"] == "1"

    private var slotsPinned = false
    /// Whether this streamer's slots are elastic: mapped one by one, and
    /// retired and restored by `setRetiredSlots`. The switch by default.
    let elasticSlots: Bool
    /// The layer's counters for `/v1/telemetry`; nil outside a loaded model.
    private let telemetry: LayerTelemetry?

    /// Wire or release the slot memory. Decode wants it wired; prefill wants
    /// it released.
    ///
    /// Residency only matters during decode, where a reclaimed page costs a
    /// routed-expert SSD read on the critical path. Prefill streams experts
    /// in bulk regardless and needs the headroom: with the cache wired for
    /// the whole session, ANE prefill measured 244.52 s against 175.68 s
    /// released (8-bit, same GPU arm), because Core ML could not place its
    /// arenas. Wiring at the handover instead of at allocation gives decode
    /// its protection without taxing prefill.
    ///
    /// Best-effort in both directions: a refused `mlock` (the wire limit is
    /// finite) must degrade to unpinned behaviour, never fail a request.
    /// `STOWAWAY_NO_PIN=1` disables wiring entirely (measured: decode falls
    /// to 1.8 tok/s on Qwen3.8 4-bit as the budget is reclaimed). Read once:
    /// this is called once per layer per token, and a per-call
    /// `ProcessInfo.environment` rebuild is the same regression the decode
    /// flags had ([[env-reads]]).
    static let pinningDisabled = pinningDisabled(
        by: ProcessInfo.processInfo.environment["STOWAWAY_NO_PIN"])

    /// `0` and an empty value leave pinning on, like the other switches.
    static func pinningDisabled(by value: String?) -> Bool {
        guard let value, !value.isEmpty else { return false }
        return value != "0"
    }

    /// Layer index in the parent `Model` for `CausalProfiler` NVMe spans.
    var diagnosticLayerIndex: Int = 0

    /// `mlock`, replaced in tests to refuse a slot.
    var lockMemory: (UnsafeMutableRawPointer, Int) -> Int32 = { mlock($0, $1) }

    /// How many slots are locked in RAM.
    var wiredSlotCount: Int { slotMemory.count { $0.isWired } }

    /// Whether every slot that holds memory is wired, so a caller can skip
    /// the per-layer walk once the whole cache is wired.
    var isPinned: Bool { slotsPinned }

    func setSlotsPinned(_ wanted: Bool) {
        guard !Self.pinningDisabled else { return }
        // Wired, and nothing was refused since: nothing to do. A release has
        // no such shortcut, because a partial wire also has slots to unlock.
        if wanted, slotsPinned { return }
        let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        var achieved = 0
        var bytes = 0
        // Retired slots hold no memory. Retiring and restoring run on the
        // model's streamer queue, as this does, so the set cannot change
        // under the walk.
        cacheLock.lock()
        let slots = slotMemory.filter { $0.pointer != nil && $0.isWired != wanted }
        cacheLock.unlock()
        for slot in slots {
            guard let pointer = slot.pointer else { continue }
            let rc = wanted
                ? lockMemory(pointer, poolSlotStride)
                : munlock(pointer, poolSlotStride)
            if rc == 0 {
                slot.isWired = wanted
                achieved += 1
                bytes += poolSlotStride
            } else if Self.wireTraceEnabled {
                StandardError.write(Data(
                    "[wire] \(wanted ? "mlock" : "munlock") failed errno=\(errno) bytes=\(poolSlotStride)\n".utf8))
            }
        }
        // Treat a partial wire as unpinned so the next call retries (only the
        // slots that were refused) rather than believing a half-applied state.
        slotsPinned = wanted && achieved == slots.count
        if Self.wireTraceEnabled, !slots.isEmpty {
            let ms = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started) / 1e6
            let verb = wanted ? "mlock" : "munlock"
            StandardError.write(Data(
                "[wire] \(verb) \(achieved)/\(slots.count) regions, "
                    .appending("\(bytes / (1024 * 1024)) MiB in ")
                    .appending(String(format: "%.1f", ms))
                    .appending(" ms\n").utf8))
        }
    }

    /// Times the wire/unwire calls (`STOWAWAY_WIRE_TRACE=1`).
    ///
    /// `mlock` on a cache whose pages the OS reclaimed during prefill has to
    /// fault them back before it returns, and the call sits on the critical
    /// path of the first decode token. Whether that is where the post-handover
    /// decode cost actually lives is the question this answers; fixing it
    /// without measuring it first would be guessing.
    static let wireTraceEnabled =
        ProcessInfo.processInfo.environment["STOWAWAY_WIRE_TRACE"] == "1"

    public let layout: StreamLayout
    public let slotCount: Int
    public let cachePolicy: ExpertCachePolicy
    public let ioBackend: ExpertIOBackend
    public let poolSlotStride: Int
    let ghostLFU: Bool
    let lfuDecay: Bool
    let decouplePrefetch: Bool

    private let fd: Int32

    /// Bounded-footprint reader. On by default; `STOWAWAY_BOUNDED_IO=0` opts out.
    ///
    /// Opens its own F_NOCACHE descriptors so expert reads never enter the unified
    /// buffer cache. That makes the slot budget the machine's true footprint,
    /// which is the whole point of streaming a 35B model on 24 GB.
    ///
    /// It is not free. Measured against the page-cache path it costs 15-30% of
    /// decode throughput, because every miss becomes a real device read instead of
    /// a cache hit -- and the cost is worst exactly where the hit rate is lowest
    /// (-40% at the 8-slot floor against -18% at 16 slots).
    ///
    /// It is the default anyway. The page-cache path is faster only by borrowing
    /// memory it never declares: process RSS looks smaller while the OS holds the
    /// difference, so "a 35B model in 1 GB" stops being true. A footprint you can
    /// account for is the product; throughput is what is being traded for it.
    private let boundedReader: ParallelExpertReader?
    private let metalReader: MetalExpertReader?
    private let eventCoordinator: ExpertIOEventCoordinator?
    private let metalStagingPool: MetalExpertStagingPool?
    private let metalIOService: MetalExpertIOService?
    /// One entry per slot, never resized; see `SlotMemory` for when an
    /// entry's fields change.
    private let slotMemory: [SlotMemory]
    private let slotBufferOffsets: [UInt64]
    private let residencyTable: MTLBuffer
    private let slotAddressTable: MTLBuffer
    /// Elastic slots: which slots are retired (hold no memory, never
    /// assigned), and how many. Guarded by `cacheLock`.
    private var slotRetired: [Bool]
    private var retiredSlotCount = 0
    /// The model's residency set, so a retired slot's buffer leaves it and a
    /// restored one joins it. Owned by the model, which outlives this.
    private weak var residencySet: ExpertSlotResidencySet?

    private var nextSlot = 0

    private enum SlotState: UInt8 {
        case empty
        case loading
        case resident
    }

    private var slotExpert: [Int]
    private var slotLastUse: [Int]
    private var slotState: [SlotState]
    private var slotGeneration: [UInt64]
    private var slotPinCount: [Int]
    private var expertUseCount: [Int]
    private var expertLoadCount: [Int]
    private var useClock = 0
    private var decodeStepCount = 0
    private var statisticsPlans: UInt64 = 0
    private var statisticsRequestedExperts: UInt64 = 0
    private var statisticsHits: UInt64 = 0
    private var statisticsMisses: UInt64 = 0
    private var statisticsBytesRead: UInt64 = 0
    private var statisticsReadOperations: UInt64 = 0
    private var statisticsEvictions: UInt64 = 0
    private var statisticsReloads: UInt64 = 0
    private var statisticsLoadBatches: UInt64 = 0
    private var statisticsTotalLoadNanos: UInt64 = 0
    private var statisticsMaximumLoadNanos: UInt64 = 0
    private var statisticsLatencyHistogram = [UInt64](repeating: 0, count: 17)
    private var statisticsPeakLoadingSlots = 0
    private let cacheLock = NSLock()

    /// lint:allow-long one straight line of validation, slot allocation and reader
    /// set-up; every stored property is assigned here, so a part cannot move out.
    public init(layout: StreamLayout,
                device: MTLDevice,
                slotCount: Int,
                cachePolicy: ExpertCachePolicy = .lfu,
                eventCoordinator: ExpertIOEventCoordinator? = nil,
                metalStagingPool: MetalExpertStagingPool? = nil,
                metalIOService: MetalExpertIOService? = nil,
                elasticSlots: Bool = PreadExpertStreamer.elasticSlotsEnabled,
                telemetry: LayerTelemetry? = nil,
                ghostLFU: Bool? = nil,
                lfuDecay: Bool? = nil,
                decouplePrefetch: Bool? = nil,
                useBoundedReader: Bool? = nil) throws {
        precondition(slotCount > 0, "slotCount must be positive")
        self.layout = layout
        self.slotCount = slotCount
        self.elasticSlots = elasticSlots
        self.telemetry = telemetry
        self.cachePolicy = cachePolicy
        self.ghostLFU = ghostLFU ?? TempoTuning.ghostLFU
        self.lfuDecay = lfuDecay ?? TempoTuning.lfuDecay
        self.decouplePrefetch = decouplePrefetch ?? TempoTuning.decouplePrefetch
        self.eventCoordinator = eventCoordinator
        self.metalStagingPool = metalStagingPool
        self.metalIOService = metalIOService
        self.ioBackend = try ExpertIOBackend.environmentValue()
        let pageSize = Int(getpagesize())

        let openedFD = open(layout.path, O_RDONLY)
        guard openedFD >= 0 else {
            throw StreamerError.openFailed(path: layout.path, errno: errno)
        }
        self.fd = openedFD

        var fileStats = stat()
        // K9: fstat failure must not silently skip size validation — a
        // truncated file would then be read out of bounds by pread.
        guard fstat(openedFD, &fileStats) == 0 else {
            let statErrno = errno
            close(openedFD)
            throw ModelError.posixFailed(call: "fstat(\(layout.path))", errno: statErrno)
        }
        // Checked: `streamOffset` and `streamSize` come from the install's own
        // layout, so a corrupt one must not wrap into a small `required` and pass
        // the size check below -- every expert offset is later computed as
        // `streamOffset + regionOffset` and would then point outside the file.
        let (required, streamRangeOverflow) = layout.streamOffset
            .addingReportingOverflow(layout.streamSize)
        guard !streamRangeOverflow else {
            close(openedFD)
            throw StreamerError.offsetOutOfRange(layout.streamOffset)
        }
        if UInt64(fileStats.st_size) < required {
            close(openedFD)
            throw StreamerError.sizeMismatch(
                expected: required,
                actual: UInt64(fileStats.st_size))
        }

        // `Int(...)` traps for a stride above `Int.max`, and the sum in the
        // rounding would trap again near it. Everything upstream bounds the
        // *product* `expertsPerLayer * expertStride` (C69) and pins each expert's
        // range inside a file whose size is verified -- but the stride itself is
        // the only thing that bounds this allocation, so it is converted exactly
        // (which reports) rather than trapping on a value that came out of a
        // layout file.
        guard let stride = Int(exactly: layout.expertStride), stride > 0,
              stride <= Int.max - (pageSize - 1) else {
            close(openedFD)
            throw StreamerError.offsetOutOfRange(layout.expertStride)
        }
        let allocationSize = ((stride + pageSize - 1) / pageSize) * pageSize
        // The pool base retains the validated 2 MiB allocation alignment.
        // Individual offsets need only VM-page alignment for pread and Metal;
        // rounding every slot to 2 MiB inflated the 8-bit pool by several GiB.
        self.poolSlotStride = allocationSize
        var memory: [SlotMemory] = []
        var bufferOffsets: [UInt64] = []
        memory.reserveCapacity(slotCount)
        bufferOffsets.reserveCapacity(slotCount)
        guard let residencyTable = device.makeBuffer(
            length: max(1, layout.expertsPerLayer)
                * MemoryLayout<ExpertResidencyEntry>.stride,
            options: .storageModeShared)
        else {
            close(openedFD)
            throw StreamerError.bufferWrapFailed
        }
        self.residencyTable = residencyTable
        let residencyEntries = residencyTable.contents()
            .bindMemory(to: ExpertResidencyEntry.self,
                        capacity: max(1, layout.expertsPerLayer))
        for expert in 0..<max(1, layout.expertsPerLayer) {
            residencyEntries[expert] = ExpertResidencyEntry()
        }

        // Each allocated slot's buffer owns its memory (its deallocator frees
        // it), so dropping `memory` releases every slot made so far.
        func unwind() {
            close(openedFD)
        }

        for _ in 0..<slotCount {
            do {
                memory.append(try Self.allocateSlot(device: device, bytes: allocationSize,
                                                    mapped: elasticSlots))
            } catch {
                unwind()
                throw error
            }
            bufferOffsets.append(0)
        }
        guard let slotAddressTable = device.makeBuffer(
            length: max(1, slotCount) * MemoryLayout<UInt64>.stride,
            options: .storageModeShared)
        else {
            unwind()
            throw StreamerError.bufferWrapFailed
        }
        self.slotAddressTable = slotAddressTable
        let slotAddrs = slotAddressTable.contents()
            .bindMemory(to: UInt64.self, capacity: max(1, slotCount))
        for s in 0..<slotCount {
            slotAddrs[s] = memory[s].buffer.map { $0.gpuAddress &+ bufferOffsets[s] } ?? 0
        }
        // Fail closed when bounded I/O was requested. Falling through to an
        // ordinary descriptor would silently create an unbounded second cache
        // in the macOS page cache and invalidate the declared RAM budget.
        if ioBackend == .metal {
            do {
                if let metalIOService {
                    self.metalReader = try MetalExpertReader(
                        path: layout.path, device: device, service: metalIOService)
                } else {
                    // Direct construction remains useful for focused tests;
                    // Model opens pass the one shared service above.
                    self.metalReader = try MetalExpertReader(
                        path: layout.path, device: device, maximumCommandsInFlight: 4)
                }
            } catch {
                unwind()
                throw error
            }
            self.boundedReader = nil
        } else if useBoundedReader ?? (ProcessInfo.processInfo.environment["STOWAWAY_BOUNDED_IO"] != "0") {
            self.metalReader = nil
            do {
                self.boundedReader = try ParallelExpertReader(
                    path: layout.path,
                    expertStride: Int(layout.expertStride),
                    threads: 4,
                    bypassCache: true)
            } catch {
                unwind()
                throw error
            }
        } else {
            self.metalReader = nil
            self.boundedReader = nil
        }

        self.slotMemory = memory
        self.slotBufferOffsets = bufferOffsets
        self.slotRetired = [Bool](repeating: false, count: slotCount)
        self.slotExpert = [Int](repeating: -1, count: slotCount)
        self.slotLastUse = [Int](repeating: 0, count: slotCount)
        self.slotState = [SlotState](repeating: .empty, count: slotCount)
        self.slotGeneration = [UInt64](repeating: 0, count: slotCount)
        self.slotPinCount = [Int](repeating: 0, count: slotCount)
        self.expertUseCount = [Int](repeating: 0, count: max(1, layout.expertsPerLayer))
        self.expertLoadCount = [Int](repeating: 0, count: max(1, layout.expertsPerLayer))
    }

    deinit {
        close(fd)
    }

    /// One slot's memory, wrapped without a copy in a buffer whose
    /// deallocator releases it: 2 MiB-aligned `malloc` memory by default, an
    /// anonymous mapping (`mapped`) when slots are elastic (see
    /// `elasticSlotsEnabled`).
    private static func allocateSlot(device: MTLDevice, bytes: Int,
                                     mapped: Bool) throws -> SlotMemory {
        let pointer: UnsafeMutableRawPointer
        let release: @Sendable (UnsafeMutableRawPointer, Int) -> Void
        if mapped {
            let mapped = mmap(nil, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0)
            guard let mapped, mapped != MAP_FAILED else {
                throw StreamerError.allocFailed(errno: errno)
            }
            pointer = mapped
            release = { munmap($0, $1) }
        } else {
            var raw: UnsafeMutableRawPointer?
            let result = posix_memalign(&raw, scratchAlignment, bytes)
            guard result == 0, let allocated = raw else {
                throw StreamerError.allocFailed(errno: result)
            }
            pointer = allocated
            release = { pointer, _ in free(pointer) }
        }
        nonisolated(unsafe) let capturedPointer = pointer
        guard let buffer = device.makeBuffer(
            bytesNoCopy: pointer,
            length: bytes,
            options: .storageModeShared,
            deallocator: { _, _ in release(capturedPointer, bytes) })
        else {
            release(pointer, bytes)
            throw StreamerError.bufferWrapFailed
        }
        return SlotMemory(pointer: pointer, buffer: buffer)
    }

    /// The bytes and buffer of a slot a plan holds. A retired slot is never
    /// assigned, so reaching one here is a broken invariant, not a state.
    @inline(__always)
    private func slotPointer(_ slot: Int) -> UnsafeMutableRawPointer {
        slotMemory[slot].pointer!
    }

    @inline(__always)
    private func slotBuffer(_ slot: Int) -> MTLBuffer {
        slotMemory[slot].buffer!
    }

    /// Slots that hold memory and can be assigned: `slotCount` less the
    /// retired ones.
    public var activeSlotCount: Int {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return slotCount - retiredSlotCount
    }

    /// Joins the model's slot residency set: the slots now held join it, and
    /// elastic slots leave and rejoin it as they are retired and restored.
    func attachResidencySet(_ set: ExpertSlotResidencySet) {
        residencySet = set
        set.add(allSlotBuffers)
    }

    /// Elastic slots: retires or restores slots until `count` are retired,
    /// keeping at least `minimumActive` (and never fewer than one) in use.
    /// Returns how many are retired afterwards, which falls short of the
    /// request when too few slots are free to retire (loading or pinned);
    /// the caller asks again later. Without elastic slots, nothing is
    /// retired and this returns 0.
    ///
    /// A slot is retired the way it would be evicted, least valuable first
    /// (empty slots, then by the cache's own eviction order), so giving slots
    /// back costs the fewest hits; its expert leaves the residency table, its
    /// buffer leaves the residency set and its memory is unmapped. Call on the
    /// model's streamer queue, where wiring also runs.
    @discardableResult
    func setRetiredSlots(_ count: Int, minimumActive: Int) -> Int {
        guard elasticSlots else { return 0 }
        let wanted = max(0, min(count, slotCount - max(1, minimumActive)))
        cacheLock.lock()
        let current = retiredSlotCount
        cacheLock.unlock()
        if wanted > current {
            retireSlots(wanted - current)
        } else if wanted < current {
            restoreSlots(current - wanted)
        }
        cacheLock.lock()
        defer { cacheLock.unlock() }
        telemetry?.setActiveSlots(slotCount - retiredSlotCount)
        return retiredSlotCount
    }

    private func retireSlots(_ count: Int) {
        var released: [(pointer: UnsafeMutableRawPointer, buffer: MTLBuffer, wired: Bool)] = []
        cacheLock.lock()
        let candidates = (0..<slotCount)
            .filter { !slotRetired[$0] && slotState[$0] != .loading && slotPinCount[$0] == 0 }
            .sorted { shouldEvictSlot($0, before: $1) }
        for slot in candidates.prefix(count) {
            let memory = slotMemory[slot]
            guard let pointer = memory.pointer, let buffer = memory.buffer else { continue }
            slotGeneration[slot] &+= 1
            if slotExpert[slot] >= 0 {
                publishResidencyUnlocked(expert: slotExpert[slot],
                                         slot: slot,
                                         state: ExpertResidencyEntry.empty,
                                         generation: slotGeneration[slot])
            }
            if slotState[slot] == .resident { statisticsEvictions &+= 1 }
            slotExpert[slot] = -1
            slotState[slot] = .empty
            slotRetired[slot] = true
            retiredSlotCount += 1
            memory.pointer = nil
            memory.buffer = nil
            publishSlotAddressUnlocked(slot: slot)
            released.append((pointer, buffer, memory.isWired))
            memory.isWired = false
        }
        cacheLock.unlock()
        // The buffers go when this pool drains; their deallocators unmap
        // the memory. Nothing else holds them: a plan that used one has
        // finished with it (the slot was neither pinned nor loading).
        autoreleasepool {
            for slot in released where slot.wired { munlock(slot.pointer, poolSlotStride) }
            residencySet?.remove(released.map(\.buffer))
            released.removeAll()
        }
    }

    private func restoreSlots(_ count: Int) {
        var fresh: [SlotMemory] = []
        for _ in 0..<count {
            guard let slot = try? Self.allocateSlot(device: residencyTable.device,
                                                     bytes: poolSlotStride,
                                                     mapped: true) else { break }
            fresh.append(slot)
        }
        guard !fresh.isEmpty else { return }
        if slotsPinned {
            for slot in fresh {
                guard let pointer = slot.pointer else { continue }
                slot.isWired = lockMemory(pointer, poolSlotStride) == 0
            }
            // A refused slot makes this a partial wire: the next pin retries.
            slotsPinned = fresh.allSatisfy(\.isWired)
        }
        let buffers = fresh.compactMap(\.buffer)
        // In the set before the slots can be assigned, so the first plan to
        // use one finds it resident.
        residencySet?.add(buffers)
        cacheLock.lock()
        for slot in 0..<slotCount where slotRetired[slot] {
            guard let next = fresh.popLast() else { break }
            slotMemory[slot].pointer = next.pointer
            slotMemory[slot].buffer = next.buffer
            slotMemory[slot].isWired = next.isWired
            slotRetired[slot] = false
            retiredSlotCount -= 1
            slotExpert[slot] = -1
            slotState[slot] = .empty
            publishSlotAddressUnlocked(slot: slot)
        }
        cacheLock.unlock()
    }

    public func loadExpert(layer: Int, expert: Int) throws
        -> (buffer: MTLBuffer, offset: UInt64, size: UInt64) {
        // K12: slot selection and fill share one critical section so the
        // round-robin path never lands on a slot a concurrent plan reserved
        // (`loading`) and no fill can interleave with another pread.
        cacheLock.lock()
        defer { cacheLock.unlock() }
        var candidate = nextSlot
        var scanned = 0
        while (slotState[candidate] == .loading || slotPinCount[candidate] > 0
               || slotRetired[candidate])
            && scanned < slotCount {
            candidate = (candidate + 1) % slotCount
            scanned += 1
        }
        guard scanned < slotCount else {
            throw ModelError.expertCacheUnplaceable(
                detail: "all \(slotCount) expert-cache slots are loading or pinned")
        }
        nextSlot = (candidate + 1) % slotCount
        return try loadExpertUnlocked(layer: layer, expert: expert, slot: candidate)
    }

    public func loadExpert(layer: Int, expert: Int, slot: Int) throws
        -> (buffer: MTLBuffer, offset: UInt64, size: UInt64) {
        guard slot >= 0 && slot < slotCount else {
            throw StreamerError.slotOutOfRange(slot)
        }
        // K12: the pread fill and the slot bookkeeping share one critical
        // section so a concurrent plan/execute or another load cannot write
        // into this slot while the pread is in flight.
        cacheLock.lock()
        defer { cacheLock.unlock() }
        guard slotState[slot] != .loading, slotPinCount[slot] == 0, !slotRetired[slot] else {
            throw ModelError.expertCacheUnplaceable(
                detail: "expert-cache slot \(slot) is loading, pinned or retired")
        }
        return try loadExpertUnlocked(layer: layer, expert: expert, slot: slot)
    }

    /// Fill `slot` with `expert` and update bookkeeping. Callers hold
    /// `cacheLock`.
    private func loadExpertUnlocked(layer: Int, expert: Int, slot: Int) throws
        -> (buffer: MTLBuffer, offset: UInt64, size: UInt64) {
        let regionOffset = layout.expertOffset(layer: layer, expert: expert)
        // Checked for the same reason: a wrapped sum here would read as "in
        // range" and the pread below would take an offset past the end of the
        // mapped file. With this and the open-time check, every sum in this type
        // that mixes a layout offset with a region is known not to wrap.
        let (regionEnd, regionOverflow) = regionOffset
            .addingReportingOverflow(layout.expertStride)
        guard !regionOverflow, regionEnd <= layout.streamSize else {
            throw StreamerError.offsetOutOfRange(regionOffset)
        }
        slotGeneration[slot] &+= 1
        let previousExpert = slotExpert[slot]
        if previousExpert >= 0 {
            publishResidencyUnlocked(expert: previousExpert,
                                     slot: slot,
                                     state: ExpertResidencyEntry.empty,
                                     generation: slotGeneration[slot])
        }
        slotExpert[slot] = expert
        slotState[slot] = .loading
        publishResidencyUnlocked(expert: expert,
                                 slot: slot,
                                 state: ExpertResidencyEntry.loading,
                                 generation: slotGeneration[slot])
        let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        do {
            try readFull(
                into: slotPointer(slot),
                fileOffset: layout.streamOffset + regionOffset,
                count: Int(layout.expertStride))
            slotState[slot] = .resident
            publishResidencyUnlocked(expert: expert,
                                     slot: slot,
                                     state: ExpertResidencyEntry.resident,
                                     generation: slotGeneration[slot])
            slotLastUse[slot] = useClock
            recordSuccessfulLoadsUnlocked(
                experts: [expert], elapsedNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started)
        } catch {
            slotState[slot] = .empty
            slotExpert[slot] = -1
            publishResidencyUnlocked(expert: expert,
                                     slot: slot,
                                     state: ExpertResidencyEntry.empty,
                                     generation: slotGeneration[slot])
            throw error
        }
        return (slotBuffer(slot), slotBufferOffsets[slot], layout.expertStride)
    }

    public func loadExpertsCached(experts: [Int]) throws
        -> [(buffer: MTLBuffer, offset: UInt64, size: UInt64)] {
        try executeExpertCachePlan(planExpertsCached(experts: experts))
    }

    public func planExpertsCached(experts: [Int],
                                  layer: Int = 0,
                                  avoidingSlots: Set<Int> = [],
                                  prefetched: [Int: UnsafeMutableRawPointer] = [:],
                                  accountingExperts: [Int]? = nil,
                                  isDecodeStep: Bool = false,
                                  skipDecodeAccounting: Bool = false) throws
        -> ExpertCachePlan {
        guard let plan = makeExpertCachePlan(layer: layer,
                                             experts: experts,
                                             avoidingSlots: avoidingSlots,
                                             prefetched: prefetched,
                                             accountingExperts: accountingExperts,
                                             isDecodeStep: isDecodeStep,
                                             skipDecodeAccounting: skipDecodeAccounting) else {
            // K10: config-triggered placement failure (too few slots for the
            // requested expert set) is recoverable — throw instead of
            // crashing; the runner already handles thrown errors.
            throw ModelError.expertCacheUnplaceable(
                detail: "\(experts.count) experts do not fit in \(slotCount) cache slots (policy \(cachePolicy.rawValue), avoiding \(avoidingSlots.count) slots)")
        }
        return plan
    }

    public func planExpertsCachedIfPossible(experts: [Int],
                                            layer: Int = 0,
                                            avoidingSlots: Set<Int> = [],
                                            prefetched: [Int: UnsafeMutableRawPointer] = [:],
                                            accountingExperts: [Int]? = nil,
                                            isDecodeStep: Bool = false)
        -> ExpertCachePlan? {
        makeExpertCachePlan(layer: layer, experts: experts, avoidingSlots: avoidingSlots,
                             prefetched: prefetched, accountingExperts: accountingExperts,
                             isDecodeStep: isDecodeStep)
    }

    private func selectEvictableSlotsUnlocked(needed: Int, reserved: [Bool]) -> [Int]? {
        guard needed > 0 else { return [] }
        if needed == 1 {
            var best = -1
            for slot in 0..<slotCount
                where !reserved[slot] && slotState[slot] != .loading && slotPinCount[slot] == 0 {
                if best < 0 || shouldEvictSlot(slot, before: best) {
                    best = slot
                }
            }
            return best >= 0 ? [best] : nil
        }
        var evictable: [Int] = []
        evictable.reserveCapacity(slotCount)
        for slot in 0..<slotCount
            where !reserved[slot] && slotState[slot] != .loading && slotPinCount[slot] == 0 {
            evictable.append(slot)
        }
        guard needed <= evictable.count else { return nil }
        evictable.sort { shouldEvictSlot($0, before: $1) }
        return evictable
    }

    private func updateCacheAccountingUnlocked(experts: [Int],
                                               assignedSlots: [Int],
                                               accountingExperts: [Int]?,
                                               isDecodeStep: Bool,
                                               skipDecodeAccounting: Bool = false,
                                               clock: Int) {
        if skipDecodeAccounting {
            // Exact rollback replay: refresh LRU recency on accessed slots
            // without double-counting Ghost-LFU weights or LFU decay steps.
            for slot in assignedSlots where slot >= 0 {
                slotLastUse[slot] = clock
            }
            return
        }
        if isDecodeStep, lfuDecay {
            decodeStepCount &+= 1
            if (decodeStepCount & 255) == 0 {
                for i in expertUseCount.indices { expertUseCount[i] >>= 1 }
            }
        }
        if isDecodeStep, ghostLFU {
            let tracked = accountingExperts ?? experts
            for (rank, expert) in tracked.enumerated()
                where expert >= 0 && expert < expertUseCount.count {
                expertUseCount[expert] &+= TempoTuning.rankWeight(rank)
            }
            if accountingExperts != nil, experts.count < tracked.count {
                // Multi-row callers (e.g. DFlash pass) pass only newly-seen
                // experts in `experts`, omitting hits already started by an
                // earlier row; refresh `slotLastUse` for every live slot in
                // `tracked` so LRU tie-breaking matches row-by-row decode.
                for slot in 0..<slotCount
                    where (slotState[slot] == .resident || slotState[slot] == .loading)
                        && tracked.contains(slotExpert[slot]) {
                    slotLastUse[slot] = clock
                }
            } else {
                for index in experts.indices {
                    let slot = assignedSlots[index]
                    guard slot >= 0 else { continue }
                    if accountingExperts == nil || tracked.contains(experts[index]) {
                        slotLastUse[slot] = clock
                    }
                }
            }
            return
        }
        for expert in experts where expert >= 0 && expert < expertUseCount.count {
            expertUseCount[expert] &+= 1
        }
        for slot in assignedSlots where slot >= 0 {
            slotLastUse[slot] = clock
        }
    }

    /// Records rank-weighted Ghost-LFU usage and LRU recency for a decode step
    /// whose effective experts were already served from resident slots (e.g. a
    /// DFlash pass row or a GPU-selected fast-path visit). When `executedCount`
    /// is positive, plan/hit counters are updated to match `makeExpertCachePlan`.
    public func recordDecodeRouteUsage(experts: [Int],
                                       executedExperts: [Int]? = nil,
                                       executedCount: Int = 0,
                                       skipDecodeAccounting: Bool = false) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if executedCount > 0 {
            statisticsPlans &+= 1
            statisticsRequestedExperts &+= UInt64(executedCount)
            statisticsHits &+= UInt64(executedCount)
            telemetry?.noteLookups(hits: executedCount, misses: 0)
        }
        guard !experts.isEmpty || !(executedExperts?.isEmpty ?? true) else { return }
        useClock &+= 1
        let clock = useClock
        if skipDecodeAccounting {
            let touched = executedExperts ?? experts
            for slot in 0..<slotCount
                where (slotState[slot] == .resident || slotState[slot] == .loading)
                    && touched.contains(slotExpert[slot]) {
                slotLastUse[slot] = clock
            }
            return
        }
        if lfuDecay {
            decodeStepCount &+= 1
            if (decodeStepCount & 255) == 0 {
                for i in expertUseCount.indices { expertUseCount[i] >>= 1 }
            }
        }
        if ghostLFU {
            for (rank, expert) in experts.enumerated()
                where expert >= 0 && expert < expertUseCount.count {
                expertUseCount[expert] &+= TempoTuning.rankWeight(rank)
            }
            for slot in 0..<slotCount
                where (slotState[slot] == .resident || slotState[slot] == .loading)
                    && experts.contains(slotExpert[slot]) {
                slotLastUse[slot] = clock
            }
            return
        }
        let counted = executedExperts ?? experts
        for expert in counted where expert >= 0 && expert < expertUseCount.count {
            expertUseCount[expert] &+= 1
        }
        for slot in 0..<slotCount
            where (slotState[slot] == .resident || slotState[slot] == .loading)
                && counted.contains(slotExpert[slot]) {
            slotLastUse[slot] = clock
        }
    }

    /// Adopts already-completed prefetch buffers into evictable slots while
    /// avoiding any slot currently read by an in-flight GPU fast-path command.
    @discardableResult
    public func adoptPrefetchedExperts(_ prefetched: [Int: UnsafeMutableRawPointer],
                                       avoidingExperts: [Int] = []) -> Int {
        guard !prefetched.isEmpty else { return 0 }
        cacheLock.lock()
        defer { cacheLock.unlock() }
        var reserved = [Bool](repeating: false, count: slotCount)
        for slot in 0..<slotCount
            where slotState[slot] == .loading || slotRetired[slot] || slotPinCount[slot] > 0
                || (slotState[slot] == .resident && avoidingExperts.contains(slotExpert[slot])) {
            reserved[slot] = true
        }
        var toAdopt: [(expert: Int, src: UnsafeMutableRawPointer)] = []
        toAdopt.reserveCapacity(prefetched.count)
        for (expert, src) in prefetched where expert >= 0 && expert < layout.expertsPerLayer {
            let alreadyPresent = (0..<slotCount).contains {
                (slotState[$0] == .resident || slotState[$0] == .loading) && slotExpert[$0] == expert
            }
            if !alreadyPresent {
                toAdopt.append((expert: expert, src: src))
            }
        }
        guard !toAdopt.isEmpty,
              let victims = selectEvictableSlotsUnlocked(needed: toAdopt.count, reserved: reserved)
        else { return 0 }
        let bytes = Int(layout.expertStride)
        let clock = useClock
        for (idx, item) in toAdopt.enumerated() {
            let slot = victims[idx]
            guard let dst = slotMemory[slot].pointer else { continue }
            if slotState[slot] == .resident, slotExpert[slot] >= 0 {
                slotGeneration[slot] &+= 1
                publishResidencyUnlocked(expert: slotExpert[slot], slot: slot,
                                         state: ExpertResidencyEntry.empty,
                                         generation: slotGeneration[slot])
                statisticsEvictions &+= 1
            }
            memcpy(dst, item.src, bytes)
            slotGeneration[slot] &+= 1
            slotExpert[slot] = item.expert
            slotState[slot] = .resident
            slotLastUse[slot] = clock
            publishResidencyUnlocked(expert: item.expert, slot: slot,
                                     state: ExpertResidencyEntry.resident,
                                     generation: slotGeneration[slot])
        }
        return toAdopt.count
    }

    private func makeExpertCachePlan(layer: Int,
                                     experts: [Int],
                                     avoidingSlots rawAvoidingSlots: Set<Int>,
                                     prefetched: [Int: UnsafeMutableRawPointer],
                                     accountingExperts: [Int]? = nil,
                                     isDecodeStep: Bool = false,
                                     skipDecodeAccounting: Bool = false)
        -> ExpertCachePlan? {
        // K10: too few slots for the requested expert set is a recoverable
        // placement failure, not a programming error, and both entry points are
        // already built to handle it -- `planExpertsCached` turns nil into
        // `expertCacheUnplaceable`, and `planExpertsCachedIfPossible` returns
        // nil, which the prefill tile scheduler reads as "no plan available"
        // and falls back on. A trap here aborted the process instead, on a
        // user-selectable configuration: `--expert-cache-slots 8` against
        // Qwen3.8-Flash-Next, which routes top-10 experts, whose prefill tiles
        // can carry up to 16 live experts.
        guard experts.count <= slotCount else { return nil }
        let avoidingSlots = Set(rawAvoidingSlots.filter { $0 >= 0 && $0 < slotCount })

        cacheLock.lock()
        defer { cacheLock.unlock() }

        let clock = useClock + 1
        var assignedSlots = [Int](repeating: -1, count: experts.count)
        var reserved = [Bool](repeating: false, count: slotCount)
        // Loading slots are not valid hits and cannot be reassigned; retired
        // slots hold no memory and are never assigned.
        for slot in 0..<slotCount where slotState[slot] == .loading || slotRetired[slot] {
            reserved[slot] = true
        }

        for index in experts.indices {
            for slot in 0..<slotCount
                where !reserved[slot] && slotState[slot] == .resident
                    && slotExpert[slot] == experts[index] {
                assignedSlots[index] = slot
                reserved[slot] = true
                break
            }
        }
        for slot in avoidingSlots where !reserved[slot] {
            reserved[slot] = true
        }

        let candidateMisses = experts.indices.filter { assignedSlots[$0] == -1 }
        guard let evictable = selectEvictableSlotsUnlocked(
            needed: candidateMisses.count, reserved: reserved) else { return nil }

        useClock = clock
        updateCacheAccountingUnlocked(
            experts: experts,
            assignedSlots: assignedSlots,
            accountingExperts: accountingExperts,
            isDecodeStep: isDecodeStep,
            skipDecodeAccounting: skipDecodeAccounting,
            clock: clock)
        var misses: [Int] = []
        var adoptedPrefetches: [Int] = []
        for (offset, index) in candidateMisses.enumerated() {
            let slot = evictable[offset]
            if slotState[slot] == .resident { statisticsEvictions &+= 1 }
            let previousExpert = slotExpert[slot]
            assignedSlots[index] = slot
            reserved[slot] = true
            slotGeneration[slot] &+= 1
            slotExpert[slot] = experts[index]
            slotLastUse[slot] = clock
            slotState[slot] = .loading
            if previousExpert >= 0 {
                publishResidencyUnlocked(expert: previousExpert,
                                         slot: slot,
                                         state: ExpertResidencyEntry.empty,
                                         generation: slotGeneration[slot])
            }
            publishResidencyUnlocked(expert: experts[index],
                                     slot: slot,
                                     state: ExpertResidencyEntry.loading,
                                     generation: slotGeneration[slot])
            if let source = prefetched[experts[index]] {
                memcpy(slotPointer(slot), source, Int(layout.expertStride))
                slotState[slot] = .resident
                publishResidencyUnlocked(expert: experts[index],
                                         slot: slot,
                                         state: ExpertResidencyEntry.resident,
                                         generation: slotGeneration[slot])
                adoptedPrefetches.append(experts[index])
            } else {
                misses.append(index)
            }
        }

        recordPrefetchAdoptionsUnlocked(adoptedPrefetches)

        statisticsPlans &+= 1
        statisticsRequestedExperts &+= UInt64(experts.count)
        statisticsHits &+= UInt64(experts.count - misses.count)
        statisticsMisses &+= UInt64(misses.count)
        telemetry?.noteLookups(hits: experts.count - misses.count, misses: misses.count)
        statisticsPeakLoadingSlots = max(
            statisticsPeakLoadingSlots,
            slotState.count(where: { $0 == .loading }))

        return ExpertCachePlan(
            experts: experts,
            assignedSlots: assignedSlots,
            assignedGenerations: assignedSlots.map { slotGeneration[$0] },
            misses: misses,
            hits: experts.count - misses.count,
            layer: layer)
    }

    public func executeExpertCachePlan(_ plan: ExpertCachePlan) throws
        -> [(buffer: MTLBuffer, offset: UInt64, size: UInt64)] {
        precondition(plan.experts.count <= slotCount,
                     "expert cache plan exceeds slot count")
        precondition(plan.assignedSlots.count == plan.experts.count,
                     "expert cache plan slot count mismatch")
        precondition(plan.assignedGenerations.count == plan.experts.count,
                     "expert cache plan generation count mismatch")

        let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        var succeeded = false
        defer {
            finishPlanExecution(
                plan,
                succeeded: succeeded,
                elapsedNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started)
        }

        if !plan.misses.isEmpty {
            if let metalReader {
                try executeMetalReads(plan, reader: metalReader)
            } else if let boundedReader {
                try executeBoundedReads(plan, reader: boundedReader)
            } else {
                // Always parallel when there is more than one miss: the
                // serial alternative (STOWAWAY_PARALLEL_IO=0) measured a wash
                // (+0.4%, 2/3) and is gone.
                try executeCachedPreads(plan, parallel: plan.misses.count > 1)
            }
            try markPlanMissesResident(plan)
        }

        succeeded = true
        return expertCachePlanBuffers(plan)
    }

    /// Submits the plan to the persistent storage service and returns before
    /// any read has to complete. Reserved generations are already pinned by
    /// the caller, so the destination pointers remain valid for the operation.
    public func beginExpertCachePlan(
        _ plan: ExpertCachePlan,
        eventDriven: Bool = false
    ) throws -> ExpertLoadOperation {
        let token: ExpertIOCompletionToken?
        if eventDriven {
            guard let eventCoordinator else {
                throw ModelError.internalInconsistency(
                    detail: "event-driven expert I/O requested without a shared event")
            }
            token = try eventCoordinator.reserve()
        } else {
            token = nil
        }
        guard !plan.misses.isEmpty else {
            let operation = ExpertLoadOperation(
                completionToken: token,
                eventCoordinator: eventCoordinator,
                backendSignalsEvent: false)
            operation.finish(.success(()))
            return operation
        }
        if let metalReader {
            if eventDriven {
                return try beginEventDrivenMetalReads(
                    plan, reader: metalReader, token: token)
            }
            let operation = ExpertLoadOperation(
                completionToken: token,
                eventCoordinator: eventCoordinator,
                backendSignalsEvent: false)
            operation.markInFlight()
            let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            do {
                try beginMetalReads(
                    plan,
                    reader: metalReader,
                    // A native MTLIO signal cross-queued with a waiting compute
                    // buffer deadlocked on the qualification M3. Keep Metal I/O
                    // nonblocking, but bridge its completion handler through
                    // the same proven coordinator used by bounded pread.
                    completionToken: nil) { [self, operation] result in
                        switch result {
                        case .success:
                            do {
                                try markPlanMissesResident(plan)
                                finishPlanExecution(
                                    plan,
                                    succeeded: true,
                                    elapsedNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started)
                                operation.finish(.success(()))
                            } catch {
                                finishPlanExecution(
                                    plan,
                                    succeeded: false,
                                    elapsedNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started)
                                operation.finish(.failure(error))
                            }
                        case .failure(let error):
                            finishPlanExecution(
                                plan,
                                succeeded: false,
                                elapsedNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started)
                            operation.finish(.failure(error))
                        }
                    }
            } catch {
                finishPlanExecution(plan, succeeded: false, elapsedNanos: 0)
                operation.finish(.failure(error))
            }
            return operation
        }
        let operation = ExpertLoadOperation(
            completionToken: token,
            eventCoordinator: eventCoordinator,
            backendSignalsEvent: false)
        ExpertIOScheduler.shared.submit { [self, operation] in
            operation.markInFlight()
            do {
                _ = try executeExpertCachePlan(plan)
                operation.finish(.success(()))
            } catch {
                operation.finish(.failure(error))
            }
        }
        return operation
    }

    private func beginEventDrivenMetalReads(
        _ plan: ExpertCachePlan,
        reader: MetalExpertReader,
        token: ExpertIOCompletionToken?
    ) throws -> ExpertLoadOperation {
        guard let token,
              let stagingLease = metalStagingPool?.tryAcquire(count: plan.misses.count)
        else {
            throw ModelError.internalInconsistency(
                detail: "event-driven Metal I/O staging ring is unavailable")
        }
        let transfer = try makeMetalStagingTransfer(plan: plan, stagingLease: stagingLease)
        let operation = ExpertLoadOperation(
            completionToken: token,
            eventCoordinator: eventCoordinator,
            // MTLIO writes the status word and signals the event in command
            // order. Its handler records terminal state but never wakes the
            // decode task to encode a fixup.
            backendSignalsEvent: true,
            metalStagingTransfer: transfer,
            requiresGPUFinalization: true)
        operation.markInFlight()
        let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        do {
            try beginMetalReads(
                plan,
                reader: reader,
                destinations: stagingLease.buffers,
                destinationOffsets: [Int](repeating: 0, count: stagingLease.buffers.count),
                completionToken: token) { [self, operation] result in
                    switch result {
                    case .success:
                        // Cache slots remain LOADING. The runner publishes
                        // RESIDENT only after its event-gated blit completes.
                        finishPlanExecution(
                            plan,
                            succeeded: true,
                            elapsedNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started)
                        operation.finish(.success(()))
                    case .failure(let error):
                        finishPlanExecution(
                            plan,
                            succeeded: false,
                            elapsedNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started)
                        operation.finish(.failure(error))
                    }
                }
        } catch {
            finishPlanExecution(plan, succeeded: false, elapsedNanos: 0)
            operation.releaseStagingTransfer()
            operation.finish(.failure(error))
        }
        return operation
    }

    private func executeMetalReads(_ plan: ExpertCachePlan,
                                   reader: MetalExpertReader) throws {
        var offsets: [UInt64] = []
        var destinations: [MTLBuffer] = []
        offsets.reserveCapacity(plan.misses.count)
        destinations.reserveCapacity(plan.misses.count)
        for index in plan.misses {
            offsets.append(try fileOffset(plan: plan, index: index))
            destinations.append(slotBuffer(plan.assignedSlots[index]))
        }
        try reader.fetch(
            offsets: offsets,
            into: destinations,
            byteCount: Int(layout.expertStride),
            destinationOffsets: plan.misses.map {
                Int(slotBufferOffsets[plan.assignedSlots[$0]])
            })
    }

    private func beginMetalReads(
        _ plan: ExpertCachePlan,
        reader: MetalExpertReader,
        destinations explicitDestinations: [MTLBuffer]? = nil,
        destinationOffsets explicitDestinationOffsets: [Int]? = nil,
        completionToken: ExpertIOCompletionToken?,
        completion: @escaping @Sendable (Result<Void, any Error>) -> Void
    ) throws {
        var offsets: [UInt64] = []
        var destinations: [MTLBuffer] = []
        offsets.reserveCapacity(plan.misses.count)
        destinations.reserveCapacity(plan.misses.count)
        for index in plan.misses {
            offsets.append(try fileOffset(plan: plan, index: index))
            destinations.append(slotBuffer(plan.assignedSlots[index]))
        }
        let finalDestinations = explicitDestinations ?? destinations
        let finalDestinationOffsets = explicitDestinationOffsets ?? plan.misses.map {
            Int(slotBufferOffsets[plan.assignedSlots[$0]])
        }
        try reader.beginFetch(
            offsets: offsets,
            into: finalDestinations,
            byteCount: Int(layout.expertStride),
            destinationOffsets: finalDestinationOffsets,
            completionToken: completionToken,
            completion: completion)
    }

    private func makeMetalStagingTransfer(
        plan: ExpertCachePlan,
        stagingLease: MetalExpertStagingLease
    ) throws -> MetalExpertStagingTransfer {
        var destinations: [MTLBuffer] = []
        var destinationOffsets: [Int] = []
        destinations.reserveCapacity(plan.misses.count)
        destinationOffsets.reserveCapacity(plan.misses.count)
        for index in plan.misses {
            let slot = plan.assignedSlots[index]
            guard slot >= 0, slot < slotCount else {
                stagingLease.release()
                throw ModelError.internalInconsistency(
                    detail: "Metal I/O staging transfer references an invalid cache slot")
            }
            destinations.append(slotBuffer(slot))
            destinationOffsets.append(Int(slotBufferOffsets[slot]))
        }
        return MetalExpertStagingTransfer(
            lease: stagingLease,
            destinations: destinations,
            destinationOffsets: destinationOffsets,
            byteCount: Int(layout.expertStride))
    }

    private func executeBoundedReads(_ plan: ExpertCachePlan,
                                     reader: ParallelExpertReader) throws {
        var offsets: [UInt64] = []
        var destinations: [UnsafeMutableRawPointer] = []
        offsets.reserveCapacity(plan.misses.count)
        destinations.reserveCapacity(plan.misses.count)
        for index in plan.misses {
            offsets.append(try fileOffset(plan: plan, index: index))
            destinations.append(slotPointer(plan.assignedSlots[index]))
        }
        let missCount = UInt32(plan.misses.count)
        let bytesKiB = UInt32((UInt64(plan.misses.count) * layout.expertStride) / 1024)
        CausalProfiler.recordGlobal(.nvmePreadStart,
                                    layer: UInt32(diagnosticLayerIndex),
                                    aux0: missCount, aux1: bytesKiB)
        defer {
            CausalProfiler.recordGlobal(.nvmePreadEnd,
                                        layer: UInt32(diagnosticLayerIndex),
                                        aux0: missCount, aux1: bytesKiB)
        }
        try reader.fetch(offsets: offsets, into: destinations)
    }

    private func executeCachedPreads(_ plan: ExpertCachePlan,
                                     parallel: Bool) throws {
        let missCount = UInt32(plan.misses.count)
        let bytesKiB = UInt32((UInt64(plan.misses.count) * layout.expertStride) / 1024)
        CausalProfiler.recordGlobal(.nvmePreadStart,
                                    layer: UInt32(diagnosticLayerIndex),
                                    aux0: missCount, aux1: bytesKiB)
        defer {
            CausalProfiler.recordGlobal(.nvmePreadEnd,
                                        layer: UInt32(diagnosticLayerIndex),
                                        aux0: missCount, aux1: bytesKiB)
        }
        if parallel {
            let firstError = Mutex<Error?>(nil)
            // Not `concurrentPerform`: this runs on ExpertIOScheduler's fixed
            // worker threads, where a blocking fan-out can starve GCD.
            parallelFor(iterations: plan.misses.count) { offset in
                do {
                    try readPlanMiss(plan, index: plan.misses[offset])
                } catch {
                    firstError.withLock { if $0 == nil { $0 = error } }
                }
            }
            if let error = firstError.withLock({ $0 }) { throw error }
            return
        }
        for index in plan.misses { try readPlanMiss(plan, index: index) }
    }

    private func readPlanMiss(_ plan: ExpertCachePlan, index: Int) throws {
        try readFull(
            into: slotPointer(plan.assignedSlots[index]),
            fileOffset: try fileOffset(plan: plan, index: index),
            count: Int(layout.expertStride))
    }

    private func fileOffset(plan: ExpertCachePlan, index: Int) throws -> UInt64 {
        let regionOffset = layout.expertOffset(
            layer: plan.layer,
            expert: plan.experts[index])
        // Checked for the same reason: a wrapped sum here would read as "in
        // range" and the pread below would take an offset past the end of the
        // mapped file. With this and the open-time check, every sum in this type
        // that mixes a layout offset with a region is known not to wrap.
        let (regionEnd, regionOverflow) = regionOffset
            .addingReportingOverflow(layout.expertStride)
        guard !regionOverflow, regionEnd <= layout.streamSize else {
            throw StreamerError.offsetOutOfRange(regionOffset)
        }
        return layout.streamOffset + regionOffset
    }

    public func expertCachePlanBuffers(_ plan: ExpertCachePlan)
        -> [(buffer: MTLBuffer, offset: UInt64, size: UInt64)] {
        precondition(plan.assignedSlots.count == plan.experts.count,
                     "expert cache plan slot count mismatch")
        return plan.assignedSlots.map { slot in
            (slotBuffer(slot), slotBufferOffsets[slot], layout.expertStride)
        }
    }

    /// Every slot buffer held now (retired slots hold none), for the model's
    /// slot residency set.
    var allSlotBuffers: [MTLBuffer] {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return slotMemory.compactMap(\.buffer)
    }

    /// Returns any non-retired slot buffer and offset for safe fault-fallback
    /// argument-buffer population when a single-CB layer aborts on I/O error.
    var firstAvailableSlotBuffer: (buffer: MTLBuffer, offset: Int)? {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        for slot in 0..<slotCount where !slotRetired[slot] {
            if let buffer = slotMemory[slot].buffer {
                return (buffer, Int(slotBufferOffsets[slot]))
            }
        }
        return nil
    }

    public func expertResidencyResources() -> ExpertResidencyResources {
        ExpertResidencyResources(
            table: residencyTable,
            slotAddresses: slotAddressTable,
            slotCount: slotCount,
            poolSlotStride: UInt64(poolSlotStride),
            expertStride: layout.expertStride,
            expertCount: layout.expertsPerLayer)
    }

    public func residencyEntry(expert: Int) -> ExpertResidencyEntry {
        precondition(expert >= 0 && expert < layout.expertsPerLayer)
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return residencyTable.contents()
            .bindMemory(to: ExpertResidencyEntry.self,
                        capacity: layout.expertsPerLayer)[expert]
    }

    public func adviseExpertCachePlanMisses(_ plan: ExpertCachePlan) -> ExpertIOAdviceResult {
        let experts = plan.misses.map { plan.experts[$0] }
        return adviseRanges(expertAdviceRanges(experts: experts, layer: plan.layer),
                            requested: experts.count)
    }

    public func adviseExperts(experts: [Int]) -> ExpertIOAdviceResult {
        adviseRanges(expertAdviceRanges(experts: experts, layer: 0), requested: experts.count)
    }

    public func adviseExpertMisses(experts: [Int]) -> ExpertIOAdviceResult {
        cacheLock.lock()
        let misses = experts.filter { expert in
            !slotExpert.indices.contains { slot in
                slotState[slot] == .resident && slotExpert[slot] == expert
            }
        }
        cacheLock.unlock()
        return adviseRanges(expertAdviceRanges(experts: misses, layer: 0), requested: misses.count)
    }

    static func coalescedAdjacentAdviceRanges(_ ranges: [(offset: UInt64, count: UInt64)])
        -> [(offset: UInt64, count: UInt64)] {
        let sorted = ranges.filter { $0.count > 0 }.sorted {
            $0.offset == $1.offset ? $0.count < $1.count : $0.offset < $1.offset
        }
        var result: [(offset: UInt64, count: UInt64)] = []
        for range in sorted {
            guard var last = result.popLast() else {
                result.append(range)
                continue
            }
            // K28: checked arithmetic — a wrapping `&+` could merge two
            // huge ranges into a nonsense span. On overflow keep the ranges
            // separate (the merge is an optimization, never a correctness
            // requirement).
            let (lastEnd, lastOverflow) = last.offset.addingReportingOverflow(last.count)
            let (rangeEnd, rangeOverflow) = range.offset.addingReportingOverflow(range.count)
            if lastOverflow || rangeOverflow {
                result.append(last)
                result.append(range)
                continue
            }
            if range.offset <= lastEnd {
                last.count = max(lastEnd, rangeEnd) - last.offset
                result.append(last)
            } else {
                result.append(last)
                result.append(range)
            }
        }
        return result
    }

    /// Zero the LFU use counts, keeping the slots and their contents. Called
    /// at the prefill-to-decode transition: a prefill chunk plans every
    /// expert it touches hundreds of times, so the leftovers outrank any
    /// expert decode has used once or twice and decode cannot evict them.
    /// With the counts zeroed, ties fall to LRU order and decode's own
    /// working set takes the slots within a few tokens.
    public func resetExpertUseCounts() {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        for i in expertUseCount.indices { expertUseCount[i] = 0 }
    }

    /// While set, slots used since this point are evicted last (see
    /// `beginChunkRetention`).
    private var chunkRetentionStart: Int?

    /// Until `endChunkRetention`, prefer evicting experts this prefill chunk
    /// has not used: a looped layer is visited again within the chunk.
    public func beginChunkRetention() {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        chunkRetentionStart = useClock + 1
    }

    /// Short-prompt L1 shielding (`STOWAWAY_SHORT_PREFILL_SHIELD=0` opts out):
    /// during an unstaged short-prompt prefill (`t < minimumChunkTokens`),
    /// protects the top prompt-selected experts in each layer from being
    /// evicted by low-frequency tail tiles before Decode Token 1 completes.
    public static let shortPrefillShieldEnabled =
        ProcessInfo.processInfo.environment["STOWAWAY_SHORT_PREFILL_SHIELD"] != "0"

    private var shortPrefillShield: Set<Int> = []

    public func beginShortPrefillShield(experts: Set<Int>) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        shortPrefillShield = experts
    }

    public func endShortPrefillShield() {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        shortPrefillShield.removeAll(keepingCapacity: true)
    }

    public func endChunkRetention() {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        chunkRetentionStart = nil
    }

    private func shouldEvictSlot(_ lhs: Int, before rhs: Int) -> Bool {
        let lhsExpert = slotExpert[lhs]
        let rhsExpert = slotExpert[rhs]
        if !shortPrefillShield.isEmpty {
            if lhsExpert < 0 || rhsExpert < 0 {
                return lhsExpert < rhsExpert
            }
            let lhsShielded = shortPrefillShield.contains(lhsExpert)
            let rhsShielded = shortPrefillShield.contains(rhsExpert)
            if lhsShielded != rhsShielded { return rhsShielded }
        }
        if cachePolicy == .lru {
            return slotLastUse[lhs] < slotLastUse[rhs]
        }
        if let start = chunkRetentionStart {
            let lhsUsed = slotLastUse[lhs] >= start
            let rhsUsed = slotLastUse[rhs] >= start
            if lhsUsed != rhsUsed { return rhsUsed }
        }
        if lhsExpert < 0 || rhsExpert < 0 {
            return lhsExpert < rhsExpert
        }
        let lhsCount = lhsExpert < expertUseCount.count ? expertUseCount[lhsExpert] : 0
        let rhsCount = rhsExpert < expertUseCount.count ? expertUseCount[rhsExpert] : 0
        if lhsCount != rhsCount { return lhsCount < rhsCount }
        return slotLastUse[lhs] < slotLastUse[rhs]
    }

    func pin(_ plan: ExpertCachePlan) throws -> ExpertCacheLease {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        guard plan.assignedSlots.count == plan.experts.count,
              plan.assignedGenerations.count == plan.experts.count else {
            throw ModelError.internalInconsistency(
                detail: "cannot pin an incomplete expert-cache plan")
        }
        for index in plan.experts.indices {
            let slot = plan.assignedSlots[index]
            guard slot >= 0, slot < slotCount,
                  slotGeneration[slot] == plan.assignedGenerations[index],
                  slotExpert[slot] == plan.experts[index],
                  slotState[slot] != .empty else {
                throw ModelError.internalInconsistency(
                    detail: "expert-cache plan became stale before GPU pin")
            }
        }
        for slot in plan.assignedSlots { slotPinCount[slot] &+= 1 }
        return ExpertCacheLease(
            streamer: self,
            slots: plan.assignedSlots,
            generations: plan.assignedGenerations)
    }

    fileprivate func unpin(slots: [Int], generations: [UInt64]) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        for (slot, generation) in zip(slots, generations)
            where slot >= 0 && slot < slotCount && slotGeneration[slot] == generation {
            precondition(slotPinCount[slot] > 0, "expert-cache slot pin underflow")
            slotPinCount[slot] -= 1
        }
    }

    public func statistics() -> ExpertStreamingStatistics {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return ExpertStreamingStatistics(
            plans: statisticsPlans,
            requestedExperts: statisticsRequestedExperts,
            hits: statisticsHits,
            misses: statisticsMisses,
            bytesRead: statisticsBytesRead,
            readOperations: statisticsReadOperations,
            evictions: statisticsEvictions,
            reloads: statisticsReloads,
            loadBatches: statisticsLoadBatches,
            totalLoadNanos: statisticsTotalLoadNanos,
            maximumLoadNanos: statisticsMaximumLoadNanos,
            latencyHistogram: statisticsLatencyHistogram,
            residentSlots: slotState.count(where: { $0 == .resident }),
            loadingSlots: slotState.count(where: { $0 == .loading }),
            pinnedSlots: slotPinCount.count(where: { $0 > 0 }),
            peakLoadingSlots: statisticsPeakLoadingSlots)
    }

    /// A stable snapshot of authoritative cache entries. Loading slots are
    /// intentionally omitted: their bytes must not be consumed or treated as
    /// available by a predictor until a successful demand load publishes them.
    /// Diagnostic and policy code use this before a cache plan reserves slots.
    public func residentExperts() -> [Int] {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return zip(slotExpert, slotState).compactMap { expert, state in
            state == .resident && expert >= 0 ? expert : nil
        }.sorted()
    }

    /// Populates `mask[e] = true` for every currently resident expert without
    /// sorting or heap-allocating a `Set<Int>`.
    public func copyResidentMask(into mask: inout [Bool]) {
        let count = layout.expertsPerLayer
        if mask.count != count {
            mask = [Bool](repeating: false, count: count)
        } else {
            for i in 0..<count { mask[i] = false }
        }
        cacheLock.lock()
        defer { cacheLock.unlock() }
        for slot in 0..<slotCount where slotState[slot] == .resident {
            let expert = slotExpert[slot]
            if expert >= 0 && expert < count {
                mask[expert] = true
            }
        }
    }

    /// Seeds cache slots directly from already-read `PrefillExpertStager`
    /// buffers (0 extra SSD reads) using recency- and rank-weighted prompt
    /// scores, and softly seeds `expertUseCount` to ~16 decode tokens' worth
    /// so early decode starts warm without locking out later adaptation.
    @discardableResult
    public func seedFromPrefill(scores: [Double],
                                sumRecency: Double,
                                stagedPointers: [Int: UnsafeMutableRawPointer]) -> Int {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        guard chunkRetentionStart == nil else { return 0 }
        let seedableSlots = (0..<slotCount).filter {
            !slotRetired[$0] && slotState[$0] != .loading && slotPinCount[$0] == 0
        }
        guard !seedableSlots.isEmpty else { return 0 }
        var residentSlot: [Int: Int] = [:]
        residentSlot.reserveCapacity(seedableSlots.count)
        for slot in seedableSlots where slotState[slot] == .resident && slotExpert[slot] >= 0 {
            residentSlot[slotExpert[slot]] = slot
        }
        let numExperts = layout.expertsPerLayer
        func promptScore(_ e: Int) -> Double {
            e >= 0 && e < scores.count ? scores[e] : 0
        }
        // Measure overlap between existing residents and this prompt's top-S
        // experts. On cold start or topic switches (overlap <= 0.50), seed
        // purely from the new prompt. On same-topic / multi-turn repeats
        // (overlap > 0.50), blend decayed prior decode counts (up to 12 tokens'
        // worth vs 16 for the prompt) so recent assistant-reply experts survive.
        var promptOrder = Array(0..<numExperts)
        promptOrder.sort { a, b in
            let sa = promptScore(a), sb = promptScore(b)
            return sa != sb ? sa > sb : a < b
        }
        let promptTopSet = Set(promptOrder.prefix(seedableSlots.count))
        let overlapCount = residentSlot.keys.count(where: { promptTopSet.contains($0) })
        let overlap = Double(overlapCount) / Double(seedableSlots.count)
        let priorSum = expertUseCount.reduce(0, +)
        let priorTokens: Double = (priorSum > 0 && overlap > 0.50)
            ? min(12.0, 12.0 * (overlap - 0.50) / 0.25) : 0.0
        let promptScale = 16.0 / max(1e-6, sumRecency)
        let priorScale = priorTokens > 0 ? (priorTokens * 100.0) / Double(priorSum) : 0.0
        var combined = [Double](repeating: 0, count: numExperts)
        for e in 0..<numExperts {
            let p = promptScore(e) * promptScale
            let q = (e < expertUseCount.count) ? Double(expertUseCount[e]) * priorScale : 0.0
            combined[e] = p + q
        }
        var candidates: [Int] = []
        candidates.reserveCapacity(residentSlot.count + stagedPointers.count)
        for e in 0..<numExperts where residentSlot[e] != nil || stagedPointers[e] != nil {
            candidates.append(e)
        }
        candidates.sort { a, b in
            let sa = combined[a], sb = combined[b]
            if sa != sb { return sa > sb }
            let ra = residentSlot[a] != nil, rb = residentSlot[b] != nil
            if ra != rb { return ra }
            return a < b
        }
        var existingExperts = Set<Int>()
        existingExperts.reserveCapacity(slotCount)
        for slot in 0..<slotCount
            where (slotState[slot] == .resident || slotState[slot] == .loading) && slotExpert[slot] >= 0 {
            existingExperts.insert(slotExpert[slot])
        }
        let desired = Array(candidates.prefix(seedableSlots.count))
        let desiredSet = Set(desired)
        let incoming = desired.filter { !existingExperts.contains($0) && stagedPointers[$0] != nil }
        var victims = seedableSlots.filter { slot in
            slotState[slot] == .empty || !desiredSet.contains(slotExpert[slot])
        }
        victims.sort { a, b in
            let ea = slotState[a] == .empty, eb = slotState[b] == .empty
            if ea != eb { return ea }
            if ea { return a < b }
            let sa = (slotExpert[a] >= 0 && slotExpert[a] < combined.count) ? combined[slotExpert[a]] : 0
            let sb = (slotExpert[b] >= 0 && slotExpert[b] < combined.count) ? combined[slotExpert[b]] : 0
            if sa != sb { return sa < sb }
            return slotLastUse[a] < slotLastUse[b]
        }
        useClock &+= 1
        let clock = useClock
        let copyCount = min(incoming.count, victims.count)
        let strideBytes = Int(layout.expertStride)
        for i in 0..<copyCount {
            let expert = incoming[i]
            let slot = victims[i]
            guard let source = stagedPointers[expert] else { continue }
            let previous = slotExpert[slot]
            if slotState[slot] == .resident { statisticsEvictions &+= 1 }
            memcpy(slotPointer(slot), source, strideBytes)
            slotGeneration[slot] &+= 1
            slotExpert[slot] = expert
            slotState[slot] = .resident
            slotLastUse[slot] = clock
            if previous >= 0 {
                publishResidencyUnlocked(expert: previous, slot: slot,
                                         state: ExpertResidencyEntry.empty,
                                         generation: slotGeneration[slot])
            }
            publishResidencyUnlocked(expert: expert, slot: slot,
                                     state: ExpertResidencyEntry.resident,
                                     generation: slotGeneration[slot])
        }
        for (expert, slot) in residentSlot where desiredSet.contains(expert) && combined[expert] > 0 {
            slotLastUse[slot] = clock
        }
        let unitScale = ghostLFU ? 1.0 : (1.0 / 12.5)
        for e in 0..<min(expertUseCount.count, numExperts) {
            expertUseCount[e] = Int((combined[e] * unitScale).rounded())
        }
        decodeStepCount = 0
        return copyCount
    }

    /// Applies recency- and rank-weighted counts after a short prefill chunk
    /// (below the staging cutoff), decaying stale prior counts gently on
    /// prompts of at least 16 tokens so topic switches retain the new prompt's
    /// experts over older turns.
    public func boostFromShortPrefill(scores: [Double],
                                      sumRecency: Double,
                                      tokenCount: Int) {
        guard tokenCount >= 1 else { return }
        cacheLock.lock()
        defer { cacheLock.unlock() }
        guard chunkRetentionStart == nil else { return }
        if tokenCount >= 16 {
            for i in expertUseCount.indices { expertUseCount[i] >>= 1 }
        }
        let unitScale = ghostLFU ? 1.0 : (1.0 / 12.5)
        let effectiveTokens = min(Double(tokenCount), 16.0)
        let weightScale = (effectiveTokens * unitScale) / max(1e-6, sumRecency)
        for e in 0..<min(expertUseCount.count, scores.count) where scores[e] > 0 {
            expertUseCount[e] &+= Int((scores[e] * weightScale).rounded())
        }
    }

    /// Resident experts, most valuable first: the cache's own eviction order
    /// reversed (use count, then recency), so a list truncated to a smaller
    /// cache keeps what this one would have kept.
    public func residentExpertsByPriority() -> [Int] {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return (0..<slotCount)
            .filter { slotState[$0] == .resident && slotExpert[$0] >= 0 }
            .sorted { shouldEvictSlot($1, before: $0) }
            .map { slotExpert[$0] }
    }

    /// Starts a bounded, raw speculative read. The destination buffers are not
    /// cache slots, so an incorrect prediction cannot evict an authoritative
    /// expert. Demand work is always scheduled at higher priority. `owners` are
    /// kept until the read has finished.
    public func beginPrefetch(experts: [Int],
                              destinations: [UnsafeMutableRawPointer],
                              owners: [any MTLBuffer] = [],
                              purpose: ExpertReadPurpose = .prefetch) throws
        -> ExpertLoadOperation {
        guard experts.count == destinations.count else {
            throw ModelError.internalInconsistency(
                detail: "prefetch experts and destinations differ in count")
        }
        let offsets = try experts.map { expert -> UInt64 in
            guard expert >= 0 && expert < layout.expertsPerLayer else {
                throw ModelError.internalInconsistency(detail: "invalid prefetched expert")
            }
            return layout.streamOffset + layout.expertOffset(layer: 0, expert: expert)
        }
        let safeDestinations = PrefetchDestinations(destinations, owners: owners)
        let operation = ExpertLoadOperation()
        ExpertIOScheduler.shared.submit(priority: .speculative) { [self, operation, safeDestinations] in
            operation.markInFlight()
            do {
                if let boundedReader {
                    if purpose == .prefetch, decouplePrefetch {
                        try boundedReader.fetchDirect(
                            offsets: offsets, into: safeDestinations.values)
                    } else {
                        try boundedReader.fetch(
                            offsets: offsets, into: safeDestinations.values)
                    }
                } else {
                    for (offset, destination) in zip(offsets, safeDestinations.values) {
                        try readFull(into: destination, fileOffset: offset,
                                     count: Int(layout.expertStride))
                    }
                }
                telemetry?.noteBytesRead(UInt64(offsets.count) * layout.expertStride, for: purpose)
                operation.finish(.success(()))
            } catch {
                operation.finish(.failure(error))
            }
        }
        return operation
    }

    private func finishPlanExecution(_ plan: ExpertCachePlan,
                                     succeeded: Bool,
                                     elapsedNanos: UInt64) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if succeeded {
            recordSuccessfulLoadsUnlocked(
                experts: plan.misses.map { plan.experts[$0] },
                elapsedNanos: elapsedNanos)
            return
        }
        for index in plan.misses {
            let slot = plan.assignedSlots[index]
            if slotGeneration[slot] == plan.assignedGenerations[index],
               slotState[slot] == .loading {
                slotState[slot] = .empty
                slotExpert[slot] = -1
                publishResidencyUnlocked(expert: plan.experts[index],
                                         slot: slot,
                                         state: ExpertResidencyEntry.empty,
                                         generation: plan.assignedGenerations[index])
            }
        }
    }

    private func markPlanMissesResident(_ plan: ExpertCachePlan) throws {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        for index in plan.misses {
            let slot = plan.assignedSlots[index]
            guard slotGeneration[slot] == plan.assignedGenerations[index] else {
                throw ModelError.internalInconsistency(
                    detail: "expert-cache slot generation changed during expert load")
            }
        }
        for index in plan.misses {
            let slot = plan.assignedSlots[index]
            slotState[slot] = .resident
            slotExpert[slot] = plan.experts[index]
            slotLastUse[slot] = useClock
            publishResidencyUnlocked(expert: plan.experts[index],
                                     slot: slot,
                                     state: ExpertResidencyEntry.resident,
                                     generation: plan.assignedGenerations[index])
        }
    }

    /// The Metal staging route copies into cache slots on the GPU after the
    /// MTLIO event. Its slots cannot become resident until that command buffer
    /// has completed, otherwise a later layer could read bytes still owned by
    /// the blit engine.
    func markStagedMetalPlanResident(_ plan: ExpertCachePlan) throws {
        try markPlanMissesResident(plan)
    }

    /// Clears a staged load if its event-gated transfer command fails. This is
    /// intentionally separate from `finishPlanExecution`: I/O may have
    /// succeeded and been accounted for, while the GPU copy did not complete.
    func failStagedMetalPlan(_ plan: ExpertCachePlan) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        for index in plan.misses {
            let slot = plan.assignedSlots[index]
            guard slot >= 0, slot < slotCount,
                  slotGeneration[slot] == plan.assignedGenerations[index],
                  slotState[slot] == .loading else { continue }
            slotState[slot] = .empty
            slotExpert[slot] = -1
            publishResidencyUnlocked(expert: plan.experts[index],
                                     slot: slot,
                                     state: ExpertResidencyEntry.empty,
                                     generation: plan.assignedGenerations[index])
        }
    }

    /// CPU publication occurs under the cache lock. A loading entry is visible
    /// immediately after reservation; resident is written only after every
    /// byte lands. Event-driven consumers additionally wait on the batch's
    /// shared-event value, which is the CPU/GPU release/acquire boundary.
    private func publishSlotAddressUnlocked(slot: Int) {
        guard slot >= 0 && slot < slotCount else { return }
        let addrs = slotAddressTable.contents()
            .bindMemory(to: UInt64.self, capacity: max(1, slotCount))
        addrs[slot] = slotMemory[slot].buffer.map { $0.gpuAddress &+ slotBufferOffsets[slot] } ?? 0
    }

    private func publishResidencyUnlocked(expert: Int,
                                          slot: Int,
                                          state: UInt32,
                                          generation: UInt64) {
        guard expert >= 0 && expert < layout.expertsPerLayer else { return }
        let entries = residencyTable.contents()
            .bindMemory(to: ExpertResidencyEntry.self,
                        capacity: layout.expertsPerLayer)
        entries[expert] = ExpertResidencyEntry(
            slot: state == ExpertResidencyEntry.empty
                ? ExpertResidencyEntry.notResidentSlot : UInt32(slot),
            state: state,
            generation: generation)
    }

    private func recordSuccessfulLoadsUnlocked(experts: [Int], elapsedNanos: UInt64) {
        guard !experts.isEmpty else { return }
        statisticsBytesRead &+= UInt64(experts.count) * layout.expertStride
        telemetry?.noteBytesRead(UInt64(experts.count) * layout.expertStride, for: .demand)
        statisticsReadOperations &+= UInt64(experts.count)
        statisticsLoadBatches &+= 1
        statisticsTotalLoadNanos &+= elapsedNanos
        statisticsMaximumLoadNanos = max(statisticsMaximumLoadNanos, elapsedNanos)
        let bucket = Self.latencyBucketIndex(nanos: elapsedNanos)
        statisticsLatencyHistogram[bucket] &+= 1
        for expert in experts where expert >= 0 && expert < expertLoadCount.count {
            if expertLoadCount[expert] > 0 { statisticsReloads &+= 1 }
            expertLoadCount[expert] &+= 1
        }
    }

    private func recordPrefetchAdoptionsUnlocked(_ experts: [Int]) {
        for expert in experts where expert >= 0 && expert < expertLoadCount.count {
            if expertLoadCount[expert] > 0 { statisticsReloads &+= 1 }
            expertLoadCount[expert] &+= 1
        }
    }

    private static func latencyBucketIndex(nanos: UInt64) -> Int {
        var bound: UInt64 = 125_000
        for index in 0..<16 {
            if nanos <= bound { return index }
            bound &*= 2
        }
        return 16
    }

    static func latencyBucketUpperBound(index: Int) -> UInt64 {
        guard index < 16 else { return UInt64.max }
        return 125_000 << UInt64(index)
    }

    private func expertAdviceRanges(experts: [Int],
                                    layer: Int) -> [(offset: UInt64, count: UInt64)] {
        experts.compactMap { expert in
            let regionOffset = layout.expertOffset(layer: layer, expert: expert)
            let (regionEnd, regionOverflow) = regionOffset
                .addingReportingOverflow(layout.expertStride)
            guard !regionOverflow, regionEnd <= layout.streamSize else { return nil }
            return (layout.streamOffset + regionOffset, layout.expertStride)
        }
    }

    private func adviseRanges(_ ranges: [(offset: UInt64, count: UInt64)],
                              requested: Int) -> ExpertIOAdviceResult {
        // When `boundedReader` is active, expert reads use `F_NOCACHE` FDs so
        // they stay out of the unified buffer cache. Calling `F_RDADVISE` on
        // the non-`F_NOCACHE` `self.fd` would ask XNU to populate the page
        // cache right before `boundedReader` bypasses it, wasting NVMe IOPS
        // and undermining the bounded-memory contract.
        guard boundedReader == nil else {
            return ExpertIOAdviceResult(requested: requested, failed: 0,
                                        calls: 0, bytes: 0, maxCallNanos: 0)
        }
        let coalesced = Self.coalescedAdjacentAdviceRanges(ranges)
        var failed = 0
        var bytes: UInt64 = 0
        var maxCallNanos: UInt64 = 0
        for range in coalesced {
            let result = RDAdvice.call(fd: fd, offset: range.offset, byteCount: range.count)
            if !result.succeeded { failed += 1 }
            bytes &+= result.requestedBytes
            maxCallNanos = max(maxCallNanos, result.elapsedNanos)
        }
        return ExpertIOAdviceResult(
            requested: requested,
            failed: failed,
            calls: coalesced.count,
            bytes: bytes,
            maxCallNanos: maxCallNanos)
    }

    private func readFull(into destination: UnsafeMutableRawPointer,
                          fileOffset: UInt64,
                          count: Int) throws {
        var filled = 0
        while filled < count {
            let readCount = pread(
                fd,
                destination.advanced(by: filled),
                count - filled,
                off_t(fileOffset) + off_t(filled))
            if readCount < 0 {
                // A signal interrupted the read: nothing was transferred, and
                // the call has to be retried. Every other read loop in this
                // module and in the model-IO layer does that; treating it as a
                // failure turned a delivered signal into a streamer error, and
                // the callers cannot tell the two apart.
                if errno == EINTR { continue }
                throw StreamerError.preadFailed(errno: errno)
            }
            if readCount == 0 {
                throw StreamerError.sizeMismatch(expected: UInt64(count), actual: UInt64(filled))
            }
            filled += readCount
        }
    }
}

/// Pins exact slot generations until every GPU command using them completes.
/// Release is idempotent so error cleanup and normal command completion can
/// safely converge on the same lifetime operation.
/// unchecked-invariant: immutable slot metadata is published at init and the
/// only mutable release flag is guarded by `lock`; streamer state has its own lock.
final class ExpertCacheLease: @unchecked Sendable {
    private weak var streamer: PreadExpertStreamer?
    private let slots: [Int]
    private let generations: [UInt64]
    private let lock = NSLock()
    private var released = false

    fileprivate init(streamer: PreadExpertStreamer,
                     slots: [Int],
                     generations: [UInt64]) {
        self.streamer = streamer
        self.slots = slots
        self.generations = generations
    }

    func release() {
        lock.lock()
        guard !released else {
            lock.unlock()
            return
        }
        released = true
        lock.unlock()
        streamer?.unpin(slots: slots, generations: generations)
    }

    deinit { release() }
}

