import Darwin
import Foundation
import Metal
import Testing

@testable import TinyTitan

/// Elastic slots: the cache gives slots back and takes them again, without
/// ever assigning a slot that holds no memory.
extension PreadExpertStreamerTests {
  private static func elasticStreamer(slots: Int, url: URL) throws -> PreadExpertStreamer {
    try PreadExpertStreamer(
      layout: makeLayout(path: url.path), device: try MetalContext().device,
      slotCount: slots, cachePolicy: .lfu, elasticSlots: true)
  }

  /// Retiring takes empty slots first, then the cache's least valuable
  /// experts, and the retired experts leave the residency table.
  @Test func elasticRetireKeepsTheMostValuableExperts() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try Self.elasticStreamer(slots: 4, url: url)
    for _ in 0..<4 { _ = try streamer.loadExpertsCached(experts: [0]) }
    _ = try streamer.loadExpertsCached(experts: [1])
    _ = try streamer.loadExpertsCached(experts: [2])
    // Slots: 0, 1, 2 resident, one empty. Retire two: the empty one, then 1
    // (used as often as 2, but longer ago).
    #expect(streamer.setRetiredSlots(2, minimumActive: 1) == 2)
    #expect(streamer.activeSlotCount == 2)
    #expect(streamer.residentExperts() == [0, 2])
    #expect(streamer.allSlotBuffers.count == 2)
    #expect(streamer.residencyEntry(expert: 1).state == ExpertResidencyEntry.empty)
    #expect(streamer.residencyEntry(expert: 2).state == ExpertResidencyEntry.resident)
  }

  /// A retired slot is never assigned: misses evict among the active slots,
  /// bytes land where they should, and a set larger than the active slots is
  /// refused rather than placed in a slot without memory.
  @Test func elasticRetiredSlotsAreNeverAssigned() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try Self.elasticStreamer(slots: 4, url: url)
    #expect(streamer.setRetiredSlots(2, minimumActive: 1) == 2)
    let results = try streamer.loadExpertsCached(experts: [3, 1])
    for (index, result) in results.enumerated() {
      let got = Self.bytes(of: result.buffer, offset: 0, count: Self.expertStride)
      #expect(got.allSatisfy { $0 == Self.tagByte([3, 1][index]) })
    }
    _ = try streamer.loadExpertsCached(experts: [0, 2])
    #expect(streamer.residentExperts() == [0, 2])
    #expect(streamer.planExpertsCachedIfPossible(experts: [0, 1, 3]) == nil)
    // Round-robin loads skip retired slots; loading into one by index throws.
    _ = try streamer.loadExpert(layer: 0, expert: 1)
    #expect(streamer.activeSlotCount == 2)
    var refused = 0
    for slot in 0..<4 {
      do { _ = try streamer.loadExpert(layer: 0, expert: 3, slot: slot) } catch { refused += 1 }
    }
    #expect(refused == 2)
  }

  /// Restoring maps fresh slots that load and serve like the originals.
  @Test func elasticRestoreBringsSlotsBack() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try Self.elasticStreamer(slots: 4, url: url)
    _ = try streamer.loadExpertsCached(experts: [0, 1])
    #expect(streamer.setRetiredSlots(3, minimumActive: 1) == 3)
    #expect(streamer.setRetiredSlots(0, minimumActive: 1) == 0)
    #expect(streamer.activeSlotCount == 4)
    #expect(streamer.allSlotBuffers.count == 4)
    let experts = [3, 2, 1, 0]
    let results = try streamer.loadExpertsCached(experts: experts)
    for (index, result) in results.enumerated() {
      let got = Self.bytes(of: result.buffer, offset: 0, count: Self.expertStride)
      #expect(got.allSatisfy { $0 == Self.tagByte(experts[index]) })
    }
    #expect(streamer.residentExperts() == [0, 1, 2, 3])
  }

  /// A pinned slot (one the GPU may still read) is not retired; the request
  /// falls short and succeeds once the lease is released.
  @Test func elasticPinnedSlotsAreNotRetired() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try Self.elasticStreamer(slots: 4, url: url)
    let plan = try streamer.planExpertsCached(experts: [0, 1])
    _ = try streamer.executeExpertCachePlan(plan)
    let lease = try streamer.pin(plan)
    #expect(streamer.setRetiredSlots(4, minimumActive: 1) == 2)
    #expect(streamer.residentExperts() == [0, 1])
    lease.release()
    #expect(streamer.setRetiredSlots(4, minimumActive: 1) == 3)
    #expect(streamer.activeSlotCount == 1)
  }

  /// The floor holds, and with elastic slots off nothing is retired.
  @Test func elasticRespectsTheMinimumAndTheSwitch() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try Self.elasticStreamer(slots: 4, url: url)
    #expect(streamer.setRetiredSlots(10, minimumActive: 3) == 1)
    #expect(streamer.activeSlotCount == 3)
    let fixed = try PreadExpertStreamer(
      layout: Self.makeLayout(path: url.path), device: try MetalContext().device,
      slotCount: 4, elasticSlots: false)
    #expect(fixed.setRetiredSlots(2, minimumActive: 1) == 0)
    #expect(fixed.activeSlotCount == 4)
  }

  /// A slot whose memory cannot be locked when it comes back is not reported
  /// as wired: the next pin locks that slot, and only that one, because locks
  /// stack and a slot locked twice would survive the release.
  @Test func elasticRestoreRetriesARefusedLock() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try Self.elasticStreamer(slots: 4, url: url)
    streamer.setSlotsPinned(true)
    #expect(streamer.isPinned)
    #expect(streamer.wiredSlotCount == 4)
    #expect(streamer.setRetiredSlots(2, minimumActive: 1) == 2)
    #expect(streamer.wiredSlotCount == 2)

    streamer.lockMemory = { _, _ in -1 }
    #expect(streamer.setRetiredSlots(0, minimumActive: 1) == 0)
    #expect(!streamer.isPinned, "a refused lock must not count as wired")
    #expect(streamer.wiredSlotCount == 2)

    nonisolated(unsafe) var calls = 0
    streamer.lockMemory = { calls += 1; return mlock($0, $1) }
    streamer.setSlotsPinned(true)
    #expect(streamer.isPinned)
    #expect(calls == 2, "only the refused slots are locked again")
    let buffers = streamer.allSlotBuffers
    if !Self.threadSanitizerIsOn {
      #expect(buffers.allSatisfy { Self.wireCount(of: $0.contents()) == 1 })
    }
    streamer.setSlotsPinned(false)
    #expect(streamer.wiredSlotCount == 0)
    #expect(buffers.allSatisfy { Self.wireCount(of: $0.contents()) == 0 })
  }

  /// Releasing a cache that was only partly wired unlocks the part that was.
  @Test func aPartialWireIsReleased() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let streamer = try Self.elasticStreamer(slots: 4, url: url)
    nonisolated(unsafe) var calls = 0
    streamer.lockMemory = { calls += 1; return calls == 4 ? -1 : mlock($0, $1) }
    streamer.setSlotsPinned(true)
    #expect(!streamer.isPinned)
    #expect(streamer.wiredSlotCount == 3)
    streamer.setSlotsPinned(false)
    #expect(streamer.wiredSlotCount == 0)
  }

  @Test func onlyARealValueDisablesPinning() {
    #expect(!PreadExpertStreamer.pinningDisabled(by: nil))
    #expect(!PreadExpertStreamer.pinningDisabled(by: ""))
    #expect(!PreadExpertStreamer.pinningDisabled(by: "0"))
    #expect(PreadExpertStreamer.pinningDisabled(by: "1"))
  }

  /// ThreadSanitizer replaces `mlock` with a stub that reports success and
  /// locks nothing, so the kernel's own count stays at zero under it.
  private static let threadSanitizerIsOn =
    dlsym(UnsafeMutableRawPointer(bitPattern: -2), "__tsan_init") != nil  // RTLD_DEFAULT

  /// How many locks the kernel holds on the region at `pointer`.
  private static func wireCount(of pointer: UnsafeMutableRawPointer) -> Int {
    var address = mach_vm_address_t(UInt(bitPattern: pointer))
    var size: mach_vm_size_t = 0
    var depth: natural_t = 0
    var info = vm_region_submap_info_data_64_t()
    var count = mach_msg_type_number_t(
      MemoryLayout<vm_region_submap_info_data_64_t>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: Int32.self, capacity: Int(count)) {
        mach_vm_region_recurse(mach_task_self_, &address, &size, &depth, $0, &count)
      }
    }
    return result == KERN_SUCCESS ? Int(info.user_wired_count) : -1
  }

  /// Retired buffers leave the model's residency set and restored ones join it.
  @Test func elasticSlotsFollowTheResidencySet() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let device = try MetalContext().device
    guard let set = ExpertSlotResidencySet(device: device) else { return }
    let streamer = try Self.elasticStreamer(slots: 4, url: url)
    streamer.attachResidencySet(set)
    #expect(set.memberCount == 4)
    streamer.setRetiredSlots(3, minimumActive: 1)
    #expect(set.memberCount == 1)
    streamer.setRetiredSlots(1, minimumActive: 1)
    #expect(set.memberCount == 3)
    let queue = try #require(device.makeCommandQueue())
    set.attach(to: queue)
    defer { set.detach(from: queue) }
    for buffer in streamer.allSlotBuffers { #expect(set.covers(buffer, on: queue)) }
  }
}
