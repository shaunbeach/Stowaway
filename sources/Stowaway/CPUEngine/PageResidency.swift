import Darwin
import Synchronization

/// Faulting a mapped file into memory, one byte per page.
enum PageResidency {
    /// Where every walk leaves its sum. Nothing reads it; it is `package` and
    /// atomic so a release build must keep the store, and with it the reads.
    /// A loop whose result is dropped is removed by the optimizer, which
    /// leaves the pages exactly as cold as before.
    package static let sink = Atomic<UInt64>(0)

    /// Reads one byte of every page of `count` bytes at `base`, so the pages
    /// are resident when it returns. Returns the sum of those bytes.
    @discardableResult
    static func faultIn(_ base: UnsafeRawPointer, count: Int) -> UInt64 {
        let pageSize = Int(getpagesize())
        var sum: UInt64 = 0
        var offset = 0
        while offset < count {
            sum &+= UInt64(base.load(fromByteOffset: offset, as: UInt8.self))
            offset += pageSize
        }
        sink.store(sum, ordering: .relaxed)
        return sum
    }
}
