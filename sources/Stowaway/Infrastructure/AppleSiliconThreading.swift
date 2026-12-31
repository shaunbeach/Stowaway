import Darwin
import Foundation
import Synchronization

/// Pins latency-critical host threads (the decode loop and routed-expert I/O
/// workers) to Apple Silicon performance cores so macOS does not drift them
/// onto efficiency cores or oversubscribe BLAS/Accelerate threads.
///
/// Best-effort everywhere: if `kern.sched_thread_bind_cluster_type` or Mach
/// `THREAD_AFFINITY_POLICY` is refused or unsupported, the call still elevates
/// QoS to `.userInteractive` and returns cleanly without failing inference.
///
/// `STOWAWAY_PIN_PCORES=0` disables pinning entirely (default on) for A/B runs.
public enum AppleSiliconThreading {
    /// Result of attempting to pin the current thread.
    public struct PinResult: Sendable, Equatable {
        public let enabled: Bool
        public let qosApplied: Bool
        public let clusterBound: Bool
        public let affinityApplied: Bool

        public init(enabled: Bool, qosApplied: Bool, clusterBound: Bool, affinityApplied: Bool) {
            self.enabled = enabled
            self.qosApplied = qosApplied
            self.clusterBound = clusterBound
            self.affinityApplied = affinityApplied
        }
    }

    /// Distinct Mach affinity tags so decode and I/O workers stay on separate
    /// P-cores rather than colliding on one core.
    public static let decodeAffinityTag: Int32 = 1
    public static let expertIOSchedulerBaseTag: Int32 = 16

    public static let isEnabled: Bool = isEnabled(
        for: ProcessInfo.processInfo.environment["STOWAWAY_PIN_PCORES"])

    static func isEnabled(for rawValue: String?) -> Bool {
        guard let rawValue, !rawValue.isEmpty else { return true }
        return rawValue != "0"
    }

    private static let processConfigured = Mutex(false)

    /// Per-thread `pthread_key_t` storing the last applied `affinityTag + 1`
    /// so hot-path calls from the decode loop skip repeated syscalls once a
    /// cooperative-pool thread has already been pinned.
    private static let pinnedTagKey: pthread_key_t = {
        var key: pthread_key_t = 0
        _ = pthread_key_create(&key, nil)
        return key
    }()

    /// Sets `VECLIB_MAXIMUM_THREADS=1` once per process when pinning is active,
    /// serialized under a mutex so concurrent worker startups stay TSan-clean.
    public static func configureProcessThreading(enabled: Bool = isEnabled) {
        guard enabled else { return }
        processConfigured.withLock { configured in
            guard !configured else { return }
            _ = setenv("VECLIB_MAXIMUM_THREADS", "1", 1)
            configured = true
        }
    }

    /// Pins the calling thread to Apple Silicon P-cores once per thread+tag.
    /// Safe to call at the start of every decode step (~2 ns fast path once
    /// the current thread is already pinned for `affinityTag`).
    @discardableResult
    public static func pinCurrentThreadToPCore(
        affinityTag: Int32 = 0,
        force: Bool = false
    ) -> PinResult {
        pinCurrentThreadToPCore(affinityTag: affinityTag, enabled: isEnabled, force: force)
    }

    @discardableResult
    static func pinCurrentThreadToPCore(
        affinityTag: Int32,
        enabled: Bool,
        force: Bool = false
    ) -> PinResult {
        guard enabled else {
            return PinResult(enabled: false, qosApplied: false,
                             clusterBound: false, affinityApplied: false)
        }
        let encodedTag = Int(max(0, affinityTag)) &+ 1
        if !force, let raw = pthread_getspecific(pinnedTagKey) {
            let packed = Int(bitPattern: raw)
            if (packed >> 4) == encodedTag {
                return PinResult(
                    enabled: true,
                    qosApplied: (packed & 1) != 0,
                    clusterBound: (packed & 2) != 0,
                    affinityApplied: (packed & 4) != 0)
            }
        }
        configureProcessThreading(enabled: true)
        let qosApplied = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0
        var cluster = CChar(UInt8(ascii: "P"))
        let clusterBound = sysctlbyname(
            "kern.sched_thread_bind_cluster_type", nil, nil, &cluster, 1) == 0
        var affinityApplied = false
        if affinityTag > 0 {
            var policy = thread_affinity_policy_data_t(affinity_tag: affinityTag)
            let count = mach_msg_type_number_t(
                MemoryLayout<thread_affinity_policy_data_t>.size
                    / MemoryLayout<integer_t>.size)
            let selfPort = mach_thread_self()
            defer { mach_port_deallocate(mach_task_self_, selfPort) }
            let kr = withUnsafeMutablePointer(to: &policy) { ptr in
                ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                    thread_policy_set(
                        selfPort,
                        thread_policy_flavor_t(THREAD_AFFINITY_POLICY),
                        intPtr,
                        count)
                }
            }
            affinityApplied = (kr == KERN_SUCCESS)
        }
        let packed = (encodedTag << 4)
            | (qosApplied ? 1 : 0)
            | (clusterBound ? 2 : 0)
            | (affinityApplied ? 4 : 0)
        _ = pthread_setspecific(pinnedTagKey, UnsafeRawPointer(bitPattern: packed))
        return PinResult(enabled: true, qosApplied: qosApplied,
                         clusterBound: clusterBound, affinityApplied: affinityApplied)
    }
}
