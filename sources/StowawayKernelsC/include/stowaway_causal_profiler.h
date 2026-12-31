#ifndef STOWAWAY_CAUSAL_PROFILER_H
#define STOWAWAY_CAUSAL_PROFILER_H

#include <stddef.h>
#include <stdint.h>

/// Fixed 24-byte lock-free timeline event record stamped in `mach_absolute_time()`
/// ticks (same clock domain as `MTLCommandBuffer.gpuStartTime` / `gpuEndTime`).
typedef struct {
    uint64_t ts_mach;
    uint32_t kind;
    uint32_t layer;
    uint32_t aux0;
    uint32_t aux1;
} stowaway_causal_event_t;

_Static_assert(sizeof(stowaway_causal_event_t) == 24,
               "stowaway_causal_event_t must be exactly 24 bytes");

enum {
    STOWAWAY_CAUSAL_GPU_CB_START       = 1,
    STOWAWAY_CAUSAL_GPU_CB_END         = 2,
    STOWAWAY_CAUSAL_ROUTER_PUBLISH_OBS = 3,
    STOWAWAY_CAUSAL_SLOT_RESOLVE_START = 4,
    STOWAWAY_CAUSAL_SLOT_RESOLVE_END   = 5,
    STOWAWAY_CAUSAL_NVME_PREAD_START   = 6,
    STOWAWAY_CAUSAL_NVME_PREAD_END     = 7,
    STOWAWAY_CAUSAL_SHARED_EVENT_SIG   = 8,
    STOWAWAY_CAUSAL_TOKEN_START        = 9,
    STOWAWAY_CAUSAL_TOKEN_END          = 10,
};

typedef struct stowaway_causal_ring stowaway_causal_ring_t;

/// Creates a power-of-two lock-free ring buffer holding `(1 << capacity_pow2)`
/// fixed 24-byte event records. Zero heap allocations occur during recording.
/// `capacity_pow2` is clamped to [6, 22] (64 .. 4,194,304 records).
stowaway_causal_ring_t *stowaway_causal_ring_create(uint32_t capacity_pow2);

void stowaway_causal_ring_destroy(stowaway_causal_ring_t *ring);

/// Resets the write cursor to 0 (call only when quiescent).
void stowaway_causal_ring_reset(stowaway_causal_ring_t *ring);

/// Records one event stamped with `mach_absolute_time()` via a single relaxed
/// atomic cursor fetch-add (zero allocation, lock-free).
void stowaway_causal_ring_record(stowaway_causal_ring_t *ring,
                                 uint32_t kind,
                                 uint32_t layer,
                                 uint32_t aux0,
                                 uint32_t aux1);

/// Records one event at an explicit `mach_absolute_time()` tick timestamp
/// (used for `MTLCommandBuffer.gpuStartTime` / `gpuEndTime`).
void stowaway_causal_ring_record_at(stowaway_causal_ring_t *ring,
                                    uint64_t ts_mach,
                                    uint32_t kind,
                                    uint32_t layer,
                                    uint32_t aux0,
                                    uint32_t aux1);

/// Current monotonic write cursor (total events recorded since create/reset).
uint64_t stowaway_causal_ring_cursor(const stowaway_causal_ring_t *ring);

/// Ring capacity in records (power of two).
uint32_t stowaway_causal_ring_capacity(const stowaway_causal_ring_t *ring);

/// Copies up to `max_events` live records from `since_cursor` through the
/// current cursor in chronological ring order into `out_events`.
/// Writes the number of overwritten/dropped records into `*out_dropped` when
/// non-NULL. Returns the number of events copied.
size_t stowaway_causal_ring_copy_since(const stowaway_causal_ring_t *ring,
                                       uint64_t since_cursor,
                                       stowaway_causal_event_t *out_events,
                                       size_t max_events,
                                       uint64_t *out_dropped);

/// Current `mach_absolute_time()` ticks.
uint64_t stowaway_causal_mach_now(void);

/// Timebase numerator/denominator so `ns = ticks * numer / denom`.
void stowaway_causal_timebase(uint32_t *out_numer, uint32_t *out_denom);

#endif /* STOWAWAY_CAUSAL_PROFILER_H */
