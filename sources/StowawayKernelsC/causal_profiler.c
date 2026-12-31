#include "include/stowaway_causal_profiler.h"

#include <mach/mach_time.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

struct stowaway_causal_ring {
    _Atomic uint64_t write_cursor;
    uint32_t capacity;
    uint32_t mask;
    stowaway_causal_event_t *events;
};

stowaway_causal_ring_t *stowaway_causal_ring_create(uint32_t capacity_pow2) {
    if (capacity_pow2 < 6u) {
        capacity_pow2 = 6u;
    }
    if (capacity_pow2 > 22u) {
        capacity_pow2 = 22u;
    }
    uint32_t cap = 1u << capacity_pow2;
    stowaway_causal_ring_t *ring =
        (stowaway_causal_ring_t *)calloc(1, sizeof(stowaway_causal_ring_t));
    if (ring == NULL) {
        return NULL;
    }
    ring->events = (stowaway_causal_event_t *)calloc(cap, sizeof(stowaway_causal_event_t));
    if (ring->events == NULL) {
        free(ring);
        return NULL;
    }
    atomic_init(&ring->write_cursor, 0ull);
    ring->capacity = cap;
    ring->mask = cap - 1u;
    return ring;
}

void stowaway_causal_ring_destroy(stowaway_causal_ring_t *ring) {
    if (ring == NULL) {
        return;
    }
    free(ring->events);
    free(ring);
}

void stowaway_causal_ring_reset(stowaway_causal_ring_t *ring) {
    if (ring == NULL) {
        return;
    }
    atomic_store_explicit(&ring->write_cursor, 0ull, memory_order_release);
}

void stowaway_causal_ring_record_at(stowaway_causal_ring_t *ring,
                                    uint64_t ts_mach,
                                    uint32_t kind,
                                    uint32_t layer,
                                    uint32_t aux0,
                                    uint32_t aux1) {
    if (ring == NULL) {
        return;
    }
    uint64_t seq = atomic_fetch_add_explicit(&ring->write_cursor, 1ull, memory_order_relaxed);
    stowaway_causal_event_t *slot = &ring->events[seq & (uint64_t)ring->mask];
    slot->ts_mach = ts_mach;
    slot->kind = kind;
    slot->layer = layer;
    slot->aux0 = aux0;
    slot->aux1 = aux1;
}

void stowaway_causal_ring_record(stowaway_causal_ring_t *ring,
                                 uint32_t kind,
                                 uint32_t layer,
                                 uint32_t aux0,
                                 uint32_t aux1) {
    if (ring == NULL) {
        return;
    }
    uint64_t ts = mach_absolute_time();
    uint64_t seq = atomic_fetch_add_explicit(&ring->write_cursor, 1ull, memory_order_relaxed);
    stowaway_causal_event_t *slot = &ring->events[seq & (uint64_t)ring->mask];
    slot->ts_mach = ts;
    slot->kind = kind;
    slot->layer = layer;
    slot->aux0 = aux0;
    slot->aux1 = aux1;
}

uint64_t stowaway_causal_ring_cursor(const stowaway_causal_ring_t *ring) {
    if (ring == NULL) {
        return 0ull;
    }
    return atomic_load_explicit(&ring->write_cursor, memory_order_acquire);
}

uint32_t stowaway_causal_ring_capacity(const stowaway_causal_ring_t *ring) {
    if (ring == NULL) {
        return 0u;
    }
    return ring->capacity;
}

size_t stowaway_causal_ring_copy_since(const stowaway_causal_ring_t *ring,
                                       uint64_t since_cursor,
                                       stowaway_causal_event_t *out_events,
                                       size_t max_events,
                                       uint64_t *out_dropped) {
    if (out_dropped != NULL) {
        *out_dropped = 0ull;
    }
    if (ring == NULL || out_events == NULL || max_events == 0) {
        return 0;
    }
    uint64_t end = atomic_load_explicit(&ring->write_cursor, memory_order_acquire);
    if (end <= since_cursor) {
        return 0;
    }
    uint64_t start = since_cursor;
    uint64_t cap = (uint64_t)ring->capacity;
    uint64_t dropped = 0ull;
    if (end - start > cap) {
        dropped = (end - start) - cap;
        start = end - cap;
    }
    uint64_t available = end - start;
    size_t count = available < (uint64_t)max_events ? (size_t)available : max_events;
    if (available > (uint64_t)max_events) {
        dropped += available - (uint64_t)max_events;
        start = end - (uint64_t)max_events;
    }
    if (out_dropped != NULL) {
        *out_dropped = dropped;
    }
    for (size_t i = 0; i < count; ++i) {
        out_events[i] = ring->events[(start + (uint64_t)i) & (uint64_t)ring->mask];
    }
    return count;
}

uint64_t stowaway_causal_mach_now(void) {
    return mach_absolute_time();
}

void stowaway_causal_timebase(uint32_t *out_numer, uint32_t *out_denom) {
    static mach_timebase_info_data_t info = {0, 0};
    if (info.denom == 0) {
        mach_timebase_info(&info);
    }
    if (out_numer != NULL) {
        *out_numer = info.numer;
    }
    if (out_denom != NULL) {
        *out_denom = info.denom;
    }
}
