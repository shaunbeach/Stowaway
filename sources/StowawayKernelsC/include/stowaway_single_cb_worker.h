#ifndef STOWAWAY_SINGLE_CB_WORKER_H
#define STOWAWAY_SINGLE_CB_WORKER_H

#include <stddef.h>
#include <stdint.h>

/// Maximum number of tagged 32-bit atomic router words polled per layer
/// (16 topK + 16 prediction + 16 fp16 weights + 2*512 fp32 logit halves = 1072).
#define STOWAWAY_MAX_TAGGED_ROUTER_WORDS 1088

/// Abort-check predicate called periodically during atomic router polling so a
/// failed GPU command buffer or worker shutdown can never deadlock the thread.
typedef int (*stowaway_poll_abort_fn)(void *ctx);

/// Polls `word_count` packed 32-bit atomic words (`[31:24] = expected_tag`,
/// `[23:0] = payload`) in `.storageModeShared` memory until every word carries
/// `expected_tag`. Writes unpacked 24-bit payloads into `out_payloads`.
///
/// Returns 1 when all words matched, or 0 if `abort_check` returned non-zero.
int stowaway_poll_tagged_router(const volatile uint32_t *mailbox,
                                uint32_t word_count,
                                uint8_t expected_tag,
                                uint32_t *out_payloads,
                                stowaway_poll_abort_fn abort_check,
                                void *abort_ctx);

/// Atomic load of a 32-bit shared-memory word with acquire ordering (used to
/// inspect the optional profiler `wait_reached` GPU counter).
uint32_t stowaway_atomic_load_u32(const volatile uint32_t *ptr);

/// Callback invoked on the dedicated `USER_INTERACTIVE` pthread after polling
/// finishes (or immediately with `poll_ok = 0` on abort/failure).
typedef void (*stowaway_single_cb_resolve_fn)(void *owner,
                                              uint32_t slot_index,
                                              const uint32_t *payloads,
                                              uint32_t word_count,
                                              int poll_ok);

typedef struct stowaway_single_cb_worker stowaway_single_cb_worker_t;

/// Spawns one dedicated `pthread_create` worker pinned to a P-core with
/// `QOS_CLASS_USER_INTERACTIVE` (which succeeds on `pthread_create` threads on
/// macOS 26 even when denied on GCD workqueue threads).
stowaway_single_cb_worker_t *stowaway_single_cb_worker_create(
    void *owner,
    stowaway_single_cb_resolve_fn resolve_fn,
    stowaway_poll_abort_fn abort_fn);

void stowaway_single_cb_worker_destroy(stowaway_single_cb_worker_t *worker);

/// Enqueues one layer job to the worker's fixed ring queue (blocks only if the
/// internal queue is full). Returns the monotonic sequence number assigned to
/// this job (> 0), or 0 on error.
uint64_t stowaway_single_cb_worker_enqueue(stowaway_single_cb_worker_t *worker,
                                           uint32_t slot_index,
                                           const volatile uint32_t *mailbox,
                                           uint32_t word_count,
                                           uint8_t expected_tag,
                                           void *abort_ctx);

/// Waits until the worker has completed at least sequence `target_seq`.
void stowaway_single_cb_worker_wait(stowaway_single_cb_worker_t *worker,
                                    uint64_t target_seq);

/// Waits until every enqueued job has completed.
void stowaway_single_cb_worker_drain(stowaway_single_cb_worker_t *worker);

/// Returns 1 if the worker thread successfully applied `QOS_CLASS_USER_INTERACTIVE`.
int stowaway_single_cb_worker_qos_applied(const stowaway_single_cb_worker_t *worker);

#endif /* STOWAWAY_SINGLE_CB_WORKER_H */
