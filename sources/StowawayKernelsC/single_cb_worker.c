#include "include/stowaway_single_cb_worker.h"

#include <mach/mach.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#define STOWAWAY_SINGLE_CB_QUEUE_CAP 64
#define STOWAWAY_SINGLE_CB_AFFINITY_TAG 32

static pthread_once_t single_cb_pin_once = PTHREAD_ONCE_INIT;
static int single_cb_pin_enabled = 1;

static void init_single_cb_pin_config(void) {
    const char *raw = getenv("STOWAWAY_PIN_PCORES");
    if (raw != NULL && strcmp(raw, "0") == 0) {
        single_cb_pin_enabled = 0;
        return;
    }
    single_cb_pin_enabled = 1;
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
}

static int pin_single_cb_worker_to_pcore(void) {
    if (!single_cb_pin_enabled) {
        return 0;
    }
    int qos_ok = (pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0);
    char cluster = 'P';
    (void)sysctlbyname("kern.sched_thread_bind_cluster_type", NULL, NULL, &cluster, 1);
    thread_affinity_policy_data_t policy;
    policy.affinity_tag = STOWAWAY_SINGLE_CB_AFFINITY_TAG;
    mach_port_t self_port = mach_thread_self();
    (void)thread_policy_set(self_port,
                            THREAD_AFFINITY_POLICY,
                            (thread_policy_t)&policy,
                            THREAD_AFFINITY_POLICY_COUNT);
    mach_port_deallocate(mach_task_self(), self_port);
    return qos_ok;
}

uint32_t stowaway_atomic_load_u32(const volatile uint32_t *ptr) {
    if (ptr == NULL) {
        return 0u;
    }
    const _Atomic uint32_t *aptr = (const _Atomic uint32_t *)ptr;
    return atomic_load_explicit(aptr, memory_order_acquire);
}

int stowaway_poll_tagged_router(const volatile uint32_t *mailbox,
                                uint32_t word_count,
                                uint8_t expected_tag,
                                uint32_t *out_payloads,
                                stowaway_poll_abort_fn abort_check,
                                void *abort_ctx) {
    if (mailbox == NULL || out_payloads == NULL || word_count == 0u ||
        word_count > STOWAWAY_MAX_TAGGED_ROUTER_WORDS || expected_tag == 0u) {
        return 0;
    }
    const _Atomic uint32_t *amailbox = (const _Atomic uint32_t *)mailbox;
    const uint32_t want_tag = ((uint32_t)expected_tag) << 24u;
    uint32_t spins = 0u;

    for (;;) {
        uint32_t matched = 0u;
        for (uint32_t i = 0u; i < word_count; ++i) {
            uint32_t word = atomic_load_explicit(&amailbox[i], memory_order_acquire);
            if ((word & 0xFF000000u) == want_tag) {
                out_payloads[i] = word & 0x00FFFFFFu;
                matched++;
            } else {
                break;
            }
        }
        if (matched == word_count) {
            return 1;
        }
        spins++;
        if ((spins & 255u) == 0u && abort_check != NULL && abort_check(abort_ctx) != 0) {
            return 0;
        }
        if (spins < 64u) {
#if defined(__aarch64__)
            __asm__ __volatile__("yield" ::: "memory");
#endif
        } else {
            struct timespec ts;
            ts.tv_sec = 0;
            ts.tv_nsec = 15000; // 15 us: keeps CPU idle during GPU attention, wakes well inside sharedExpert
            nanosleep(&ts, NULL);
        }
    }
}

typedef struct {
    uint64_t seq;
    uint32_t slot_index;
    const volatile uint32_t *mailbox;
    uint32_t word_count;
    uint8_t expected_tag;
    void *abort_ctx;
} single_cb_job_t;

struct stowaway_single_cb_worker {
    pthread_t thread;
    pthread_mutex_t lock;
    pthread_cond_t work_ready;
    pthread_cond_t work_done;
    pthread_cond_t space_ready;

    void *owner;
    stowaway_single_cb_resolve_fn resolve_fn;
    stowaway_poll_abort_fn abort_fn;

    single_cb_job_t queue[STOWAWAY_SINGLE_CB_QUEUE_CAP];
    size_t head;
    size_t tail;
    size_t count;

    uint64_t enqueued_seq;
    uint64_t completed_seq;
    int shutting_down;
    int started;
    int qos_applied;

    uint32_t payload_scratch[STOWAWAY_MAX_TAGGED_ROUTER_WORDS];
};

static void *single_cb_worker_main(void *arg) {
    stowaway_single_cb_worker_t *w = (stowaway_single_cb_worker_t *)arg;
    int qos_ok = pin_single_cb_worker_to_pcore();

    pthread_mutex_lock(&w->lock);
    w->qos_applied = qos_ok;
    w->started = 1;
    pthread_cond_broadcast(&w->work_done);

    for (;;) {
        while (!w->shutting_down && w->count == 0) {
            pthread_cond_wait(&w->work_ready, &w->lock);
        }
        if (w->shutting_down && w->count == 0) {
            break;
        }
        single_cb_job_t job = w->queue[w->head];
        w->head = (w->head + 1u) % STOWAWAY_SINGLE_CB_QUEUE_CAP;
        w->count--;
        pthread_cond_signal(&w->space_ready);
        pthread_mutex_unlock(&w->lock);

        int ok = 0;
        if (job.mailbox != NULL && job.word_count > 0u && job.expected_tag != 0u) {
            ok = stowaway_poll_tagged_router(job.mailbox,
                                             job.word_count,
                                             job.expected_tag,
                                             w->payload_scratch,
                                             w->abort_fn,
                                             job.abort_ctx);
        }
        if (w->resolve_fn != NULL) {
            w->resolve_fn(w->owner, job.slot_index, w->payload_scratch, job.word_count, ok);
        }

        pthread_mutex_lock(&w->lock);
        w->completed_seq = job.seq;
        pthread_cond_broadcast(&w->work_done);
    }
    pthread_mutex_unlock(&w->lock);
    return NULL;
}

stowaway_single_cb_worker_t *stowaway_single_cb_worker_create(
    void *owner,
    stowaway_single_cb_resolve_fn resolve_fn,
    stowaway_poll_abort_fn abort_fn) {
    if (resolve_fn == NULL) {
        return NULL;
    }
    stowaway_single_cb_worker_t *w =
        (stowaway_single_cb_worker_t *)calloc(1, sizeof(stowaway_single_cb_worker_t));
    if (w == NULL) {
        return NULL;
    }
    w->owner = owner;
    w->resolve_fn = resolve_fn;
    w->abort_fn = abort_fn;

    if (pthread_mutex_init(&w->lock, NULL) != 0) {
        free(w);
        return NULL;
    }
    if (pthread_cond_init(&w->work_ready, NULL) != 0) {
        pthread_mutex_destroy(&w->lock);
        free(w);
        return NULL;
    }
    if (pthread_cond_init(&w->work_done, NULL) != 0) {
        pthread_cond_destroy(&w->work_ready);
        pthread_mutex_destroy(&w->lock);
        free(w);
        return NULL;
    }
    if (pthread_cond_init(&w->space_ready, NULL) != 0) {
        pthread_cond_destroy(&w->work_done);
        pthread_cond_destroy(&w->work_ready);
        pthread_mutex_destroy(&w->lock);
        free(w);
        return NULL;
    }

    pthread_once(&single_cb_pin_once, init_single_cb_pin_config);

    if (pthread_create(&w->thread, NULL, single_cb_worker_main, w) != 0) {
        pthread_cond_destroy(&w->space_ready);
        pthread_cond_destroy(&w->work_done);
        pthread_cond_destroy(&w->work_ready);
        pthread_mutex_destroy(&w->lock);
        free(w);
        return NULL;
    }

    pthread_mutex_lock(&w->lock);
    while (!w->started) {
        pthread_cond_wait(&w->work_done, &w->lock);
    }
    pthread_mutex_unlock(&w->lock);
    return w;
}

void stowaway_single_cb_worker_destroy(stowaway_single_cb_worker_t *worker) {
    if (worker == NULL) {
        return;
    }
    pthread_mutex_lock(&worker->lock);
    worker->shutting_down = 1;
    pthread_cond_broadcast(&worker->work_ready);
    pthread_mutex_unlock(&worker->lock);

    pthread_join(worker->thread, NULL);
    pthread_cond_destroy(&worker->space_ready);
    pthread_cond_destroy(&worker->work_done);
    pthread_cond_destroy(&worker->work_ready);
    pthread_mutex_destroy(&worker->lock);
    free(worker);
}

uint64_t stowaway_single_cb_worker_enqueue(stowaway_single_cb_worker_t *worker,
                                           uint32_t slot_index,
                                           const volatile uint32_t *mailbox,
                                           uint32_t word_count,
                                           uint8_t expected_tag,
                                           void *abort_ctx) {
    if (worker == NULL) {
        return 0ull;
    }
    pthread_mutex_lock(&worker->lock);
    while (!worker->shutting_down && worker->count >= STOWAWAY_SINGLE_CB_QUEUE_CAP) {
        pthread_cond_wait(&worker->space_ready, &worker->lock);
    }
    if (worker->shutting_down) {
        pthread_mutex_unlock(&worker->lock);
        return 0ull;
    }
    uint64_t seq = ++worker->enqueued_seq;
    single_cb_job_t *dst = &worker->queue[worker->tail];
    dst->seq = seq;
    dst->slot_index = slot_index;
    dst->mailbox = mailbox;
    dst->word_count = word_count;
    dst->expected_tag = expected_tag;
    dst->abort_ctx = abort_ctx;
    worker->tail = (worker->tail + 1u) % STOWAWAY_SINGLE_CB_QUEUE_CAP;
    worker->count++;
    pthread_cond_signal(&worker->work_ready);
    pthread_mutex_unlock(&worker->lock);
    return seq;
}

void stowaway_single_cb_worker_wait(stowaway_single_cb_worker_t *worker,
                                    uint64_t target_seq) {
    if (worker == NULL || target_seq == 0ull) {
        return;
    }
    pthread_mutex_lock(&worker->lock);
    while (worker->completed_seq < target_seq && !worker->shutting_down) {
        pthread_cond_wait(&worker->work_done, &worker->lock);
    }
    pthread_mutex_unlock(&worker->lock);
}

void stowaway_single_cb_worker_drain(stowaway_single_cb_worker_t *worker) {
    if (worker == NULL) {
        return;
    }
    pthread_mutex_lock(&worker->lock);
    uint64_t target = worker->enqueued_seq;
    while (worker->completed_seq < target && !worker->shutting_down) {
        pthread_cond_wait(&worker->work_done, &worker->lock);
    }
    pthread_mutex_unlock(&worker->lock);
}

int stowaway_single_cb_worker_qos_applied(const stowaway_single_cb_worker_t *worker) {
    if (worker == NULL) {
        return 0;
    }
    return worker->qos_applied;
}
