// Parallel routed-expert reader. See include/stowaway_expert_io.h for why this
// exists: the device sustains ~3.2 GB/s on four concurrent expert-sized reads and
// v3.x was reaching ~0.62 GB/s by fetching one at a time on the calling thread.

#include "include/stowaway_expert_io.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

#define STOWAWAY_IO_MAX_THREADS 16
#define STOWAWAY_IO_AFFINITY_BASE 2

static pthread_once_t pcore_env_once = PTHREAD_ONCE_INIT;
static int pcore_pinning_enabled = 1;

static void init_pcore_pinning_config(void) {
    const char *raw = getenv("STOWAWAY_PIN_PCORES");
    if (raw != NULL && strcmp(raw, "0") == 0) {
        pcore_pinning_enabled = 0;
        return;
    }
    pcore_pinning_enabled = 1;
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
}

/// Best-effort P-core binding for a ParallelExpertReader worker thread.
/// Gracefully falls back when the sysctl or Mach affinity policy is denied.
static void pin_worker_to_pcore(int slot) {
    if (!pcore_pinning_enabled) {
        return;
    }
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    char cluster = 'P';
    (void)sysctlbyname("kern.sched_thread_bind_cluster_type", NULL, NULL, &cluster, 1);
    thread_affinity_policy_data_t policy;
    policy.affinity_tag = STOWAWAY_IO_AFFINITY_BASE + slot;
    mach_port_t self_port = mach_thread_self();
    (void)thread_policy_set(self_port,
                            THREAD_AFFINITY_POLICY,
                            (thread_policy_t)&policy,
                            THREAD_AFFINITY_POLICY_COUNT);
    mach_port_deallocate(mach_task_self(), self_port);
}

struct stowaway_expert_reader {
    int fds[STOWAWAY_IO_MAX_THREADS];
    int threads;
    size_t expert_stride;

    pthread_t workers[STOWAWAY_IO_MAX_THREADS];
    pthread_mutex_t lock;
    pthread_cond_t work_ready;   // a batch was published, or shutdown
    pthread_cond_t work_done;    // outstanding hit zero
    pthread_cond_t batch_idle;   // prior submitter cleared the published batch

    // Current batch. Valid only while outstanding > 0.
    const uint32_t *expert_ids;   // one of these two is non-NULL
    const uint64_t *offsets;
    void *const *destinations;
    size_t count;
    size_t next_index;           // claimed by workers
    size_t outstanding;          // published minus completed
    int first_errno;
    int shutting_down;
    uint64_t generation;         // so a worker cannot re-run a finished batch
};

/// Reads one expert with `pread`, looping because a short read is legal.
static int read_one(int fd, void *dst, size_t stride, uint64_t byte_offset) {
    unsigned char *out = (unsigned char *)dst;
    off_t base = (off_t)byte_offset;
    size_t done = 0;
    while (done < stride) {
        ssize_t got = pread(fd, out + done, stride - done, base + (off_t)done);
        if (got > 0) {
            done += (size_t)got;
            continue;
        }
        if (got == 0) {
            return EIO;               // short file: the caller's offsets are wrong
        }
        if (errno == EINTR) {
            continue;
        }
        return errno;
    }
    return 0;
}

static void *worker_main(void *arg) {
    stowaway_expert_reader *r = (stowaway_expert_reader *)arg;
    // Each worker owns one descriptor, so index it by position in the pool.
    int slot = -1;
    pthread_mutex_lock(&r->lock);
    for (int i = 0; i < r->threads; ++i) {
        if (pthread_equal(r->workers[i], pthread_self())) {
            slot = i;
            break;
        }
    }
    pthread_mutex_unlock(&r->lock);
    if (slot < 0) {
        return NULL;
    }
    pin_worker_to_pcore(slot);
    int fd = r->fds[slot];

    pthread_mutex_lock(&r->lock);
    for (;;) {
        while (!r->shutting_down && r->next_index >= r->count) {
            pthread_cond_wait(&r->work_ready, &r->lock);
        }
        if (r->shutting_down) {
            break;
        }
        size_t index = r->next_index++;
        uint64_t offset = r->offsets != NULL
            ? r->offsets[index]
            : (uint64_t)r->expert_ids[index] * (uint64_t)r->expert_stride;
        void *dst = r->destinations[index];
        pthread_mutex_unlock(&r->lock);

        int rc = read_one(fd, dst, r->expert_stride, offset);

        pthread_mutex_lock(&r->lock);
        if (rc != 0 && r->first_errno == 0) {
            r->first_errno = rc;
        }
        if (--r->outstanding == 0) {
            pthread_cond_signal(&r->work_done);
        }
    }
    pthread_mutex_unlock(&r->lock);
    return NULL;
}

stowaway_expert_reader *stowaway_expert_reader_create(const char *path,
                                               size_t expert_stride,
                                               int threads,
                                               int bypass_cache,
                                               int *out_errno) {
    if (out_errno) {
        *out_errno = 0;
    }
    if (path == NULL || expert_stride == 0) {
        if (out_errno) { *out_errno = EINVAL; }
        return NULL;
    }
    if (threads < 1) { threads = 1; }
    if (threads > STOWAWAY_IO_MAX_THREADS) { threads = STOWAWAY_IO_MAX_THREADS; }

    stowaway_expert_reader *r = (stowaway_expert_reader *)calloc(1, sizeof(*r));
    if (r == NULL) {
        if (out_errno) { *out_errno = ENOMEM; }
        return NULL;
    }
    r->expert_stride = expert_stride;
    r->threads = threads;
    for (int i = 0; i < STOWAWAY_IO_MAX_THREADS; ++i) {
        r->fds[i] = -1;
    }

    // One descriptor per worker: pread does not use the shared offset, but
    // separate descriptors keep the kernel's per-fd state uncontended.
    for (int i = 0; i < threads; ++i) {
        r->fds[i] = open(path, O_RDONLY);
        if (r->fds[i] >= 0 && bypass_cache) {
            // Bounded memory is a correctness contract. Silently continuing
            // without F_NOCACHE would create an undeclared page-cache working
            // set, so an unsupported descriptor must fail the reader.
            if (fcntl(r->fds[i], F_NOCACHE, 1) != 0) {
                int err = errno;
                close(r->fds[i]);
                r->fds[i] = -1;
                for (int j = 0; j < i; ++j) { close(r->fds[j]); }
                free(r);
                if (out_errno) { *out_errno = err; }
                return NULL;
            }
        }
        if (r->fds[i] < 0) {
            int err = errno;
            for (int j = 0; j < i; ++j) { close(r->fds[j]); }
            free(r);
            if (out_errno) { *out_errno = err; }
            return NULL;
        }
    }

    if (pthread_mutex_init(&r->lock, NULL) != 0) {
        goto sync_init_failed;
    }
    if (pthread_cond_init(&r->work_ready, NULL) != 0) {
        pthread_mutex_destroy(&r->lock);
        goto sync_init_failed;
    }
    if (pthread_cond_init(&r->work_done, NULL) != 0) {
        pthread_cond_destroy(&r->work_ready);
        pthread_mutex_destroy(&r->lock);
        goto sync_init_failed;
    }
    if (pthread_cond_init(&r->batch_idle, NULL) != 0) {
        pthread_cond_destroy(&r->work_done);
        pthread_cond_destroy(&r->work_ready);
        pthread_mutex_destroy(&r->lock);
        goto sync_init_failed;
    }

    // Configure process-wide threading once before spawning workers so
    // `setenv` never races with worker threads under TSan.
    pthread_once(&pcore_env_once, init_pcore_pinning_config);

    // Publish thread identities under the lock before any worker looks for its
    // own slot, otherwise a fast worker can fail to find itself.
    pthread_mutex_lock(&r->lock);
    int started = 0;
    for (int i = 0; i < threads; ++i) {
        if (pthread_create(&r->workers[i], NULL, worker_main, r) != 0) {
            break;
        }
        started++;
    }
    if (started < threads) {
        // Bring up whatever started, then fail: a partial pool would silently
        // read at a fraction of the requested rate.
        r->shutting_down = 1;
        r->threads = started;
        pthread_cond_broadcast(&r->work_ready);
        pthread_mutex_unlock(&r->lock);
        for (int i = 0; i < started; ++i) { pthread_join(r->workers[i], NULL); }
        for (int j = 0; j < threads; ++j) { close(r->fds[j]); }
        pthread_cond_destroy(&r->work_ready);
        pthread_cond_destroy(&r->work_done);
        pthread_cond_destroy(&r->batch_idle);
        pthread_mutex_destroy(&r->lock);
        free(r);
        if (out_errno) { *out_errno = EAGAIN; }
        return NULL;
    }
    pthread_mutex_unlock(&r->lock);
    return r;

sync_init_failed:
    for (int j = 0; j < threads; ++j) { close(r->fds[j]); }
    free(r);
    if (out_errno) { *out_errno = ENOMEM; }
    return NULL;
}

void stowaway_expert_reader_destroy(stowaway_expert_reader *r) {
    if (r == NULL) {
        return;
    }
    pthread_mutex_lock(&r->lock);
    r->shutting_down = 1;
    pthread_cond_broadcast(&r->work_ready);
    pthread_mutex_unlock(&r->lock);
    for (int i = 0; i < r->threads; ++i) {
        pthread_join(r->workers[i], NULL);
    }
    for (int i = 0; i < STOWAWAY_IO_MAX_THREADS; ++i) {
        if (r->fds[i] >= 0) { close(r->fds[i]); }
    }
    pthread_cond_destroy(&r->work_ready);
    pthread_cond_destroy(&r->work_done);
    pthread_cond_destroy(&r->batch_idle);
    pthread_mutex_destroy(&r->lock);
    free(r);
}

static int submit_batch(stowaway_expert_reader *r,
                        const uint32_t *expert_ids,
                        const uint64_t *offsets,
                        void *const *destinations,
                        size_t count) {
    // Fast path for a single miss (the dominant case at 85-95% cache hit
    // rates): read inline via stateless pread() on fd 0 instead of taking the
    // batch mutex, waking all worker threads with pthread_cond_broadcast, and
    // putting the caller to sleep.
    if (count == 1) {
        int fd = r->fds[0];
        if (fd < 0) { return EBADF; }
        uint64_t offset = offsets != NULL
            ? offsets[0]
            : (uint64_t)expert_ids[0] * (uint64_t)r->expert_stride;
        return read_one(fd, destinations[0], r->expert_stride, offset);
    }

    pthread_mutex_lock(&r->lock);
    // A caller owns the published pointers until its workers finish and it
    // clears the batch below. Without this predicate a second caller could
    // overwrite those pointers while the first caller was waiting, corrupting
    // destinations and leaving both callers blocked on the wrong outstanding
    // count.
    while (r->count > 0 && !r->shutting_down) {
        pthread_cond_wait(&r->batch_idle, &r->lock);
    }
    if (r->shutting_down) {
        pthread_mutex_unlock(&r->lock);
        return ECANCELED;
    }
    r->offsets = offsets;
    r->expert_ids = expert_ids;
    r->destinations = destinations;
    r->count = count;
    r->next_index = 0;
    r->outstanding = count;
    r->first_errno = 0;
    r->generation++;
    pthread_cond_broadcast(&r->work_ready);
    while (r->outstanding > 0) {
        pthread_cond_wait(&r->work_done, &r->lock);
    }
    int rc = r->first_errno;
    // Leave the batch empty so idle workers block instead of spinning on a
    // consumed batch.
    r->count = 0;
    r->next_index = 0;
    r->expert_ids = NULL;
    r->offsets = NULL;
    r->destinations = NULL;
    pthread_cond_broadcast(&r->batch_idle);
    pthread_mutex_unlock(&r->lock);
    return rc;
}

int stowaway_expert_reader_fetch(stowaway_expert_reader *r,
                              const uint32_t *expert_ids,
                              void *const *destinations,
                              size_t count) {
    if (r == NULL || (count > 0 && (expert_ids == NULL || destinations == NULL))) {
        return EINVAL;
    }
    if (count == 0) { return 0; }
    return submit_batch(r, expert_ids, NULL, destinations, count);
}

int stowaway_expert_reader_fetch_offsets(stowaway_expert_reader *r,
                                     const uint64_t *offsets,
                                     void *const *destinations,
                                     size_t count) {
    if (r == NULL || (count > 0 && (offsets == NULL || destinations == NULL))) {
        return EINVAL;
    }
    if (count == 0) { return 0; }
    return submit_batch(r, NULL, offsets, destinations, count);
}

int stowaway_expert_reader_fetch_direct(stowaway_expert_reader *r,
                                     const uint64_t *offsets,
                                     void *const *destinations,
                                     size_t count) {
    if (r == NULL || (count > 0 && (offsets == NULL || destinations == NULL))) {
        return EINVAL;
    }
    if (count == 0) { return 0; }
    // Use the last worker's already-open F_NOCACHE descriptor via stateless
    // pread(): no shared seek offset, no mutex contention with submit_batch,
    // and zero extra file descriptors.
    int fd = r->fds[r->threads > 0 ? r->threads - 1 : 0];
    if (fd < 0) { return EBADF; }
    for (size_t i = 0; i < count; ++i) {
        int rc = read_one(fd, destinations[i], r->expert_stride, offsets[i]);
        if (rc != 0) { return rc; }
    }
    return 0;
}


int stowaway_expert_reader_threads(const stowaway_expert_reader *r) {
    return r == NULL ? 0 : r->threads;
}
