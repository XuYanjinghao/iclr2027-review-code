#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/aio_abi.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

enum { ALIGNMENT = 4096 };
enum { WRITE_WORKERS = 4 };

struct write_pipeline {
    int destination_fd;
    void **buffers;
    size_t *lengths;
    off_t *offsets;
    int capacity;
    int *ready_queue;
    int ready_head;
    int ready_tail;
    int ready_count;
    int *free_stack;
    int free_count;
    int stopping;
    int error_number;
    uint64_t bytes_written;
    pthread_mutex_t lock;
    pthread_cond_t ready_condition;
    pthread_cond_t free_condition;
};

static int aio_setup(unsigned int depth, aio_context_t *context) {
    return (int)syscall(__NR_io_setup, depth, context);
}

static int aio_destroy(aio_context_t context) {
    return (int)syscall(__NR_io_destroy, context);
}

static int aio_submit(aio_context_t context, long count, struct iocb **requests) {
    return (int)syscall(__NR_io_submit, context, count, requests);
}

static int aio_getevents(
    aio_context_t context,
    long minimum,
    long maximum,
    struct io_event *events
) {
    return (int)syscall(__NR_io_getevents, context, minimum, maximum, events, NULL);
}

static int submit_all(aio_context_t context, struct iocb **requests, int count) {
    int submitted = 0;
    while (submitted < count) {
        int result = aio_submit(context, count - submitted, requests + submitted);
        if (result < 0 && errno == EINTR) {
            continue;
        }
        if (result <= 0) {
            return result < 0 ? errno : EIO;
        }
        submitted += result;
    }
    return 0;
}

static void prepare_read(
    struct iocb *request,
    int source_fd,
    void *buffer,
    size_t length,
    off_t offset,
    int slot
) {
    memset(request, 0, sizeof(*request));
    request->aio_data = (uint64_t)slot;
    request->aio_lio_opcode = IOCB_CMD_PREAD;
    request->aio_fildes = (uint32_t)source_fd;
    request->aio_buf = (uint64_t)(uintptr_t)buffer;
    request->aio_nbytes = (uint64_t)length;
    request->aio_offset = (int64_t)offset;
}

static int direct_pwrite_full(int fd, const void *buffer, size_t length, off_t offset) {
    size_t completed = 0;
    while (completed < length) {
        ssize_t result = pwrite(fd, (const char *)buffer + completed, length - completed, offset + (off_t)completed);
        if (result < 0 && errno == EINTR) {
            continue;
        }
        if (result <= 0) {
            return result < 0 ? errno : EIO;
        }
        completed += (size_t)result;
    }
    return 0;
}

static void pipeline_error(struct write_pipeline *pipeline, int error_number) {
    pthread_mutex_lock(&pipeline->lock);
    if (pipeline->error_number == 0) {
        pipeline->error_number = error_number ? error_number : EIO;
    }
    pthread_cond_broadcast(&pipeline->free_condition);
    pthread_cond_broadcast(&pipeline->ready_condition);
    pthread_mutex_unlock(&pipeline->lock);
}

static int acquire_free_slot(struct write_pipeline *pipeline) {
    pthread_mutex_lock(&pipeline->lock);
    while (pipeline->free_count == 0 && pipeline->error_number == 0) {
        pthread_cond_wait(&pipeline->free_condition, &pipeline->lock);
    }
    int slot = -1;
    if (pipeline->error_number == 0) {
        slot = pipeline->free_stack[--pipeline->free_count];
    }
    pthread_mutex_unlock(&pipeline->lock);
    return slot;
}

static int enqueue_ready_slot(struct write_pipeline *pipeline, int slot) {
    pthread_mutex_lock(&pipeline->lock);
    if (pipeline->error_number != 0 || pipeline->ready_count >= pipeline->capacity) {
        pthread_mutex_unlock(&pipeline->lock);
        return EIO;
    }
    pipeline->ready_queue[pipeline->ready_tail] = slot;
    pipeline->ready_tail = (pipeline->ready_tail + 1) % pipeline->capacity;
    ++pipeline->ready_count;
    pthread_cond_signal(&pipeline->ready_condition);
    pthread_mutex_unlock(&pipeline->lock);
    return 0;
}

static void *write_worker(void *opaque) {
    struct write_pipeline *pipeline = (struct write_pipeline *)opaque;
    while (1) {
        pthread_mutex_lock(&pipeline->lock);
        while (pipeline->ready_count == 0 && !pipeline->stopping && pipeline->error_number == 0) {
            pthread_cond_wait(&pipeline->ready_condition, &pipeline->lock);
        }
        if (pipeline->error_number != 0 || (pipeline->ready_count == 0 && pipeline->stopping)) {
            pthread_mutex_unlock(&pipeline->lock);
            break;
        }
        int slot = pipeline->ready_queue[pipeline->ready_head];
        pipeline->ready_head = (pipeline->ready_head + 1) % pipeline->capacity;
        --pipeline->ready_count;
        pthread_mutex_unlock(&pipeline->lock);

        int result = direct_pwrite_full(
            pipeline->destination_fd,
            pipeline->buffers[slot],
            pipeline->lengths[slot],
            pipeline->offsets[slot]
        );
        if (result != 0) {
            pipeline_error(pipeline, result);
            break;
        }

        pthread_mutex_lock(&pipeline->lock);
        pipeline->bytes_written += pipeline->lengths[slot];
        pipeline->free_stack[pipeline->free_count++] = slot;
        pthread_cond_signal(&pipeline->free_condition);
        pthread_mutex_unlock(&pipeline->lock);
    }
    return NULL;
}

static int buffered_copy_tail(const char *source, const char *destination, off_t offset, size_t length) {
    if (length == 0) {
        return 0;
    }
    int source_fd = open(source, O_RDONLY | O_CLOEXEC);
    if (source_fd < 0) {
        return errno;
    }
    int destination_fd = open(destination, O_WRONLY | O_CLOEXEC);
    if (destination_fd < 0) {
        int result = errno;
        close(source_fd);
        return result;
    }
    char buffer[ALIGNMENT];
    ssize_t read_result = pread(source_fd, buffer, length, offset);
    int result = 0;
    if (read_result != (ssize_t)length) {
        result = read_result < 0 ? errno : EIO;
    } else {
        ssize_t write_result = pwrite(destination_fd, buffer, length, offset);
        if (write_result != (ssize_t)length) {
            result = write_result < 0 ? errno : EIO;
        }
    }
    if (result == 0 && fsync(destination_fd) != 0) {
        result = errno;
    }
    close(destination_fd);
    close(source_fd);
    return result;
}

static double elapsed_seconds(const struct timespec *start, const struct timespec *end) {
    return (double)(end->tv_sec - start->tv_sec) + (double)(end->tv_nsec - start->tv_nsec) / 1.0e9;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: %s SOURCE DESTINATION [CHUNK_MIB] [IO_DEPTH]\n", argv[0]);
        return 2;
    }
    long chunk_mib = argc >= 4 ? strtol(argv[3], NULL, 10) : 1;
    long io_depth = argc >= 5 ? strtol(argv[4], NULL, 10) : 32;
    if (chunk_mib < 1 || chunk_mib > 64 || io_depth < 1 || io_depth > 128) {
        fprintf(stderr, "CHUNK_MIB must be 1..64 and IO_DEPTH must be 1..128\n");
        return 2;
    }

    struct stat source_stat;
    if (stat(argv[1], &source_stat) != 0 || !S_ISREG(source_stat.st_mode)) {
        fprintf(stderr, "cannot stat regular source %s: %s\n", argv[1], strerror(errno));
        return 3;
    }
    off_t aligned_size = source_stat.st_size - (source_stat.st_size % ALIGNMENT);
    size_t tail_size = (size_t)(source_stat.st_size - aligned_size);
    size_t chunk_bytes = (size_t)chunk_mib << 20;
    int capacity = (int)io_depth * 2;

    int source_fd = open(argv[1], O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (source_fd < 0) {
        fprintf(stderr, "cannot open source with O_DIRECT: %s\n", strerror(errno));
        return 3;
    }
    int destination_fd = open(
        argv[2], O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, source_stat.st_mode & 0777
    );
    if (destination_fd < 0) {
        fprintf(stderr, "cannot open destination with O_DIRECT: %s\n", strerror(errno));
        close(source_fd);
        return 3;
    }
    aio_context_t read_context = 0;
    if (aio_setup((unsigned int)io_depth, &read_context) != 0) {
        fprintf(stderr, "io_setup failed: %s\n", strerror(errno));
        close(destination_fd);
        close(source_fd);
        return 4;
    }

    void **buffers = calloc((size_t)capacity, sizeof(*buffers));
    size_t *lengths = calloc((size_t)capacity, sizeof(*lengths));
    off_t *offsets = calloc((size_t)capacity, sizeof(*offsets));
    int *ready_queue = calloc((size_t)capacity, sizeof(*ready_queue));
    int *free_stack = calloc((size_t)capacity, sizeof(*free_stack));
    struct iocb *requests = calloc((size_t)capacity, sizeof(*requests));
    struct io_event *events = calloc((size_t)io_depth, sizeof(*events));
    if (buffers == NULL || lengths == NULL || offsets == NULL || ready_queue == NULL ||
        free_stack == NULL || requests == NULL || events == NULL) {
        fprintf(stderr, "cannot allocate pipeline state\n");
        aio_destroy(read_context);
        close(destination_fd);
        close(source_fd);
        return 4;
    }
    int result = 0;
    for (int index = 0; index < capacity; ++index) {
        if (posix_memalign(&buffers[index], ALIGNMENT, chunk_bytes) != 0) {
            result = ENOMEM;
            break;
        }
        free_stack[index] = index;
    }

    struct write_pipeline pipeline = {
        .destination_fd = destination_fd,
        .buffers = buffers,
        .lengths = lengths,
        .offsets = offsets,
        .capacity = capacity,
        .ready_queue = ready_queue,
        .ready_head = 0,
        .ready_tail = 0,
        .ready_count = 0,
        .free_stack = free_stack,
        .free_count = capacity,
        .stopping = 0,
        .error_number = 0,
        .bytes_written = 0,
        .lock = PTHREAD_MUTEX_INITIALIZER,
        .ready_condition = PTHREAD_COND_INITIALIZER,
        .free_condition = PTHREAD_COND_INITIALIZER,
    };
    pthread_t writers[WRITE_WORKERS];
    int writers_started = 0;
    if (result == 0) {
        for (; writers_started < WRITE_WORKERS; ++writers_started) {
            int thread_result = pthread_create(&writers[writers_started], NULL, write_worker, &pipeline);
            if (thread_result != 0) {
                result = thread_result;
                break;
            }
        }
    }

    struct timespec start;
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    off_t next_offset = 0;
    int reads_in_flight = 0;
    while (result == 0 && reads_in_flight < io_depth && next_offset < aligned_size) {
        int slot = acquire_free_slot(&pipeline);
        if (slot < 0) {
            result = EIO;
            break;
        }
        off_t remaining = aligned_size - next_offset;
        size_t length = remaining < (off_t)chunk_bytes ? (size_t)remaining : chunk_bytes;
        lengths[slot] = length;
        offsets[slot] = next_offset;
        prepare_read(&requests[slot], source_fd, buffers[slot], length, next_offset, slot);
        struct iocb *request = &requests[slot];
        result = submit_all(read_context, &request, 1);
        if (result == 0) {
            ++reads_in_flight;
            next_offset += (off_t)length;
        }
    }

    while (result == 0 && reads_in_flight > 0) {
        int event_count = aio_getevents(read_context, 1, io_depth, events);
        if (event_count < 0 && errno == EINTR) {
            continue;
        }
        if (event_count <= 0) {
            result = event_count < 0 ? errno : EIO;
            break;
        }
        for (int event_index = 0; result == 0 && event_index < event_count; ++event_index) {
            int slot = (int)events[event_index].data;
            if (slot < 0 || slot >= capacity || events[event_index].res < 0 ||
                (size_t)events[event_index].res != lengths[slot]) {
                result = events[event_index].res < 0 ? (int)-events[event_index].res : EIO;
                break;
            }
            --reads_in_flight;
            result = enqueue_ready_slot(&pipeline, slot);
            if (result != 0) {
                break;
            }
            if (next_offset < aligned_size) {
                int next_slot = acquire_free_slot(&pipeline);
                if (next_slot < 0) {
                    result = EIO;
                    break;
                }
                off_t remaining = aligned_size - next_offset;
                size_t length = remaining < (off_t)chunk_bytes ? (size_t)remaining : chunk_bytes;
                lengths[next_slot] = length;
                offsets[next_slot] = next_offset;
                prepare_read(
                    &requests[next_slot], source_fd, buffers[next_slot], length, next_offset, next_slot
                );
                struct iocb *request = &requests[next_slot];
                result = submit_all(read_context, &request, 1);
                if (result == 0) {
                    ++reads_in_flight;
                    next_offset += (off_t)length;
                }
            }
        }
    }

    pthread_mutex_lock(&pipeline.lock);
    pipeline.stopping = 1;
    pthread_cond_broadcast(&pipeline.ready_condition);
    pthread_mutex_unlock(&pipeline.lock);
    for (int index = 0; index < writers_started; ++index) {
        pthread_join(writers[index], NULL);
    }
    if (result == 0 && pipeline.error_number != 0) {
        result = pipeline.error_number;
    }
    uint64_t copied = pipeline.bytes_written;
    if (result == 0 && fsync(destination_fd) != 0) {
        result = errno;
    }
    aio_destroy(read_context);
    close(destination_fd);
    close(source_fd);
    if (result == 0) {
        result = buffered_copy_tail(argv[1], argv[2], aligned_size, tail_size);
        copied += tail_size;
    }
    if (result == 0) {
        int final_fd = open(argv[2], O_WRONLY | O_CLOEXEC);
        if (final_fd < 0 || ftruncate(final_fd, source_stat.st_size) != 0 || fsync(final_fd) != 0) {
            result = errno ? errno : EIO;
        }
        if (final_fd >= 0) {
            close(final_fd);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &end);

    for (int index = 0; index < capacity; ++index) {
        free(buffers[index]);
    }
    free(events);
    free(requests);
    free(free_stack);
    free(ready_queue);
    free(offsets);
    free(lengths);
    free(buffers);

    if (result != 0) {
        fprintf(stderr, "direct copy failed: %s\n", strerror(result));
        return 5;
    }
    double seconds = elapsed_seconds(&start, &end);
    double mib_per_second = seconds > 0.0 ? ((double)source_stat.st_size / 1048576.0) / seconds : 0.0;
    printf(
        "{\"bytes\":%" PRIu64 ",\"seconds\":%.6f,\"mib_per_second\":%.3f,\"io_depth\":%ld}\n",
        copied, seconds, mib_per_second, io_depth
    );
    return 0;
}
