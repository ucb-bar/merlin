/* Newlib platform hooks for the default single-core RV64 runtime. Static MLIR
 * temporaries belong in compiler-sized arenas. This bounded heap supports
 * libc and the remaining dynamic allocations. The linker places it in BSS
 * before the startup code's TLS and stack. */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>
#include <sys/types.h>

#ifndef MERLIN_RV64_HEAP_BYTES
#define MERLIN_RV64_HEAP_BYTES (1024 * 1024)
#endif

/* The RV64 psABI requires 16-byte alignment for long double. */
static _Alignas(16) unsigned char heap[MERLIN_RV64_HEAP_BYTES];
static size_t used;

void *_sbrk(ptrdiff_t delta) {
    size_t previous = used;
    size_t count = delta >= 0 ? (size_t)delta : (size_t)(-(delta + 1)) + 1;
    if ((delta >= 0 && count > sizeof(heap) - used) || (delta < 0 && count > used)) {
        errno = ENOMEM;
        return (void *)(intptr_t)-1;
    }
    used = delta >= 0 ? used + count : used - count;
    return heap + previous;
}

/* The riscv-tests startup exports these HTIF mailboxes. Forward Newlib's
 * byte-oriented writes through the same protocol as the startup console. */
extern volatile uint64_t tohost, fromhost;

int _close(int fd) {
    if (fd >= 0 && fd <= 2)
        return 0;
    errno = EBADF;
    return -1;
}

off_t _lseek(int fd, off_t offset, int whence) {
    (void)offset;
    (void)whence;
    errno = fd >= 0 && fd <= 2 ? ESPIPE : EBADF;
    return -1;
}

ssize_t _read(int fd, void *data, size_t bytes) {
    (void)data;
    (void)bytes;
    if (fd == 0)
        return 0;  /* The benchmark console has no input stream. */
    errno = EBADF;
    return -1;
}

int _fstat(int fd, struct stat *status) {
    if (fd < 0 || fd > 2) {
        errno = EBADF;
        return -1;
    }
    *status = (struct stat){ .st_mode = S_IFCHR };
    return 0;
}

int _isatty(int fd) {
    if (fd >= 0 && fd <= 2)
        return 1;
    errno = EBADF;
    return 0;
}

ssize_t _write(int fd, const void *data, size_t bytes) {
    if (fd != 1 && fd != 2) {
        errno = EBADF;
        return -1;
    }
    enum { SYS_WRITE = 64 };
    _Alignas(64) volatile uint64_t request[8] = {SYS_WRITE, fd, (uintptr_t)data, bytes};
    __sync_synchronize();
    tohost = (uintptr_t)request;
    while (fromhost == 0) {
    }
    fromhost = 0;
    __sync_synchronize();
    ssize_t result = (ssize_t)request[0];
    if (result < 0) {
        errno = -result;
        return -1;
    }
    return result;
}
