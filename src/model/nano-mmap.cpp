#include "nano-mmap.h"

#include "nano-impl.h"

#include "ggml.h"

#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <cerrno>
#include <algorithm>

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #include <fcntl.h>
        #include <sys/stat.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
        #endif
        #if defined(_POSIX_MEMLOCK_RANGE)
            #include <sys/resource.h>
        #endif
            #include <limits.h>
            #include <sys/syscall.h>
            #include <sys/uio.h>
            #if __has_include(<linux/io_uring.h>)
                #include <linux/io_uring.h>
                #define NANO_HAS_IO_URING 1
            #endif
    #endif
#endif

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>


#    define nano_mmap_ftell ftello
#    define nano_mmap_fseek fseeko

// TODO: consider moving to nano-impl.h if needed in more places

// nano_file

struct nano_file::impl {
    impl(const char * fname, const char * mode, [[maybe_unused]] const bool use_direct_io = false) : fname(fname) {
        // Try unbuffered I/O for read only
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            if (init_fd()) {
                NANO_LOG_INFO("%s: file '%s' opened with direct I/O (alignment: %zu bytes)\n",
                               __func__, fname, alignment);
                return;
            }
            NANO_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                           fname, strerror(errno));
        }
        init_fp(mode);
    }

    bool init_fd() {
        fd = open(fname.c_str(), O_RDONLY | O_DIRECT);

        if (fd != -1) {
            struct stat file_stats{};
            fstat(fd, &file_stats);

            size = file_stats.st_size;
            alignment = file_stats.st_blksize;

            off_t ret = lseek(fd, 0, SEEK_SET);
            if (ret == -1) {
                throw std::runtime_error(format("seek error: %s", strerror(errno)));
            }
            return true;
        }
        return false;
    }

    void init_fp(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        if (fd == -1) {
            off_t ret = nano_mmap_ftell(fp);
            if (ret == -1) {
                throw std::runtime_error(format("ftell error: %s", strerror(errno)));
            }

            return (size_t) ret;
        }

        off_t pos = lseek(fd, 0, SEEK_CUR);
        if (pos == -1) {
            throw std::runtime_error(format("lseek error: %s", strerror(errno)));
        }
        return (size_t) pos;
    }

    void seek(size_t offset, int whence) const {
        off_t ret = 0;
        if (fd == -1) {
            ret = nano_mmap_fseek(fp, offset, whence);
        } else {
            ret = lseek(fd, offset, whence);
        }
        if (ret == -1) {
            throw std::runtime_error(format("seek error: %s", strerror(errno)));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        errno = 0;
        if (fd == -1) {
            const size_t read_offset = tell();
            const size_t to_read = std::min(len, size - read_offset);

            std::size_t ret = std::fread(ptr, to_read, 1, fp);
            if (ferror(fp)) {
                throw std::runtime_error(format("read error: %s", strerror(errno)));
            }
            if (to_read > 0 && ret != 1) {
                throw std::runtime_error("unexpectedly reached end of file");
            }
        } else {
            size_t bytes_read = 0;
            while (bytes_read < len) {
                const size_t to_read = len - bytes_read;
                ssize_t ret = ::read(fd, reinterpret_cast<char *>(ptr) + bytes_read, to_read);

                if (ret == -1) {
                    if (errno == EINTR) {
                        continue;
                    }
                    if (errno == EFAULT || errno == EINVAL || errno == EIO) {
                        NANO_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                                       __func__, fname.c_str(), strerror(errno));
                        const size_t read_offset = tell();
                        close(fd);
                        fd = -1;
                        alignment = 1;
                        init_fp("rb");
                        seek(read_offset, SEEK_SET);
                        read_raw_unsafe(static_cast<char *>(ptr) + bytes_read, to_read);
                        return;
                    }
                    throw std::runtime_error(format("read error: %s", strerror(errno)));
                }
                if (ret == 0) {
                    off_t pos = lseek(fd, 0, SEEK_CUR);
                    if (pos != -1 && (size_t) pos == size) {
                        std::memset(reinterpret_cast<char *>(ptr) + bytes_read, 0, len - bytes_read);
                        return;
                    }
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += (size_t) ret;
            }
        }
    }

    void read_aligned_chunk(void * dest, size_t len) {
        size_t offset = tell();
        off_t aligned_offset = offset & ~(alignment - 1);
        off_t offset_from_alignment = offset - aligned_offset;
        size_t bytes_to_read = (offset_from_alignment + len + alignment - 1) & ~(alignment - 1);

        // stage through a bounded buffer, so that a large tensor is not held in memory twice while it loads
        const size_t buffer_size = std::min<size_t>(bytes_to_read, NANO_DIRECT_IO_BUFFER_SIZE);

        void * raw_buffer = nullptr;
        int ret = posix_memalign(&raw_buffer, alignment, buffer_size);
        if (ret != 0) {
            NANO_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                           __func__, fname.c_str(), strerror(ret));
            close(fd);
            fd = -1;
            alignment = 1;
            init_fp("rb");
            seek(offset, SEEK_SET);
            read_raw_unsafe(dest, len);
            return;
        }

        struct aligned_buffer_deleter {
            void operator()(void * p) const { free(p); }
        };
        std::unique_ptr<void, aligned_buffer_deleter> buffer(raw_buffer);

        seek(aligned_offset, SEEK_SET);

        size_t skip   = offset_from_alignment;
        size_t copied = 0;
        for (size_t done = 0; done < bytes_to_read; ) {
            const size_t n = std::min(buffer_size, bytes_to_read - done);
            read_raw_unsafe(buffer.get(), n);

            const size_t count = std::min(n - skip, len - copied);
            memcpy(reinterpret_cast<char *>(dest) + copied, reinterpret_cast<char *>(buffer.get()) + skip, count);

            copied += count;
            skip    = 0;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    bool has_direct_io() const {
        return fd != -1 && alignment > 1;
    }

    ~impl() {
        if (fd != -1) {
            close(fd);
        } else if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
    int fd = -1;
    std::string fname;

    size_t read_alignment() const {
        return alignment;
    }

    size_t alignment = 1;

    FILE * fp{};
    size_t size{};
    bool owns_fp = true;
};

nano_file::nano_file(const char * fname, const char * mode, const bool use_direct_io) :
    pimpl(std::make_unique<impl>(fname, mode, use_direct_io)) {}

nano_file::nano_file(FILE * file) : pimpl(std::make_unique<impl>(file)) {}

nano_file::~nano_file() = default;

size_t nano_file::tell() const { return pimpl->tell(); }
size_t nano_file::size() const { return pimpl->size; }

size_t nano_file::read_alignment() const { return pimpl->read_alignment(); }
bool nano_file::has_direct_io() const { return pimpl->has_direct_io(); }

const char * nano_file::path() const { return pimpl->fname.c_str(); }

int nano_file::file_id() const {
    if (pimpl->fd != -1) {
        return pimpl->fd;
    }
#if defined(fileno)
    return fileno(pimpl->fp);
#else
    return ::fileno(pimpl->fp);
#endif
}

void nano_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }
void nano_file::read_raw(void * ptr, size_t len) { pimpl->read_raw(ptr, len); }
void nano_file::read_raw_unsafe(void * ptr, size_t len) { pimpl->read_raw_unsafe(ptr, len); }

// nano_mmap

#if defined(_POSIX_MAPPED_FILES)
// merge `ranges` and return their complement within [0, limit)
static nano_mmap::ranges ranges_complement(nano_mmap::ranges ranges, size_t limit) {
    nano_mmap::ranges res;
    std::sort(ranges.begin(), ranges.end());

    size_t pos = 0;
    for (const auto & range : ranges) {
        const size_t beg = std::min(range.first,  limit);
        const size_t end = std::min(range.second, limit);
        if (beg > pos) {
            res.emplace_back(pos, beg);
        }
        pos = std::max(pos, end);
    }
    if (pos < limit) {
        res.emplace_back(pos, limit);
    }

    return res;
}
#endif

struct nano_mmap::impl {
#ifdef _POSIX_MAPPED_FILES
    std::vector<std::pair<size_t, size_t>> mapped_fragments;

    impl(struct nano_file * file, size_t prefetch, bool numa, const nano_mmap::ranges & lazy_ranges) {
        size = file->size();
        int fd = file->file_id();
        int flags = MAP_SHARED;
        if (numa) { prefetch = 0; }
        if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)) {
            NANO_LOG_WARN("warning: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n",
                    strerror(errno));
        }
        // MAP_POPULATE would fault in the lazy ranges too
        if (prefetch && lazy_ranges.empty()) { flags |= MAP_POPULATE; }
        addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
        }

        // page-aligned madvise over [beg, end), clamped to the file
        auto advise = [&](size_t beg, size_t end, int advice, const char * name) {
            const size_t page_size = sysconf(_SC_PAGESIZE);
            beg = beg & ~(page_size - 1);
            end = std::min((end + page_size - 1) & ~(page_size - 1), file->size());
            if (beg >= end) {
                return;
            }
            if (posix_madvise((char *) addr + beg, end - beg, advice)) {
                NANO_LOG_WARN("warning: posix_madvise(.., %s) failed: %s\n", name, strerror(errno));
            }
        };

        if (prefetch > 0) {
            for (const auto & range : ranges_complement(lazy_ranges, std::min(file->size(), prefetch))) {
                advise(range.first, range.second, POSIX_MADV_WILLNEED, "POSIX_MADV_WILLNEED");
            }
        }
        for (const auto & range : lazy_ranges) {
            advise(range.first, range.second, POSIX_MADV_RANDOM, "POSIX_MADV_RANDOM");
        }
        if (numa) {
            if (posix_madvise(addr, file->size(), POSIX_MADV_RANDOM)) {
                NANO_LOG_WARN("warning: posix_madvise(.., POSIX_MADV_RANDOM) failed: %s\n",
                        strerror(errno));
            }
        }

        mapped_fragments.emplace_back(0, file->size());
    }

    static void align_range(size_t * first, size_t * last, size_t page_size) {
        size_t offset_in_page = *first & (page_size - 1);
        size_t offset_to_page = offset_in_page == 0 ? 0 : page_size - offset_in_page;
        *first += offset_to_page;

        *last = *last & ~(page_size - 1);

        if (*last <= *first) {
            *last = *first;
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        int page_size = sysconf(_SC_PAGESIZE);
        align_range(&first, &last, page_size);
        size_t len = last - first;

        if (len == 0) {
            return;
        }

        GGML_ASSERT(first % page_size == 0);
        GGML_ASSERT(last % page_size == 0);
        GGML_ASSERT(last > first);

        void * next_page_start = (uint8_t *) addr + first;

        if (munmap(next_page_start, len)) {
            NANO_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
        }

        std::vector<std::pair<size_t, size_t>> new_mapped_fragments;
        for (const auto & frag : mapped_fragments) {
            if (frag.first < first && frag.second > last) {
                new_mapped_fragments.emplace_back(frag.first, first);
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first < first && frag.second > first) {
                new_mapped_fragments.emplace_back(frag.first, first);
            } else if (frag.first < last && frag.second > last) {
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first >= first && frag.second <= last) {
            } else {
                new_mapped_fragments.push_back(frag);
            }
        }
        mapped_fragments = std::move(new_mapped_fragments);
    }

    ~impl() {
        for (const auto & frag : mapped_fragments) {
            if (munmap((char *) addr + frag.first, frag.second - frag.first)) {
                NANO_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
            }
        }
    }
#else
    impl(struct nano_file * file, size_t prefetch, bool numa, const nano_mmap::ranges & lazy_ranges) {
        GGML_UNUSED(file);
        GGML_UNUSED(prefetch);
        GGML_UNUSED(numa);
        GGML_UNUSED(lazy_ranges);

        throw std::runtime_error("mmap not supported");
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }
#endif

    void * addr;
    size_t size;
};

nano_mmap::nano_mmap(struct nano_file * file, size_t prefetch, bool numa,
        const ranges & lazy_ranges) : pimpl(std::make_unique<impl>(file, prefetch, numa, lazy_ranges)) {}
nano_mmap::~nano_mmap() = default;

size_t nano_mmap::size() const { return pimpl->size; }
void * nano_mmap::addr() const { return pimpl->addr; }

void nano_mmap::unmap_fragment(size_t first, size_t last) { pimpl->unmap_fragment(first, last); }

#if defined(_POSIX_MEMLOCK_RANGE)
const bool nano_mmap::SUPPORTED  = true;
#else
const bool nano_mmap::SUPPORTED  = false;
#endif

// nano_mlock

struct nano_mlock::impl {
#ifdef _POSIX_MEMLOCK_RANGE
    static size_t lock_granularity() {
        return (size_t) sysconf(_SC_PAGESIZE);
    }

    bool raw_lock(const void * addr, size_t size) const {
        if (!mlock(addr, size)) {
            return true;
        }

#define MLOCK_SUGGESTION \
        "Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root).\n"

        char* errmsg = std::strerror(errno);
        bool suggest = (errno == ENOMEM);
        struct rlimit lock_limit;
        if (suggest && getrlimit(RLIMIT_MEMLOCK, &lock_limit)) {
            suggest = false;
        }
        if (suggest && ((uint64_t)lock_limit.rlim_max > (uint64_t)lock_limit.rlim_cur + size)) {
            suggest = false;
        }

        NANO_LOG_WARN("warning: failed to mlock %zu-byte buffer (after previously locking %zu bytes): %s\n%s",
                size, this->size, errmsg, suggest ? MLOCK_SUGGESTION : "");
        return false;
    }

    static void raw_unlock(void * addr, size_t size) {
        if (munlock(addr, size)) {
            NANO_LOG_WARN("warning: failed to munlock buffer: %s\n", std::strerror(errno));
        }
    }
#else
    static size_t lock_granularity() {
        return (size_t) 65536;
    }

    bool raw_lock(const void * addr, size_t len) const {
        NANO_LOG_WARN("warning: mlock not supported on this system\n");
        return false;
    }

    static void raw_unlock(const void * addr, size_t len) {}
#endif

    impl() : addr(NULL), pad(0), size(0), failed_already(false) {}

    void init(void * ptr) {
        GGML_ASSERT(addr == NULL && size == 0);
        // whole pages, from the one that holds the first byte
        pad  = (uintptr_t) ptr & (lock_granularity() - 1);
        addr = (uint8_t *) ptr - pad;
    }

    void grow_to(size_t target_size) {
        GGML_ASSERT(addr);
        if (failed_already) {
            return;
        }
        size_t granularity = lock_granularity();
        target_size = (pad + target_size + granularity - 1) & ~(granularity - 1);
        if (target_size > size) {
            if (raw_lock((uint8_t *) addr + size, target_size - size)) {
                size = target_size;
            } else {
                failed_already = true;
            }
        }
    }

    void * addr;
    size_t pad;
    size_t size;

    bool failed_already;
};

nano_mlock::nano_mlock() : pimpl(std::make_unique<impl>()) {}
nano_mlock::~nano_mlock() = default;

void nano_mlock::init(void * ptr) { pimpl->init(ptr); }
void nano_mlock::grow_to(size_t target_size) { pimpl->grow_to(target_size); }

#if defined(_POSIX_MEMLOCK_RANGE)
const bool nano_mlock::SUPPORTED = true;
#else
const bool nano_mlock::SUPPORTED = false;
#endif

void nano_prefetch(nano_memory_ranges mr) {
    if (mr.empty()) {
        return;
    }

    static const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        return;
    }

    const size_t page = (size_t) page_size;
    std::sort(mr.begin(), mr.end(), [](const nano_memory_range & a, const nano_memory_range & b) {
        return (uintptr_t) a.addr < (uintptr_t) b.addr;
    });

    uintptr_t begin = 0, end = 0;
    size_t n_ranges = 0;
    for (const auto & range : mr) {
        if (!range.addr || range.size == 0) {
            continue;
        }
        const uintptr_t pointer = (uintptr_t) range.addr;
        const uintptr_t first = pointer / page * page;
        const uintptr_t last = (pointer + range.size + page - 1) / page * page;
        if (end && first > end) {
            mr[n_ranges++] = { (const void *) begin, end - begin };
            end = 0;
        }
        if (!end) {
            begin = first;
        }
        end = std::max(end, last);
    }
    if (end) {
        mr[n_ranges++] = { (const void *) begin, end - begin };
    }
    mr.resize(n_ranges);
#if defined(SYS_pidfd_open) && defined(SYS_process_madvise)
    if (mr.size() > 1) {
        static const int pidfd = (int) syscall(SYS_pidfd_open, getpid(), 0);
        if (pidfd >= 0) {
            constexpr size_t batch_max = IOV_MAX < 64 ? IOV_MAX : 64;
            struct iovec iov[batch_max];
            bool ok = true;
            for (size_t off = 0; off < mr.size(); off += batch_max) {
                const size_t n = std::min(mr.size() - off, batch_max);
                for (size_t i = 0; i < n; ++i) {
                    iov[i].iov_base = const_cast<void *>(mr[off + i].addr);
                    iov[i].iov_len  = mr[off + i].size;
                }
                if (syscall(SYS_process_madvise, pidfd, iov, n, MADV_WILLNEED, 0u) < 0) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                return;
            }
        }
    }
#endif
    for (const auto & range : mr) {
        // TODO: in a follow-up, use posix_madvise(.., POSIX_MADV_WILLNEED) to match the rest of this file
        if (madvise(const_cast<void *>(range.addr), range.size, MADV_WILLNEED) != 0) {
            NANO_LOG_WARN("nano_prefetch: madvise(MADV_WILLNEED) failed: %s\n", strerror(errno));
            return;
        }
    }
}

struct nano_file_row_reader::impl {
#if defined(NANO_HAS_IO_URING) && defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter)
    static constexpr uint32_t RING_ENTRIES = 256;

    int    fd        = -1;
    int    ring_fd   = -1;
    size_t base_offs = 0;
    bool   fixed_fd  = false;
    bool   fixed_buf = false;

    void * sq_ptr    = MAP_FAILED;
    void * cq_ptr    = MAP_FAILED;
    size_t sq_sz     = 0;
    size_t cq_sz     = 0;
    bool   single_mm = false;

    struct io_uring_sqe * sqes = nullptr;
    size_t sqes_sz = 0;

    uint32_t * sq_tail = nullptr;
    uint32_t * sq_mask = nullptr;
    uint32_t * sq_arr  = nullptr;
    uint32_t * cq_head = nullptr;
    uint32_t * cq_tail = nullptr;
    uint32_t * cq_mask = nullptr;
    struct io_uring_cqe * cqes = nullptr;

    mutable std::mutex mtx;

    // Async overlap state (2-slot ping-pong in pinned device-mapped memory).
    // Header layout at async_base (64-byte aligned):
    //   int32_t expect   = async_base[0]  (written by CPU submit_async before GPU launch)
    //   int32_t bell     = async_base[1]  (written by CPU submit_async/reaper once io_uring finishes)
    //   int32_t gpu_done = async_base[2]  (written by GPU ple_sync_dequant_iq4_nl_ptx after SMEM copy)
    //   slot 0 payload at async_base + ASYNC_HEADER_BYTES
    //   slot 1 payload at async_base + ASYNC_HEADER_BYTES + ASYNC_SLOT_BYTES
    void *   async_base   = nullptr;
    size_t   async_sz     = 0;
    mutable int32_t  async_seq    = 0;
    mutable std::atomic<bool> async_busy{false};
    mutable uint32_t async_count  = 0;
    mutable uint32_t async_total  = 0;
    mutable size_t   async_rbytes = 0;
    mutable size_t   async_rstr   = 0;
    mutable int32_t  async_cur_seq = 0;
    mutable uint8_t * async_cur_dst = nullptr;
    mutable std::vector<int32_t> async_rows;
    mutable std::mutex              reap_mtx;
    mutable std::condition_variable reap_cv;
    mutable std::condition_variable done_cv;
    mutable std::atomic<uint32_t> async_waiters{0};
    bool        bg_submit_mode = false;
    bool        bg_init_done   = false;
    bool        bg_init_ok     = false;
    mutable int32_t bg_rows[RING_ENTRIES] = {};
    bool        reap_stop = false;
    std::thread reap_thread;

    impl(const char * path, size_t base_offs_) : base_offs(base_offs_) {
        fd = open(path, O_RDONLY);
        if (fd < 0) {
            return;
        }
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);

        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        ring_fd = (int) syscall(SYS_io_uring_setup, RING_ENTRIES, &p);
        if (ring_fd < 0) {
            cleanup();
            return;
        }

        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes  + p.cq_entries * sizeof(struct io_uring_cqe);
        single_mm = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mm) {
            if (cq_sz > sq_sz) {
                sq_sz = cq_sz;
            }
            cq_sz = sq_sz;
        }

        sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            cleanup();
            return;
        }
        if (single_mm) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(NULL, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                cleanup();
                return;
            }
        }

        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        void * sqes_mm = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes_mm == MAP_FAILED) {
            cleanup();
            return;
        }
        sqes = (struct io_uring_sqe *) sqes_mm;

        uint8_t * sb = (uint8_t *) sq_ptr;
        uint8_t * cb = (uint8_t *) cq_ptr;
        sq_tail = (uint32_t *) (sb + p.sq_off.tail);
        sq_mask = (uint32_t *) (sb + p.sq_off.ring_mask);
        sq_arr  = (uint32_t *) (sb + p.sq_off.array);
        cq_head = (uint32_t *) (cb + p.cq_off.head);
        cq_tail = (uint32_t *) (cb + p.cq_off.tail);
        cq_mask = (uint32_t *) (cb + p.cq_off.ring_mask);
        cqes    = (struct io_uring_cqe *) (cb + p.cq_off.cqes);

#if defined(SYS_io_uring_register)
        // IORING_REGISTER_FILES is an enum constant in <linux/io_uring.h>, not a preprocessor macro.
        if (syscall(SYS_io_uring_register, ring_fd, IORING_REGISTER_FILES, &fd, 1u) == 0) {
            fixed_fd = true;
        }
#endif
    }

    void stop_reaper() {
        if (reap_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(reap_mtx);
                reap_stop = true;
            }
            reap_cv.notify_all();
            reap_thread.join();
        }
    }

    void cleanup() {
        stop_reaper();
        bg_submit_mode = false;
#if defined(SYS_io_uring_register)
        if (fixed_buf && ring_fd >= 0) {
            (void) syscall(SYS_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, NULL, 0u);
            fixed_buf = false;
        }
#endif
        async_base = nullptr;
        async_sz   = 0;
        if (sqes != nullptr) {
            munmap(sqes, sqes_sz);
            sqes = nullptr;
        }
        if (cq_ptr != MAP_FAILED && !single_mm) {
            munmap(cq_ptr, cq_sz);
        }
        cq_ptr = MAP_FAILED;
        if (sq_ptr != MAP_FAILED) {
            munmap(sq_ptr, sq_sz);
            sq_ptr = MAP_FAILED;
        }
        if (ring_fd >= 0) {
            close(ring_fd);
            ring_fd = -1;
        }
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }

    ~impl() {
        cleanup();
    }

    bool valid() const {
        return fd >= 0 && ring_fd >= 0 && sqes != nullptr;
    }

    bool pread_row(uint8_t * dst, size_t row_bytes, size_t row_stride, int32_t row_idx, size_t start_got = 0) const {
        const off_t roff = (off_t) (base_offs + (size_t) row_idx * row_stride);
        size_t got = start_got;
        while (got < row_bytes) {
            const ssize_t pr = pread(fd, dst + got, row_bytes - got, roff + (off_t) got);
            if (pr < 0 && errno == EINTR) {
                continue;
            }
            if (pr <= 0) {
                return false;
            }
            got += (size_t) pr;
        }
        return true;
    }

    void reap_loop() {
        for (;;) {
            uint32_t remaining = 0;
            uint32_t total = 0;
            size_t   rbytes = 0;
            size_t   rstr = 0;
            int32_t  seq = 0;
            uint8_t * dst = nullptr;
            {
                std::unique_lock<std::mutex> lk(reap_mtx);
                reap_cv.wait(lk, [&] { return reap_stop || async_busy.load(std::memory_order_acquire); });
                if (reap_stop && !async_busy.load(std::memory_order_acquire)) {
                    return;
                }
                remaining = async_count;
                total     = async_total;
                rbytes    = async_rbytes;
                rstr      = async_rstr;
                seq       = async_cur_seq;
                dst       = async_cur_dst;
            }

            const uint32_t cmask = *cq_mask;
            uint32_t completed = 0;
            while (completed < remaining) {
                long ret = syscall(SYS_io_uring_enter, ring_fd, 0u, remaining - completed,
                                   IORING_ENTER_GETEVENTS, NULL, 0);
                if (ret < 0 && errno == EINTR) {
                    continue;
                }
                if (ret < 0) {
                    // Fallback: read all rows synchronously via pread so GPU wait never stalls.
                    for (uint32_t i = 0; i < total; ++i) {
                        (void) pread_row(dst + i * rbytes, rbytes, rstr, async_rows[i]);
                    }
                    break;
                }
                uint32_t head  = *cq_head;
                uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                while (head != ctail) {
                    const struct io_uring_cqe & cqe = cqes[head & cmask];
                    if (cqe.res != (int32_t) rbytes) {
                        const size_t idx_i = (size_t) cqe.user_data;
                        const size_t got = cqe.res > 0 ? (size_t) cqe.res : 0;
                        (void) pread_row(dst + idx_i * rbytes, rbytes, rstr, async_rows[idx_i], got);
                    }
                    head++;
                    completed++;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            }

            std::atomic_thread_fence(std::memory_order_release);
            int32_t * hdr = (int32_t *) async_base;
            __atomic_store_n(&hdr[1], seq, __ATOMIC_RELEASE);

            {
                std::lock_guard<std::mutex> lk(reap_mtx);
                async_busy.store(false, std::memory_order_release);
            }
            done_cv.notify_all();
        }
    }

    void bg_io_loop() {
        int      bg_ring_fd   = -1;
        bool     bg_fixed_fd  = false;
        bool     bg_fixed_buf = false;
        void *   bg_sq_ptr    = MAP_FAILED;
        void *   bg_cq_ptr    = MAP_FAILED;
        size_t   bg_sq_sz     = 0;
        size_t   bg_cq_sz     = 0;
        bool     bg_single_mm = false;
        struct io_uring_sqe * bg_sqes = nullptr;
        size_t   bg_sqes_sz   = 0;
        uint32_t * bg_sq_tail = nullptr;
        uint32_t * bg_sq_mask = nullptr;
        uint32_t * bg_sq_arr  = nullptr;
        uint32_t * bg_cq_head = nullptr;
        uint32_t * bg_cq_tail = nullptr;
        uint32_t * bg_cq_mask = nullptr;
        struct io_uring_cqe * bg_cqes = nullptr;

        auto cleanup_bg = [&]() {
#if defined(SYS_io_uring_register)
            if (bg_fixed_buf && bg_ring_fd >= 0) {
                (void) syscall(SYS_io_uring_register, bg_ring_fd, IORING_UNREGISTER_BUFFERS, NULL, 0u);
                bg_fixed_buf = false;
            }
#endif
            if (bg_sqes != nullptr) {
                munmap(bg_sqes, bg_sqes_sz);
                bg_sqes = nullptr;
            }
            if (bg_cq_ptr != MAP_FAILED && !bg_single_mm) {
                munmap(bg_cq_ptr, bg_cq_sz);
            }
            bg_cq_ptr = MAP_FAILED;
            if (bg_sq_ptr != MAP_FAILED) {
                munmap(bg_sq_ptr, bg_sq_sz);
                bg_sq_ptr = MAP_FAILED;
            }
            if (bg_ring_fd >= 0) {
                close(bg_ring_fd);
                bg_ring_fd = -1;
            }
        };

        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        uint32_t fast_flags = 0;
#ifdef IORING_SETUP_SINGLE_ISSUER
        fast_flags |= IORING_SETUP_SINGLE_ISSUER;
#endif
#ifdef IORING_SETUP_COOP_TASKRUN
        fast_flags |= IORING_SETUP_COOP_TASKRUN;
#endif
#ifdef IORING_SETUP_DEFER_TASKRUN
        fast_flags |= IORING_SETUP_DEFER_TASKRUN;
#endif
        p.flags = fast_flags;
        bg_ring_fd = (int) syscall(SYS_io_uring_setup, RING_ENTRIES, &p);
        if (bg_ring_fd < 0 && fast_flags != 0) {
            std::memset(&p, 0, sizeof(p));
            bg_ring_fd = (int) syscall(SYS_io_uring_setup, RING_ENTRIES, &p);
        }

        if (bg_ring_fd >= 0) {
            bg_sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
            bg_cq_sz = p.cq_off.cqes  + p.cq_entries * sizeof(struct io_uring_cqe);
            bg_single_mm = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
            if (bg_single_mm) {
                if (bg_cq_sz > bg_sq_sz) {
                    bg_sq_sz = bg_cq_sz;
                }
                bg_cq_sz = bg_sq_sz;
            }

            bg_sq_ptr = mmap(NULL, bg_sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, bg_ring_fd, IORING_OFF_SQ_RING);
            if (bg_sq_ptr != MAP_FAILED) {
                if (bg_single_mm) {
                    bg_cq_ptr = bg_sq_ptr;
                } else {
                    bg_cq_ptr = mmap(NULL, bg_cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, bg_ring_fd, IORING_OFF_CQ_RING);
                }
                if (bg_cq_ptr != MAP_FAILED) {
                    bg_sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
                    void * sqes_mm = mmap(NULL, bg_sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, bg_ring_fd, IORING_OFF_SQES);
                    if (sqes_mm != MAP_FAILED) {
                        bg_sqes = (struct io_uring_sqe *) sqes_mm;
                        uint8_t * sb = (uint8_t *) bg_sq_ptr;
                        uint8_t * cb = (uint8_t *) bg_cq_ptr;
                        bg_sq_tail = (uint32_t *) (sb + p.sq_off.tail);
                        bg_sq_mask = (uint32_t *) (sb + p.sq_off.ring_mask);
                        bg_sq_arr  = (uint32_t *) (sb + p.sq_off.array);
                        bg_cq_head = (uint32_t *) (cb + p.cq_off.head);
                        bg_cq_tail = (uint32_t *) (cb + p.cq_off.tail);
                        bg_cq_mask = (uint32_t *) (cb + p.cq_off.ring_mask);
                        bg_cqes    = (struct io_uring_cqe *) (cb + p.cq_off.cqes);
#if defined(SYS_io_uring_register)
                        if (syscall(SYS_io_uring_register, bg_ring_fd, IORING_REGISTER_FILES, &fd, 1u) == 0) {
                            bg_fixed_fd = true;
                        }
                        struct iovec iov = { async_base, async_sz };
                        if (syscall(SYS_io_uring_register, bg_ring_fd, IORING_REGISTER_BUFFERS, &iov, 1u) == 0) {
                            bg_fixed_buf = true;
                        }
#endif
                    }
                }
            }
        }

        const bool ok = (bg_ring_fd >= 0 && bg_sqes != nullptr);
        if (!ok) {
            cleanup_bg();
        }
        {
            std::lock_guard<std::mutex> lk(reap_mtx);
            bg_init_ok   = ok;
            bg_init_done = true;
        }
        done_cv.notify_all();
        if (!ok) {
            return;
        }

        const uint32_t smask = *bg_sq_mask;
        const uint32_t cmask = *bg_cq_mask;
        for (;;) {
            uint32_t count  = 0;
            size_t   rbytes = 0;
            size_t   rstr   = 0;
            int32_t  seq    = 0;
            uint8_t * dst   = nullptr;
            {
                std::unique_lock<std::mutex> lk(reap_mtx);
                reap_cv.wait(lk, [&] { return reap_stop || async_busy.load(std::memory_order_acquire); });
                if (reap_stop && !async_busy.load(std::memory_order_acquire)) {
                    break;
                }
                count  = async_count;
                rbytes = async_rbytes;
                rstr   = async_rstr;
                seq    = async_cur_seq;
                dst    = async_cur_dst;
            }

            uint32_t tail = *bg_sq_tail;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t slot = tail & smask;
                struct io_uring_sqe * sqe = &bg_sqes[slot];
                std::memset(sqe, 0, sizeof(*sqe));
                if (bg_fixed_buf) {
                    sqe->opcode    = IORING_OP_READ_FIXED;
                    sqe->buf_index = 0;
                } else {
                    sqe->opcode    = IORING_OP_READ;
                }
                sqe->flags     = bg_fixed_fd ? IOSQE_FIXED_FILE : 0;
                sqe->fd        = bg_fixed_fd ? 0 : fd;
                sqe->off       = (uint64_t) (base_offs + (size_t) bg_rows[i] * rstr);
                sqe->addr      = (uint64_t) (uintptr_t) (dst + i * rbytes);
                sqe->len       = (uint32_t) rbytes;
                sqe->user_data = i;
                bg_sq_arr[slot] = slot;
                tail++;
            }
            __atomic_store_n(bg_sq_tail, tail, __ATOMIC_RELEASE);

            uint32_t to_submit = count;
            uint32_t completed = 0;
            bool io_ok = true;
            while (completed < count) {
                long ret = syscall(SYS_io_uring_enter, bg_ring_fd, to_submit, count - completed,
                                   IORING_ENTER_GETEVENTS, NULL, 0);
                if (ret < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    io_ok = false;
                    break;
                }
                if ((uint32_t) ret < to_submit) {
                    to_submit -= (uint32_t) ret;
                } else {
                    to_submit = 0;
                }
                uint32_t head  = *bg_cq_head;
                uint32_t ctail = __atomic_load_n(bg_cq_tail, __ATOMIC_ACQUIRE);
                while (head != ctail) {
                    const struct io_uring_cqe & cqe = bg_cqes[head & cmask];
                    if (cqe.res != (int32_t) rbytes) {
                        const size_t idx_i = (size_t) cqe.user_data;
                        const size_t got   = cqe.res > 0 ? (size_t) cqe.res : 0;
                        (void) pread_row(dst + idx_i * rbytes, rbytes, rstr, bg_rows[idx_i], got);
                    }
                    head++;
                    completed++;
                }
                __atomic_store_n(bg_cq_head, head, __ATOMIC_RELEASE);
            }
            if (!io_ok) {
                for (uint32_t i = 0; i < count; ++i) {
                    (void) pread_row(dst + i * rbytes, rbytes, rstr, bg_rows[i]);
                }
            }

            std::atomic_thread_fence(std::memory_order_release);
            int32_t * hdr = (int32_t *) async_base;
            __atomic_store_n(&hdr[1], seq, __ATOMIC_RELEASE);

            bool notify = false;
            {
                std::lock_guard<std::mutex> lk(reap_mtx);
                async_busy.store(false, std::memory_order_release);
                notify = async_waiters.load(std::memory_order_relaxed) > 0;
            }
            if (notify) {
                done_cv.notify_all();
            }
        }

        cleanup_bg();
    }

    bool init_async(void * mapped_host_buf, size_t buf_size) {
        if (!valid() || mapped_host_buf == nullptr ||
                ((uintptr_t) mapped_host_buf % 64) != 0 ||
                buf_size < nano_file_row_reader::ASYNC_BUF_BYTES) {
            return false;
        }
        if (async_base != nullptr) {
            return true;
        }
        std::memset(mapped_host_buf, 0, nano_file_row_reader::ASYNC_HEADER_BYTES);
        {
            async_base   = mapped_host_buf;
            async_sz     = buf_size;
            reap_stop    = false;
            bg_init_done = false;
            bg_init_ok   = false;
            reap_thread  = std::thread(&impl::bg_io_loop, this);
            {
                std::unique_lock<std::mutex> lk(reap_mtx);
                done_cv.wait(lk, [&] { return bg_init_done; });
            }
            if (bg_init_ok) {
                bg_submit_mode = true;
                return true;
            }
            if (reap_thread.joinable()) {
                reap_thread.join();
            }
            async_base = nullptr;
            async_sz   = 0;
        }
#if defined(SYS_io_uring_register)
        if (!fixed_buf) {
            struct iovec iov = { mapped_host_buf, buf_size };
            if (syscall(SYS_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS, &iov, 1u) == 0) {
                fixed_buf = true;
            }
        }
#endif
        async_base = mapped_host_buf;
        async_sz   = buf_size;
        reap_stop  = false;
        reap_thread = std::thread(&impl::reap_loop, this);
        return true;
    }

    void * async_host_base() const {
        return async_base;
    }

    void wait_async() const {
        if (async_base == nullptr || !async_busy.load(std::memory_order_acquire)) {
            return;
        }
        std::unique_lock<std::mutex> lk(reap_mtx);
        async_waiters.fetch_add(1, std::memory_order_relaxed);
        done_cv.wait(lk, [&] { return !async_busy.load(std::memory_order_acquire); });
        async_waiters.fetch_sub(1, std::memory_order_relaxed);
    }

    bool submit_async(size_t row_bytes, size_t row_stride, const int32_t * rows, size_t n_rows) const {
        if (!valid() || async_base == nullptr || n_rows == 0 ||
                n_rows > RING_ENTRIES || n_rows * row_bytes > nano_file_row_reader::ASYNC_SLOT_BYTES) {
            return false;
        }

        std::lock_guard<std::mutex> lock(mtx);
        wait_async();

        const int32_t seq = ++async_seq;
        const size_t slot_off = nano_file_row_reader::ASYNC_HEADER_BYTES +
                ((seq & 1) ? nano_file_row_reader::ASYNC_SLOT_BYTES : 0);
        uint8_t * dst = (uint8_t *) async_base + slot_off;

        // Wait until the GPU has consumed the slot being reused (seq - 2) into SMEM.
        // In single-round decode (sync per round), hdr[2] is already seq - 1 so this does not wait.
        int32_t * hdr = (int32_t *) async_base;
        while ((int32_t) (__atomic_load_n(&hdr[2], __ATOMIC_ACQUIRE) - (seq - 2)) < 0) {
            std::this_thread::yield();
        }
        __atomic_store_n(&hdr[0], seq, __ATOMIC_RELEASE);

        if (bg_submit_mode) {
            const uint32_t count = (uint32_t) n_rows;
            std::memcpy(bg_rows, rows, (size_t) count * sizeof(int32_t));
            {
                std::lock_guard<std::mutex> lk(reap_mtx);
                async_total   = count;
                async_count   = count;
                async_rbytes  = row_bytes;
                async_rstr    = row_stride;
                async_cur_seq = seq;
                async_cur_dst = dst;
                async_busy.store(true, std::memory_order_release);
            }
            reap_cv.notify_one();
            return true;
        }

        const uint32_t smask = *sq_mask;
        const uint32_t count = (uint32_t) n_rows;
        uint32_t tail = *sq_tail;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t slot = tail & smask;
            struct io_uring_sqe * sqe = &sqes[slot];
            std::memset(sqe, 0, sizeof(*sqe));
            if (fixed_buf) {
                sqe->opcode    = IORING_OP_READ_FIXED;
                sqe->buf_index = 0;
            } else {
                sqe->opcode    = IORING_OP_READ;
            }
            sqe->flags     = fixed_fd ? IOSQE_FIXED_FILE : 0;
            sqe->fd        = fixed_fd ? 0 : fd;
            sqe->off       = (uint64_t) (base_offs + (size_t) rows[i] * row_stride);
            sqe->addr      = (uint64_t) (uintptr_t) (dst + i * row_bytes);
            sqe->len       = (uint32_t) row_bytes;
            sqe->user_data = i;
            sq_arr[slot]   = slot;
            tail++;
        }
        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);

        // Non-blocking submit: returns immediately after queuing reads into the kernel.
        long ret;
        do {
            ret = syscall(SYS_io_uring_enter, ring_fd, count, 0u, 0u, NULL, 0);
        } while (ret < 0 && errno == EINTR);

        if (ret < 0 || (uint32_t) ret < count) {
            // Drain any partially submitted CQEs and fall back to pread so GPU wait never stalls.
            if (ret > 0) {
                uint32_t done = 0;
                while (done < (uint32_t) ret) {
                    (void) syscall(SYS_io_uring_enter, ring_fd, 0u, (uint32_t) ret - done, IORING_ENTER_GETEVENTS, NULL, 0);
                    uint32_t head = *cq_head;
                    uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                    while (head != ctail) { head++; done++; }
                    __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
                }
            }
            for (uint32_t i = 0; i < count; ++i) {
                (void) pread_row(dst + i * row_bytes, row_bytes, row_stride, rows[i]);
            }
            std::atomic_thread_fence(std::memory_order_release);
            __atomic_store_n(&hdr[1], seq, __ATOMIC_RELEASE);
            return true;
        }

        // Fast-reap buffered page-cache reads that already completed inline during submit,
        // avoiding reap_mtx, async_rows copy, reap_thread wakeup, and a second GETEVENTS syscall.
        uint32_t completed = 0;
        {
            const uint32_t cmask = *cq_mask;
            uint32_t head  = *cq_head;
            uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            while (head != ctail && completed < count) {
                const struct io_uring_cqe & cqe = cqes[head & cmask];
                if (cqe.res != (int32_t) row_bytes) {
                    const size_t idx_i = (size_t) cqe.user_data;
                    const size_t got   = cqe.res > 0 ? (size_t) cqe.res : 0;
                    (void) pread_row(dst + idx_i * row_bytes, row_bytes, row_stride, rows[idx_i], got);
                }
                head++;
                completed++;
            }
            if (completed > 0) {
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            }
            if (completed == count) {
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&hdr[1], seq, __ATOMIC_RELEASE);
                return true;
            }
        }

        {
            std::lock_guard<std::mutex> lk(reap_mtx);
            async_rows.assign(rows, rows + count);
            async_total   = count;
            async_count   = count - completed;
            async_rbytes  = row_bytes;
            async_rstr    = row_stride;
            async_cur_seq = seq;
            async_cur_dst = dst;
            async_busy.store(true, std::memory_order_release);
        }
        reap_cv.notify_one();
        return true;
    }

    bool read_rows(void * dst, size_t row_bytes, size_t row_stride, const int32_t * rows, size_t n_rows) const {
        if (!valid() || n_rows == 0) {
            return valid();
        }
        wait_async();
        std::lock_guard<std::mutex> lock(mtx);
        uint8_t * out = (uint8_t *) dst;
        const uint32_t smask = *sq_mask;
        const uint32_t cmask = *cq_mask;
        const uint32_t batch_cap = smask + 1;

        for (size_t start = 0; start < n_rows; start += batch_cap) {
            const uint32_t count = (uint32_t) std::min<size_t>(batch_cap, n_rows - start);
            uint32_t tail = *sq_tail;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t slot = tail & smask;
                struct io_uring_sqe * sqe = &sqes[slot];
                std::memset(sqe, 0, sizeof(*sqe));
                sqe->opcode    = IORING_OP_READ;
                sqe->flags     = fixed_fd ? IOSQE_FIXED_FILE : 0;
                sqe->fd        = fixed_fd ? 0 : fd;
                sqe->off       = (uint64_t) (base_offs + (size_t) rows[start + i] * row_stride);
                sqe->addr      = (uint64_t) (uintptr_t) (out + (start + i) * row_bytes);
                sqe->len       = (uint32_t) row_bytes;
                sqe->user_data = start + i;
                sq_arr[slot]   = slot;
                tail++;
            }
            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);

            uint32_t to_submit = count;
            uint32_t completed = 0;
            bool ok = true;
            while (completed < count) {
                long ret = syscall(SYS_io_uring_enter, ring_fd, to_submit, count - completed,
                                   IORING_ENTER_GETEVENTS, NULL, 0);
                if (ret < 0) {
                    if (errno == EINTR) {
                        to_submit = 0;
                        continue;
                    }
                    return false;
                }
                to_submit = 0;
                uint32_t head  = *cq_head;
                uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                while (head != ctail) {
                    const struct io_uring_cqe & cqe = cqes[head & cmask];
                    if (cqe.res != (int32_t) row_bytes) {
                        const size_t idx_i = (size_t) cqe.user_data;
                        const size_t got = cqe.res > 0 ? (size_t) cqe.res : 0;
                        if (!pread_row(out + idx_i * row_bytes, row_bytes, row_stride, rows[idx_i], got)) {
                            ok = false;
                        }
                    }
                    head++;
                    completed++;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            }
            if (!ok) {
                return false;
            }
        }
        return true;
    }
#else
    impl(const char * path, size_t base_offs) {
        GGML_UNUSED(path);
        GGML_UNUSED(base_offs);
    }
    bool valid() const { return false; }
    bool read_rows(void *, size_t, size_t, const int32_t *, size_t) const { return false; }
    bool init_async(void *, size_t) { return false; }
    void * async_host_base() const { return nullptr; }
    bool submit_async(size_t, size_t, const int32_t *, size_t) const { return false; }
    void wait_async() const {}
#endif
};

nano_file_row_reader::nano_file_row_reader(const char * path, size_t base_offs) :
    pimpl(std::make_unique<impl>(path, base_offs)) {}

nano_file_row_reader::~nano_file_row_reader() = default;

bool nano_file_row_reader::valid() const {
    return pimpl && pimpl->valid();
}

bool nano_file_row_reader::read_rows(void * dst, size_t row_bytes, size_t row_stride, const int32_t * rows, size_t n_rows) const {
    return pimpl && pimpl->read_rows(dst, row_bytes, row_stride, rows, n_rows);
}

bool nano_file_row_reader::init_async(void * mapped_host_buf, size_t buf_size) {
    return pimpl && pimpl->init_async(mapped_host_buf, buf_size);
}

void * nano_file_row_reader::async_host_base() const {
    return pimpl ? pimpl->async_host_base() : nullptr;
}

bool nano_file_row_reader::submit_async(size_t row_bytes, size_t row_stride, const int32_t * rows, size_t n_rows) const {
    return pimpl && pimpl->submit_async(row_bytes, row_stride, rows, n_rows);
}
