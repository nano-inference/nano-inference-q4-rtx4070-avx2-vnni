#include "testing.h"

#include "../src/model/nano-mmap.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

static constexpr size_t test_file_size = NANO_DIRECT_IO_BUFFER_SIZE + 3*1024*1024 + 1;
static constexpr size_t test_io_size   = 1024*1024;

static uint8_t test_byte(size_t offset) {
    // Mix high offset bits into each byte to detect repeated chunks.
    uint64_t value = offset;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint8_t>(value ^ (value >> 31));
}

static bool matches(const void * data, size_t offset, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        if (bytes[i] != test_byte(offset + i)) {
            return false;
        }
    }
    return true;
}

static void check_test_pattern(testing & t) {
    uint8_t buffer[256];
    for (size_t i = 0; i < sizeof(buffer); ++i) {
        buffer[i] = test_byte(i);
    }
    t.assert_true("reject data repeated after 512 KiB", !matches(buffer, 512 * 1024, sizeof(buffer)));
    t.assert_true("reject data repeated after a direct I/O chunk", !matches(buffer, NANO_DIRECT_IO_BUFFER_SIZE, sizeof(buffer)));
}

struct temporary_file {
    std::filesystem::path path;

    temporary_file() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("test-nano-mmap-" + std::to_string(now) + ".bin");
    }

    ~temporary_file() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

struct aligned_buffer {
    void * data = nullptr;

    aligned_buffer(size_t alignment, size_t size) {
        alignment = std::max(alignment, alignof(std::max_align_t));
        if (posix_memalign(&data, alignment, size) != 0) {
            data = nullptr;
        }
    }

    ~aligned_buffer() {
        free(data);
    }

    aligned_buffer(const aligned_buffer &) = delete;
    aligned_buffer & operator=(const aligned_buffer &) = delete;
};

static void write_test_file(const std::filesystem::path & path) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to create test file");
    }

    std::vector<uint8_t> buffer(test_io_size);
    for (size_t offset = 0; offset < test_file_size; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), test_file_size - offset);
        for (size_t i = 0; i < size; ++i) {
            buffer[i] = test_byte(offset + i);
        }
        file.write(reinterpret_cast<const char *>(buffer.data()), size);
        if (!file) {
            throw std::runtime_error("failed to write test file");
        }
    }
}

static void check_file(testing & t, const std::filesystem::path & path, bool use_direct_io) {
    nano_file file(path.string().c_str(), "rb", use_direct_io);
    if (use_direct_io && !file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    t.assert_equal("requested I/O mode", use_direct_io, file.has_direct_io());
    t.assert_equal(test_file_size, file.size());
    t.assert_true("read alignment is nonzero", file.read_alignment() != 0);

    const size_t alignment = file.read_alignment();
    const std::vector<std::pair<size_t, size_t>> ranges = {
        { 0, 1 },
        { 1, 31 },
        { alignment - 1, alignment + 3 },
        { NANO_DIRECT_IO_BUFFER_SIZE - 11, 27 },
        { test_file_size - 31, 31 },
        { 1, NANO_DIRECT_IO_BUFFER_SIZE + 31 },
        { 1, test_file_size - 1 },
        {0, test_file_size}
    };
    for (const auto & range : ranges) {
        std::vector<uint8_t> buffer(range.second);
        file.seek(range.first, SEEK_SET);
        file.read_raw(buffer.data(), buffer.size());
        t.assert_equal("I/O mode after read", use_direct_io, file.has_direct_io());
        t.assert_true("read expected bytes", matches(buffer.data(), range.first, buffer.size()));
        t.assert_equal(range.first + range.second, file.tell());
    }

    std::vector<uint8_t> buffer(test_io_size - 1);
    file.seek(0, SEEK_SET);
    for (size_t offset = 0; offset < test_file_size; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), test_file_size - offset);
        file.read_raw(buffer.data(), size);
        t.assert_equal("I/O mode after sequential read", use_direct_io, file.has_direct_io());
        t.assert_true("sequential read expected bytes", matches(buffer.data(), offset, size));
        t.assert_equal(offset + size, file.tell());
    }

    const size_t unsafe_size = ((NANO_DIRECT_IO_BUFFER_SIZE + 3 * alignment - 1) / alignment) * alignment;
    aligned_buffer buffer_aligned(alignment, unsafe_size);
    t.assert_true("allocate aligned buffer", buffer_aligned.data != nullptr);
    if (buffer_aligned.data != nullptr) {
        const size_t offset = 7 * alignment;
        file.seek(offset, SEEK_SET);
        file.read_raw_unsafe(buffer_aligned.data, unsafe_size);
        t.assert_equal("I/O mode after unsafe read", use_direct_io, file.has_direct_io());
        t.assert_true("unsafe read expected bytes", matches(buffer_aligned.data, offset, unsafe_size));
        t.assert_equal(offset + unsafe_size, file.tell());

        const size_t final_offset = (test_file_size - 1) & ~(alignment - 1);
        file.seek(final_offset, SEEK_SET);
        file.read_raw_unsafe(buffer_aligned.data, alignment);
        t.assert_equal("I/O mode after unsafe EOF read", use_direct_io, file.has_direct_io());
        t.assert_true("unsafe EOF read expected bytes", matches(buffer_aligned.data, final_offset, test_file_size - final_offset));
        t.assert_equal(test_file_size, file.tell());
    }
}

static void check_direct_io_fallback(testing & t, const std::filesystem::path & path) {
    nano_file file(path.string().c_str(), "rb", true);
    if (!file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    t.assert_true("direct I/O is enabled before fallback", file.has_direct_io());

    const size_t alignment = file.read_alignment();
    aligned_buffer buffer(alignment, alignment + 1);
    if (!t.assert_true("allocate aligned buffer", buffer.data != nullptr)) {
        return;
    }
    auto * unaligned = static_cast<uint8_t *>(buffer.data) + 1;
    const size_t offset = 7 * alignment;
    file.seek(offset, SEEK_SET);
    file.read_raw_unsafe(unaligned, alignment);

    t.assert_true("fallback read expected bytes", matches(unaligned, offset, alignment));
    t.assert_equal(offset + alignment, file.tell());

    file.read_raw(unaligned, alignment);
    t.assert_true("subsequent read expected bytes", matches(unaligned, offset + alignment, alignment));
    t.assert_equal(offset + 2 * alignment, file.tell());
}

static void check_mmap(testing & t, const std::filesystem::path & path) {
    if (!nano_mmap::SUPPORTED) {
        return;
    }

    nano_file file(path.string().c_str(), "rb");
    nano_mmap mapping(&file, 0, false);
    t.assert_equal(test_file_size, mapping.size());
    const auto * data = static_cast<const uint8_t *>(mapping.addr());
    t.assert_true("mapping has an address", data != nullptr);
    if (data != nullptr) {
        t.assert_true("first byte", matches(data, 0, 1));
        t.assert_true("chunk boundary", matches(data + NANO_DIRECT_IO_BUFFER_SIZE - 11, NANO_DIRECT_IO_BUFFER_SIZE - 11, 27));
        t.assert_true("last bytes", matches(data + test_file_size - 31, test_file_size - 31, 31));
    }
}

// the memory of this process that is locked, or -1 where the system does not tell
static long locked_kib() {
    std::ifstream status("/proc/self/status");
    std::string word;
    while (status >> word) {
        if (word == "VmLck:") {
            long res = -1;
            status >> res;
            return res;
        }
    }
    return -1;
}

// a range that starts and ends inside of a page locks the pages that hold it and no other one
static void check_mlock(testing & t, const std::filesystem::path & path) {
    const long before = locked_kib();
    if (!nano_mmap::SUPPORTED || !nano_mlock::SUPPORTED || before < 0) {
        return;
    }

    nano_file file(path.string().c_str(), "rb");
    nano_mmap mapping(&file, 0, false);

    constexpr size_t page = 64*1024; // of the largest page size
    constexpr size_t first = 2*page + 100, middle = 3*page - 200, last = 3*page - 50;

    nano_mlock lock;
    lock.init(static_cast<uint8_t *>(mapping.addr()) + first);
    lock.grow_to(middle - first);
    t.assert_equal("the pages of the range", before + long(page/1024), locked_kib());
    lock.grow_to(last - first);
    t.assert_equal("the same pages for some bytes more", before + long(page/1024), locked_kib());
}

static void check_row_reader(testing & t, const std::filesystem::path & path) {
    constexpr size_t base_offs  = 4096 + 13;
    constexpr size_t row_bytes  = 128;
    constexpr size_t row_stride = 200;
    const std::vector<int32_t> rows_scattered = { 17, 3, 42, 0, 9, 128, 7, 63, 21, 5, 19, 1, 31, 88, 12, 4 };

    nano_file_row_reader reader(path.string().c_str(), base_offs);
    if (!reader.valid()) {
        t.skip("io_uring row reader unavailable");
        return;
    }

    // 1. Synchronous read_rows with non-zero base_offs, row_stride > row_bytes, and scattered rows.
    std::vector<uint8_t> sync_buf(rows_scattered.size() * row_bytes);
    t.assert_true("read_rows returns true",
                  reader.read_rows(sync_buf.data(), row_bytes, row_stride, rows_scattered.data(), rows_scattered.size()));
    for (size_t i = 0; i < rows_scattered.size(); ++i) {
        const size_t off = base_offs + (size_t) rows_scattered[i] * row_stride;
        t.assert_true("read_rows payload parity", matches(sync_buf.data() + i * row_bytes, off, row_bytes));
    }

    // 2. Sequential ping-pong async rounds (seq = 1..16) with 64-byte aligned staging buffer.
    aligned_buffer staging(64, nano_file_row_reader::ASYNC_BUF_BYTES);
    if (!t.assert_true("allocate 64B-aligned async buffer", staging.data != nullptr)) {
        return;
    }
    t.assert_true("init_async returns true", reader.init_async(staging.data, nano_file_row_reader::ASYNC_BUF_BYTES));
    auto * base = static_cast<uint8_t *>(staging.data);
    auto * hdr  = reinterpret_cast<int32_t *>(base);

    auto wait_bell = [&](int32_t target) {
        while ((int32_t) (__atomic_load_n(&hdr[1], __ATOMIC_ACQUIRE) - target) < 0) {
            std::this_thread::yield();
        }
    };
    auto check_slot = [&](int32_t seq, const std::vector<int32_t> & rows) {
        const size_t slot_off = nano_file_row_reader::ASYNC_HEADER_BYTES +
                ((seq & 1) ? nano_file_row_reader::ASYNC_SLOT_BYTES : 0);
        const uint8_t * slot = base + slot_off;
        for (size_t i = 0; i < rows.size(); ++i) {
            const size_t off = base_offs + (size_t) rows[i] * row_stride;
            if (!matches(slot + i * row_bytes, off, row_bytes)) {
                return false;
            }
        }
        return true;
    };

    for (int32_t seq = 1; seq <= 16; ++seq) {
        std::vector<int32_t> rows(rows_scattered.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            rows[i] = rows_scattered[(i + (size_t) seq) % rows_scattered.size()] + seq * 3;
        }
        t.assert_true("submit_async sequential", reader.submit_async(row_bytes, row_stride, rows.data(), rows.size()));
        t.assert_equal("hdr[0] updated", seq, __atomic_load_n(&hdr[0], __ATOMIC_ACQUIRE));
        wait_bell(seq);
        t.assert_true("sequential slot payload parity", check_slot(seq, rows));
        __atomic_store_n(&hdr[2], seq, __ATOMIC_RELEASE);
    }

    // 3. Pipelined 2-in-flight rounds (seq submitted while hdr[2] == seq - 2, matching DEF-056).
    int32_t cur_seq = __atomic_load_n(&hdr[0], __ATOMIC_ACQUIRE);
    std::vector<int32_t> rows_a(rows_scattered.size());
    std::vector<int32_t> rows_b(rows_scattered.size());
    for (int32_t round = 0; round < 6; ++round) {
        for (size_t i = 0; i < rows_a.size(); ++i) {
            rows_a[i] = 200 + round * 17 + (int32_t) i * 3;
            rows_b[i] = 400 + round * 19 + (int32_t) i * 5;
        }
        const int32_t seq_a = cur_seq + 1;
        const int32_t seq_b = cur_seq + 2;
        t.assert_true("submit_async pipe A", reader.submit_async(row_bytes, row_stride, rows_a.data(), rows_a.size()));
        // Submit seq_b BEFORE advancing hdr[2] to seq_a (hdr[2] == cur_seq == seq_b - 2).
        t.assert_true("submit_async pipe B", reader.submit_async(row_bytes, row_stride, rows_b.data(), rows_b.size()));
        wait_bell(seq_b);
        t.assert_true("pipe slot A uncorrupted", check_slot(seq_a, rows_a));
        __atomic_store_n(&hdr[2], seq_a, __ATOMIC_RELEASE);
        t.assert_true("pipe slot B uncorrupted", check_slot(seq_b, rows_b));
        __atomic_store_n(&hdr[2], seq_b, __ATOMIC_RELEASE);
        cur_seq = seq_b;
    }

    // 4. Interleaved submit_async immediately followed by synchronous read_rows (no manual wait_bell first).
    std::vector<int32_t> async_rows(rows_scattered.size());
    std::vector<int32_t> sync_rows(rows_scattered.size());
    for (size_t i = 0; i < async_rows.size(); ++i) {
        async_rows[i] = 610 + (int32_t) i * 7;
        sync_rows[i]  = 820 + (int32_t) i * 11;
    }
    const int32_t seq_mix = cur_seq + 1;
    t.assert_true("submit_async before sync read_rows", reader.submit_async(row_bytes, row_stride, async_rows.data(), async_rows.size()));
    std::vector<uint8_t> sync_mix(sync_rows.size() * row_bytes);
    t.assert_true("sync read_rows after submit_async",
                  reader.read_rows(sync_mix.data(), row_bytes, row_stride, sync_rows.data(), sync_rows.size()));
    t.assert_true("async slot completed before read_rows returned", __atomic_load_n(&hdr[1], __ATOMIC_ACQUIRE) >= seq_mix);
    t.assert_true("async slot payload parity after sync read_rows", check_slot(seq_mix, async_rows));
    for (size_t i = 0; i < sync_rows.size(); ++i) {
        const size_t off = base_offs + (size_t) sync_rows[i] * row_stride;
        t.assert_true("sync read_rows interleaved payload parity", matches(sync_mix.data() + i * row_bytes, off, row_bytes));
    }
    __atomic_store_n(&hdr[2], seq_mix, __ATOMIC_RELEASE);
}

int main() {
    testing t;
    temporary_file test_file;
    t.test("test_pattern", [&] (testing & t) { check_test_pattern(t); });
    t.test("write_test_file", [&] (testing &) { write_test_file(test_file.path); });

    t.test("nano_file.buffered", [&] (testing & t) { check_file(t, test_file.path, false); });
    t.test("nano_file.direct", [&] (testing & t) { check_file(t, test_file.path, true); });
    t.test("nano_file.direct_fallback", [&] (testing & t) { check_direct_io_fallback(t, test_file.path); });
    t.test("nano_mmap", [&] (testing & t) { check_mmap(t, test_file.path); });
    t.test("nano_mlock", [&] (testing & t) { check_mlock(t, test_file.path); });
    t.test("nano_file_row_reader", [&] (testing & t) { check_row_reader(t, test_file.path); });
    return t.summary();
}
