#include "batch-copy.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "ggml-cpp.h"

#include <algorithm>
#include <climits>

struct ggml_cuda_batch_copy_descriptor {
    const unsigned char * src;
    unsigned char * dst;
    size_t size;
};

static __global__ void ggml_cuda_batch_copy_kernel(const ggml_cuda_batch_copy_descriptor * copies, size_t count) {
    // Blocks along y cooperate on each descriptor.
    const size_t index = blockIdx.x;
    if (index >= count) {
        return;
    }
    const size_t first = (size_t) blockIdx.y * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.y * blockDim.x;
    const auto copy = copies[index];
    // Use 16-, 8-, 4-, or 2-byte copies when both pointers meet that alignment; threads copy separate chunks.
    const uintptr_t alignment = (uintptr_t) copy.src | (uintptr_t) copy.dst;
    size_t tail = 0;
    if (alignment % 16 == 0) {
        for (size_t i = first; i < copy.size / 16; i += stride) {
            ggml_cuda_memcpy_1<16>(copy.dst + 16*i, copy.src + 16*i);
        }
        tail = copy.size / 16 * 16;
    } else if (alignment % 8 == 0) {
        for (size_t i = first; i < copy.size / 8; i += stride) {
            ggml_cuda_memcpy_1<8>(copy.dst + 8*i, copy.src + 8*i);
        }
        tail = copy.size / 8 * 8;
    } else if (alignment % 4 == 0) {
        for (size_t i = first; i < copy.size / 4; i += stride) {
            ggml_cuda_memcpy_1<4>(copy.dst + 4*i, copy.src + 4*i);
        }
        tail = copy.size / 4 * 4;
    } else if (alignment % 2 == 0) {
        for (size_t i = first; i < copy.size / 2; i += stride) {
            ggml_cuda_memcpy_1<2>(copy.dst + 2*i, copy.src + 2*i);
        }
        tail = copy.size / 2 * 2;
    }
    // Copy trailing bytes, or the entire range when no wider alignment is available.
    for (size_t i = tail + first; i < copy.size; i += stride) {
        ggml_cuda_memcpy_1<1>(copy.dst + i, copy.src + i);
    }
}

struct ggml_cuda_batch_copy_mapping {
    void * host = nullptr;
    unsigned char * device = nullptr;

    ggml_cuda_batch_copy_mapping(void * host, size_t size) {
        const cudaError_t err = cudaHostRegister(host, size, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
            return;
        }
        this->host = host;
        if (cudaHostGetDevicePointer((void **) &device, host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            device = nullptr;
            return;
        }
    }

    ggml_cuda_batch_copy_mapping(const ggml_cuda_batch_copy_mapping &) = delete;
    ggml_cuda_batch_copy_mapping & operator=(const ggml_cuda_batch_copy_mapping &) = delete;

    ~ggml_cuda_batch_copy_mapping() {
        if (host) {
            // Release only the registration acquired by this object.
            CUDA_CHECK(cudaHostUnregister(host));
        }
    }
};

static bool ggml_cuda_copy_tensor_n(int device, cudaMemcpyKind direction,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    const bool to_host = direction == cudaMemcpyDeviceToHost;
    // Provisional dispatch values based on experiments.
    constexpr size_t min_batch_reads = 128;
    constexpr size_t max_kernel_read_bytes = 128 * 1024;
    // Collect destination ranges; repeated sources are allowed.
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(n_tensors);
    size_t payload_bytes = 0;
    uintptr_t begin = UINTPTR_MAX;
    uintptr_t end = 0;
    // Number of non-empty reads whose size is at most max_kernel_read_bytes.
    size_t n_reads_small = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        const uintptr_t address = (uintptr_t) data[i];
        GGML_ASSERT(address <= UINTPTR_MAX - sizes[i]);
        GGML_ASSERT(payload_bytes <= SIZE_MAX - sizes[i]);
        payload_bytes += sizes[i];
        n_reads_small += sizes[i] <= max_kernel_read_bytes;
        begin = std::min(begin, address);
        end = std::max(end, address + sizes[i]);
        const uintptr_t destination = to_host ? address : (uintptr_t) tensors[i]->data + offsets[i];
        GGML_ASSERT(destination <= UINTPTR_MAX - sizes[i]);
        ranges.emplace_back(destination, destination + sizes[i]);
    }
    if (ranges.empty()) {
        return true;
    }
    // Total number of non-empty reads.
    const size_t n_reads = ranges.size();
    if (n_reads > SIZE_MAX / sizeof(ggml_cuda_batch_copy_descriptor) || n_reads > INT_MAX) {
        return false;
    }
    if (n_reads < 2 || (n_reads < min_batch_reads && n_reads_small == n_reads)) {
        return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        // Preserve the ordered copy path when destinations overlap.
        if (ranges[i].first < ranges[i - 1].second) {
            return false;
        }
    }
    // Limit gaps in the CPU span without underflow when sources overlap.
    if (end - begin > payload_bytes && end - begin - payload_bytes > payload_bytes) {
        return false;
    }
    // Register and map the CPU span for direct kernel access.
    ggml_cuda_batch_copy_mapping mapping((void *) begin, end - begin);
    if (!mapping.host) {
        return false;
    }
    // Reads selected for the kernel; zero means all reads use DMA.
    size_t n_reads_kernel = mapping.device && n_reads_small >= min_batch_reads ? n_reads_small : 0;
    // Keep descriptor storage alive until the final stream synchronization.
    constexpr size_t max_batch_descriptors = 128 * 1024;
    const size_t bytes = std::min(n_reads_kernel, max_batch_descriptors) * sizeof(ggml_cuda_batch_copy_descriptor);
    ggml_backend_buffer_ptr descriptors(n_reads_kernel ? ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), bytes) : nullptr);
    if (!descriptors) {
        n_reads_kernel = 0;
    }
    const auto host_type = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_ptr host_descriptors(n_reads_kernel ? ggml_backend_buft_alloc_buffer(host_type, bytes) : nullptr);
    if (!host_descriptors || ggml_backend_buffer_get_type(host_descriptors.get()) != host_type) {
        n_reads_kernel = 0;
    }
    if (n_reads_kernel) {
        auto * copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(host_descriptors.get()));
        auto * device_copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(descriptors.get()));
        const int threads = 256;
        const size_t nsm = ggml_cuda_info().devices[device].nsm;
        size_t i = 0;
        for (size_t first = 0; first < n_reads_kernel; first += max_batch_descriptors) {
            const size_t n_batch = std::min(n_reads_kernel - first, max_batch_descriptors);
            size_t count = 0;
            for (; i < n_tensors && count < n_batch; ++i) {
                if (sizes[i] == 0 || sizes[i] > max_kernel_read_bytes) {
                    continue;
                }
                auto * host = mapping.device + ((uintptr_t) data[i] - begin);
                auto * tensor = (unsigned char *) tensors[i]->data + offsets[i];
                copies[count++] = {to_host ? tensor : host, to_host ? host : tensor, sizes[i]};
            }
            const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm + n_batch - 1) / n_batch));
            const dim3 blocks((unsigned int) n_batch, (unsigned int) blocks_per_copy);
            // Stream ordering keeps each kernel ahead of the next descriptor overwrite.
            CUDA_CHECK(cudaMemcpyAsync(device_copies, copies, n_batch * sizeof(copies[0]), cudaMemcpyHostToDevice, cudaStreamPerThread));
            ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(device_copies, n_batch);
            CUDA_CHECK(cudaGetLastError());
            if (first + n_batch < n_reads_kernel) {
                // Wait before refilling the pinned host descriptor buffer.
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }
    }
    // Keep the CPU span pinned for DMA too; overlapping destinations already declined above.
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] && (!n_reads_kernel || sizes[i] > max_kernel_read_bytes)) {
            void * host = const_cast<void *>(data[i]);
            void * tensor = (char *) tensors[i]->data + offsets[i];
            CUDA_CHECK(cudaMemcpyAsync(to_host ? host : tensor, to_host ? tensor : host, sizes[i], direction, cudaStreamPerThread));
        }
    }
    // Wait for transfers before releasing the CPU mapping and descriptor buffers.
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyDeviceToHost, tensors, data, offsets, sizes, n_tensors);
}

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyHostToDevice, tensors, data, offsets, sizes, n_tensors);
}

static bool ggml_cuda_ensure_d2d_ring(ggml_backend_cuda_context * cuda_ctx) {
    if (cuda_ctx->d2d_host_descs != nullptr && cuda_ctx->d2d_dev_descs != nullptr && cuda_ctx->d2d_start_event != nullptr) {
        return true;
    }
    if (cuda_ctx->d2d_alloc_failed) {
        return false;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    const size_t ring_bytes = (size_t) ggml_backend_cuda_context::D2D_NUM_SLOTS *
                              ggml_backend_cuda_context::D2D_MAX_DESCS *
                              sizeof(ggml_cuda_batch_copy_descriptor);
    auto cleanup = [&]() {
        if (cuda_ctx->d2d_start_event != nullptr) {
            (void) cudaEventDestroy(cuda_ctx->d2d_start_event);
            cuda_ctx->d2d_start_event = nullptr;
        }
        for (int i = 0; i < ggml_backend_cuda_context::D2D_NUM_SLOTS; ++i) {
            if (cuda_ctx->d2d_slot_events[i] != nullptr) {
                (void) cudaEventDestroy(cuda_ctx->d2d_slot_events[i]);
                cuda_ctx->d2d_slot_events[i] = nullptr;
            }
            cuda_ctx->d2d_slot_armed[i] = false;
        }
        if (cuda_ctx->d2d_host_descs != nullptr) {
            (void) cudaFreeHost(cuda_ctx->d2d_host_descs);
            cuda_ctx->d2d_host_descs = nullptr;
        }
        if (cuda_ctx->d2d_dev_descs != nullptr) {
            (void) cudaFree(cuda_ctx->d2d_dev_descs);
            cuda_ctx->d2d_dev_descs = nullptr;
        }
        cuda_ctx->d2d_alloc_failed = true;
        return false;
    };

    if (cudaEventCreateWithFlags(&cuda_ctx->d2d_start_event, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return cleanup();
    }
    for (int i = 0; i < ggml_backend_cuda_context::D2D_NUM_SLOTS; ++i) {
        if (cudaEventCreateWithFlags(&cuda_ctx->d2d_slot_events[i], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return cleanup();
        }
    }
    if (cudaHostAlloc(&cuda_ctx->d2d_host_descs, ring_bytes, cudaHostAllocDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        return cleanup();
    }
    if (cudaMalloc(&cuda_ctx->d2d_dev_descs, ring_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return cleanup();
    }
    return true;
}

static bool ggml_cuda_batch_copy_d2d_launch(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_d2d_copy_desc * copies, size_t count, cudaEvent_t wait_event, int * out_slot) {
    if (cuda_ctx == nullptr || copies == nullptr || count == 0 || count > ggml_backend_cuda_context::D2D_MAX_DESCS) {
        return false;
    }
    if (cuda_ctx->curr_stream_no != 0) {
        return false;
    }
    if (!ggml_cuda_ensure_d2d_ring(cuda_ctx)) {
        return false;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const int slot = cuda_ctx->d2d_slot_idx;
    if (cuda_ctx->d2d_slot_armed[slot]) {
        CUDA_CHECK(cudaEventSynchronize(cuda_ctx->d2d_slot_events[slot]));
        cuda_ctx->d2d_slot_armed[slot] = false;
        if (cuda_ctx->d2d_store_slot == slot) {
            cuda_ctx->d2d_store_slot = -1;
        }
    }

    const size_t slot_off = (size_t) slot * ggml_backend_cuda_context::D2D_MAX_DESCS;
    auto * host_slot = static_cast<ggml_cuda_batch_copy_descriptor *>(cuda_ctx->d2d_host_descs) + slot_off;
    auto * dev_slot  = static_cast<ggml_cuda_batch_copy_descriptor *>(cuda_ctx->d2d_dev_descs)  + slot_off;

    for (size_t i = 0; i < count; ++i) {
        host_slot[i] = {
            static_cast<const unsigned char *>(copies[i].src),
            static_cast<unsigned char *>(copies[i].dst),
            copies[i].size
        };
    }

    cudaStream_t main_stream = cuda_ctx->stream();
    cudaStream_t d2d_stream  = cuda_ctx->stream(cuda_ctx->device, 1);

    if (wait_event == nullptr) {
        CUDA_CHECK(cudaEventRecord(cuda_ctx->d2d_start_event, main_stream));
        wait_event = cuda_ctx->d2d_start_event;
    }
    CUDA_CHECK(cudaStreamWaitEvent(d2d_stream, wait_event, 0));
    CUDA_CHECK(cudaMemcpyAsync(dev_slot, host_slot, count * sizeof(ggml_cuda_batch_copy_descriptor), cudaMemcpyHostToDevice, d2d_stream));

    const int threads = 256;
    const size_t nsm = ggml_cuda_info().devices[cuda_ctx->device].nsm;
    const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm * 4 + count - 1) / count));
    const dim3 blocks((unsigned int) count, (unsigned int) blocks_per_copy);
    ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, d2d_stream>>>(dev_slot, count);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(cuda_ctx->d2d_slot_events[slot], d2d_stream));
    cuda_ctx->d2d_slot_armed[slot] = true;
    cuda_ctx->d2d_slot_idx         = (slot + 1) % ggml_backend_cuda_context::D2D_NUM_SLOTS;
    *out_slot = slot;
    return true;
}

bool ggml_cuda_batch_copy_d2d_begin(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_d2d_copy_desc * copies, size_t count, bool use_prefetch_mark) {
    if (cuda_ctx == nullptr) {
        return false;
    }
    if (cuda_ctx->d2d_pending_count >= ggml_backend_cuda_context::D2D_NUM_PENDING) {
        ggml_cuda_batch_copy_d2d_join(cuda_ctx);
    }
    cudaEvent_t wait_event = nullptr;
    if (use_prefetch_mark) {
        if (cuda_ctx->h2d_start_event == nullptr) {
            return false;
        }
        wait_event = cuda_ctx->h2d_start_event;
    }
    int slot = -1;
    if (!ggml_cuda_batch_copy_d2d_launch(cuda_ctx, copies, count, wait_event, &slot)) {
        return false;
    }
    cuda_ctx->d2d_pending_slots[cuda_ctx->d2d_pending_tail] = slot;
    cuda_ctx->d2d_pending_tail = (cuda_ctx->d2d_pending_tail + 1) % ggml_backend_cuda_context::D2D_NUM_PENDING;
    cuda_ctx->d2d_pending_count++;
    return true;
}

void ggml_cuda_batch_copy_d2d_join(ggml_backend_cuda_context * cuda_ctx) {
    if (cuda_ctx == nullptr || cuda_ctx->d2d_pending_count <= 0) {
        return;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    const int slot = cuda_ctx->d2d_pending_slots[cuda_ctx->d2d_pending_head];
    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), cuda_ctx->d2d_slot_events[slot], 0));
    cuda_ctx->d2d_pending_slots[cuda_ctx->d2d_pending_head] = -1;
    cuda_ctx->d2d_pending_head = (cuda_ctx->d2d_pending_head + 1) % ggml_backend_cuda_context::D2D_NUM_PENDING;
    cuda_ctx->d2d_pending_count--;
}

bool ggml_cuda_batch_copy_d2d_store(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_d2d_copy_desc * copies, size_t count, bool join_main) {
    int slot = -1;
    if (!ggml_cuda_batch_copy_d2d_launch(cuda_ctx, copies, count, nullptr, &slot)) {
        return false;
    }
    if (join_main) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), cuda_ctx->d2d_slot_events[slot], 0));
        cuda_ctx->d2d_store_slot = -1;
    } else {
        cuda_ctx->d2d_store_slot = slot;
    }
    return true;
}

void ggml_cuda_d2d_store_join(ggml_backend_cuda_context * cuda_ctx) {
    if (cuda_ctx == nullptr || cuda_ctx->d2d_store_slot < 0) {
        return;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), cuda_ctx->d2d_slot_events[cuda_ctx->d2d_store_slot], 0));
    cuda_ctx->d2d_store_slot = -1;
}

bool ggml_cuda_prefetch_mark(ggml_backend_cuda_context * cuda_ctx) {
    if (cuda_ctx == nullptr || cuda_ctx->curr_stream_no != 0) {
        return false;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    if (cuda_ctx->h2d_start_event == nullptr) {
        if (cudaEventCreateWithFlags(&cuda_ctx->h2d_start_event, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            cuda_ctx->h2d_start_event = nullptr;
            return false;
        }
    }
    for (int i = 0; i < ggml_backend_cuda_context::H2D_NUM_EVENTS; ++i) {
        if (cuda_ctx->h2d_done_events[i] == nullptr) {
            if (cudaEventCreateWithFlags(&cuda_ctx->h2d_done_events[i], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                cuda_ctx->h2d_done_events[i] = nullptr;
                return false;
            }
        }
    }
    CUDA_CHECK(cudaEventRecord(cuda_ctx->h2d_start_event, cuda_ctx->stream()));
    return true;
}

bool ggml_cuda_h2d_begin(ggml_backend_cuda_context * cuda_ctx) {
    if (cuda_ctx == nullptr || cuda_ctx->h2d_start_event == nullptr || cuda_ctx->curr_stream_no != 0) {
        return false;
    }
    if (cuda_ctx->h2d_done_events[cuda_ctx->h2d_done_tail] == nullptr) {
        return false;
    }
    if (cuda_ctx->h2d_done_count >= ggml_backend_cuda_context::H2D_NUM_EVENTS) {
        ggml_cuda_h2d_join(cuda_ctx);
    }
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t h2d_stream = cuda_ctx->stream(cuda_ctx->device, 2);
    CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, cuda_ctx->h2d_start_event, 0));
    if (cuda_ctx->d2d_store_slot >= 0) {
        CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, cuda_ctx->d2d_slot_events[cuda_ctx->d2d_store_slot], 0));
    }
    return true;
}

void ggml_cuda_h2d_copy(ggml_backend_cuda_context * cuda_ctx, ggml_tensor * dst, const void * src_host, size_t offset, size_t size) {
    if (cuda_ctx == nullptr || dst == nullptr || size == 0) {
        return;
    }
    cudaStream_t h2d_stream = cuda_ctx->stream(cuda_ctx->device, 2);
    CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + offset, src_host, size, cudaMemcpyHostToDevice, h2d_stream));
}

void ggml_cuda_h2d_end(ggml_backend_cuda_context * cuda_ctx) {
    if (cuda_ctx == nullptr || cuda_ctx->h2d_done_events[cuda_ctx->h2d_done_tail] == nullptr) {
        return;
    }
    CUDA_CHECK(cudaEventRecord(cuda_ctx->h2d_done_events[cuda_ctx->h2d_done_tail], cuda_ctx->stream(cuda_ctx->device, 2)));
    cuda_ctx->h2d_done_tail = (cuda_ctx->h2d_done_tail + 1) % ggml_backend_cuda_context::H2D_NUM_EVENTS;
    cuda_ctx->h2d_done_count++;
}

void ggml_cuda_h2d_join(ggml_backend_cuda_context * cuda_ctx) {
    if (cuda_ctx == nullptr || cuda_ctx->h2d_done_count <= 0) {
        return;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), cuda_ctx->h2d_done_events[cuda_ctx->h2d_done_head], 0));
    cuda_ctx->h2d_done_head = (cuda_ctx->h2d_done_head + 1) % ggml_backend_cuda_context::H2D_NUM_EVENTS;
    cuda_ctx->h2d_done_count--;
}
