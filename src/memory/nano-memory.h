#pragma once

#include "nano.h"
#include "nano-graph.h"

#include <map>
#include <memory>
#include <functional>
#include <vector>

struct nano_ubatch;

class nano_batch_allocr;

class nano_io_write_i;
class nano_io_read_i;

// "memory" as in physical memory for a buffer type, in bytes
struct nano_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

using nano_memory_breakdown = std::map<ggml_backend_buffer_type_t, nano_memory_breakdown_data>;

struct nano_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;


    nano_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct nano_memory_bufs {
    explicit nano_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    const bool no_alloc;
};

enum nano_memory_status {
    NANO_MEMORY_STATUS_SUCCESS = 0,
    NANO_MEMORY_STATUS_NO_UPDATE,
    NANO_MEMORY_STATUS_FAILED_PREPARE,
    NANO_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
nano_memory_status nano_memory_status_combine(nano_memory_status s0, nano_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool nano_memory_status_is_fail(nano_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - nano_kv_cache_context
//   - nano_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is nano_memory_i::apply()
struct nano_memory_context_i {
    virtual ~nano_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const nano_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual nano_memory_status get_status() const = 0;
};

using nano_memory_context_ptr = std::unique_ptr<nano_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct nano_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~nano_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the nano_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual nano_memory_context_ptr init_batch(
            nano_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual nano_memory_context_ptr init_full() = 0;

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == NANO_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual nano_memory_context_ptr init_update(nano_context * lctx, bool optimize) = 0;

    // kv_rows: every attention of the graphs reads K and V through row lists, so a graph can see the whole cache at no cost
    virtual void set_kv_rows(bool /*kv_rows*/) {}

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (nano_seq_id seq_id,                              nano_pos p0, nano_pos p1) = 0;
    virtual void seq_cp  (nano_seq_id seq_id_src, nano_seq_id seq_id_dst, nano_pos p0, nano_pos p1) = 0;
    virtual void seq_keep(nano_seq_id seq_id) = 0;
    virtual void seq_add (nano_seq_id seq_id,                              nano_pos p0, nano_pos p1, nano_pos shift) = 0;
    virtual void seq_div (nano_seq_id seq_id,                              nano_pos p0, nano_pos p1, int d) = 0;

    virtual nano_pos seq_pos_min(nano_seq_id seq_id) const = 0;
    virtual nano_pos seq_pos_max(nano_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    // number of layers whose K/V are in the --kv-offload-dir file
    virtual uint32_t n_layers_in_file() const { return 0; }

    //
    // state write/read
    //

    virtual void state_write(nano_io_write_i & io, nano_seq_id seq_id = -1, nano_state_seq_flags flags = 0) const = 0;
    virtual void state_read (nano_io_read_i  & io, nano_seq_id seq_id = -1, nano_state_seq_flags flags = 0) = 0;
};

using nano_memory_ptr = std::unique_ptr<nano_memory_i>;
