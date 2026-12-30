#pragma once

#ifndef __cplusplus
#error "This header is for C++ only"
#endif

#include <memory>

#include "nano.h"

struct nano_model_deleter {
    void operator()(nano_model * model) { nano_model_free(model); }
};

struct nano_context_deleter {
    void operator()(nano_context * context) { nano_free(context); }
};

struct nano_sampler_deleter {
    void operator()(nano_sampler * sampler) { nano_sampler_free(sampler); }
};

struct nano_batch_ext_deleter {
    void operator()(nano_batch_ext * batch) { nano_batch_ext_free(batch); }
};

typedef std::unique_ptr<nano_model, nano_model_deleter> nano_model_ptr;
typedef std::unique_ptr<nano_context, nano_context_deleter> nano_context_ptr;
typedef std::unique_ptr<nano_sampler, nano_sampler_deleter> nano_sampler_ptr;
typedef std::unique_ptr<nano_batch_ext, nano_batch_ext_deleter> nano_batch_ext_ptr;
