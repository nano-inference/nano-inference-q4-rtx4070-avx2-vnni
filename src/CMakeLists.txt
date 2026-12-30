nano_add_compile_flags()

#
# libraries
#

# nano

file(GLOB NANO_MODELS_SOURCES "models/*.cpp")

set(NANO_CORE_SOURCES
    model/nano-arch.cpp
    model/nano-hparams.cpp
    model/nano-mmap.cpp
    model/nano-model-loader.cpp
    model/nano-model.cpp
    model/nano-vocab.cpp
    model/unicode-data.cpp
    model/unicode.cpp
    memory/nano-kv-cache-iswa.cpp
    memory/nano-kv-cache.cpp
    memory/nano-memory-hybrid.cpp
    memory/nano-memory-recurrent.cpp
    memory/nano-memory.cpp
    moe/moe-cache-borrow.cpp
    moe/moe-cache-copy.cpp
    moe/moe-cache-host.cpp
    moe/moe-cache.cpp
    runtime/nano-batch.cpp
    runtime/nano-context.cpp
    runtime/nano-cparams.cpp
    runtime/nano-grammar.cpp
    runtime/nano-graph.cpp
    runtime/nano-impl.cpp
    runtime/nano-io.cpp
    runtime/nano-sampler.cpp
    runtime/nano.cpp
)

add_library(nano
            ../include/nano.h
            ${NANO_CORE_SOURCES}
            model/unicode.h
            ${NANO_MODELS_SOURCES}
            )

set_target_properties(nano PROPERTIES
    VERSION ${NANO_VERSION_BASE}
    SOVERSION ${NANO_VERSION_MAJOR}
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${NANO_CORE_SOURCES} ../include/nano.h model/unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(runtime/nano-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/nano-version.h @ONLY)

target_include_directories(nano PRIVATE
    .
    model
    models
    memory
    moe
    runtime
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_include_directories(nano PUBLIC ../include)
target_compile_features   (nano PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(nano PUBLIC ggml PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(nano PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(nano PRIVATE NANO_BUILD)
    target_compile_definitions(nano PUBLIC  NANO_SHARED)
endif()
