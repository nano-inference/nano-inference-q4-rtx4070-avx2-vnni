find_package(Threads REQUIRED)

nano_add_compile_flags()

function(nano_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(NANO_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${NANO_BUILD_UNPARSED_ARGUMENTS})

    if (NOT NANO_BUILD_LINK)
        set(NANO_BUILD_LINK nano-common)
    endif()

    if (DEFINED NANO_TEST_NAME)
        set(TEST_TARGET ${NANO_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${NANO_BUILD_LINK})
    if (NANO_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(nano_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(NANO_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${NANO_TEST_UNPARSED_ARGUMENTS})

    if (NOT NANO_TEST_LINK)
        set(NANO_TEST_LINK nano-common)
    endif()

    if (NOT DEFINED NANO_TEST_LABEL)
        set(NANO_TEST_LABEL "main")
    endif()
    if (NOT DEFINED NANO_TEST_WORKING_DIRECTORY)
        set(NANO_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED NANO_TEST_NAME)
        set(TEST_TARGET ${NANO_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (NANO_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${NANO_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${NANO_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${NANO_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${NANO_TEST_LABEL})
endfunction()

# Core backend and custom kernel tests
set(NANO_TEST_NAME test-backend-ops)
nano_build(test-backend-ops/main.cpp
            test-backend-ops/common.cpp
            test-backend-ops/gemm.cpp
            test-backend-ops/conv.cpp
            test-backend-ops/attention.cpp
            test-backend-ops/recurrent.cpp
            test-backend-ops/fusion.cpp
            test-backend-ops/other.cpp
            LINK ggml Threads::Threads)
unset(NANO_TEST_NAME)

nano_build_and_test(test-moe-cache-ops.cpp)
nano_build_and_test(test-kv-window.cpp LINK ggml)
nano_build_and_test(test-tiled-mulmat.cpp LABEL "main behavior backend" LINK ggml)
nano_build_and_test(test-graph-replay.cpp LABEL "main behavior backend" LINK ggml)

# Memory, batching, and mmap tests
nano_build_and_test(test-batch-alloc.cpp LABEL behavior LINK nano)
target_include_directories(test-batch-alloc PRIVATE
    ${PROJECT_SOURCE_DIR}/src/model
    ${PROJECT_SOURCE_DIR}/src/memory
    ${PROJECT_SOURCE_DIR}/src/runtime
)
nano_build_and_test(test-kpool.cpp LABEL behavior)
target_include_directories(test-kpool PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/model
    ${PROJECT_SOURCE_DIR}/src/memory
    ${PROJECT_SOURCE_DIR}/src/runtime
)
nano_build_and_test(test-nano-mmap.cpp ${PROJECT_SOURCE_DIR}/src/runtime/nano-impl.cpp ${PROJECT_SOURCE_DIR}/src/model/nano-mmap.cpp LABEL behavior)
target_include_directories(test-nano-mmap PRIVATE ${PROJECT_SOURCE_DIR}/src/model ${PROJECT_SOURCE_DIR}/src/runtime)
target_compile_definitions(test-nano-mmap PRIVATE NANO_BUILD)

# Sampling, chat templates, Jinja, and tool-call parsing tests
nano_build_and_test(test-sampling.cpp LABEL behavior)
nano_build_and_test(test-reasoning-budget.cpp LABEL behavior)
nano_build_and_test(test-jinja.cpp LABEL behavior)
nano_build_and_test(test-json-schema.cpp LABEL behavior)
nano_build_and_test(test-json-schema-to-grammar.cpp LABEL behavior)
nano_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp LABEL behavior)
nano_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

# GGML core tests
nano_build_and_test(test-gguf.cpp LABEL behavior LINK ggml)
nano_build_and_test(test-alloc.cpp LABEL "behavior backend" LINK ggml)

# Server prompt-cache scheduling tests
nano_build_and_test(
    test-prompt-cache.cpp
    ${PROJECT_SOURCE_DIR}/tools/server/server-common.cpp
    ${PROJECT_SOURCE_DIR}/tools/server/server-slot-sched.cpp
    LABEL behavior
    LINK nano-common vendor::hash
)
target_include_directories(test-prompt-cache PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR})

nano_build_and_test(test-context-copy.cpp
    LABEL behavior
    LINK nano-common Threads::Threads)
target_include_directories(test-context-copy PRIVATE
    ${PROJECT_SOURCE_DIR})
