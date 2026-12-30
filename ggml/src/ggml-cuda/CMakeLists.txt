cmake_minimum_required(VERSION 3.18)  # for CMAKE_CUDA_ARCHITECTURES

find_package(CUDAToolkit)

if (CUDAToolkit_FOUND)
    message(STATUS "CUDA Toolkit found")

    # The kernels are written for compute capability 8.9 only (Ada Lovelace: RTX 4070).
    set(CMAKE_CUDA_ARCHITECTURES 89-real)

    enable_language(CUDA)

    set(GGML_CUDA_SUBDIRS runtime attention matmul moe recurrent speculative elementwise)
    set(GGML_HEADERS_CUDA "../../include/ggml-cuda.h")
    set(GGML_SOURCES_CUDA "")
    foreach(SUBDIR IN LISTS GGML_CUDA_SUBDIRS)
        file(GLOB SUB_HDRS "${SUBDIR}/*.cuh" "${SUBDIR}/*.h")
        file(GLOB SUB_SRCS "${SUBDIR}/*.cu")
        list(APPEND GGML_HEADERS_CUDA ${SUB_HDRS})
        list(APPEND GGML_SOURCES_CUDA ${SUB_SRCS})
    endforeach()

    file(GLOB   SRCS "matmul/template-instances/mmq*.cu")
    list(APPEND GGML_SOURCES_CUDA ${SRCS})
    file(GLOB   SRCS "matmul/template-instances/mmf*.cu")
    list(APPEND GGML_SOURCES_CUDA ${SRCS})

    ggml_cuda_fattn_instances(${CMAKE_CURRENT_SOURCE_DIR} SRCS)
    list(APPEND GGML_SOURCES_CUDA ${SRCS})

    ggml_add_backend_library(ggml-cuda
                             ${GGML_HEADERS_CUDA}
                             ${GGML_SOURCES_CUDA}
                            )

    target_include_directories(ggml-cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/runtime
        ${CMAKE_CURRENT_SOURCE_DIR}/attention
        ${CMAKE_CURRENT_SOURCE_DIR}/matmul
        ${CMAKE_CURRENT_SOURCE_DIR}/moe
        ${CMAKE_CURRENT_SOURCE_DIR}/recurrent
        ${CMAKE_CURRENT_SOURCE_DIR}/speculative
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise
    )

    target_link_libraries(ggml-cuda PRIVATE ${CMAKE_DL_LIBS})

    if (GGML_CUDA_GRAPHS)
        add_compile_definitions(GGML_CUDA_USE_GRAPHS)
    endif()

    target_link_libraries(ggml-cuda PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cuda_driver)

    set(CUDA_CXX_FLAGS "")

    set(CUDA_FLAGS -use_fast_math -extended-lambda)

    if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
        # Options are:
        # - none (not recommended)
        # - speed (nvcc's default)
        # - balance
        # - size
        list(APPEND CUDA_FLAGS -compress-mode=${GGML_CUDA_COMPRESSION_MODE})
    endif()

    if (GGML_FATAL_WARNINGS)
        list(APPEND CUDA_FLAGS -Werror all-warnings)
    endif()

    if (GGML_ALL_WARNINGS)
        set(NVCC_CMD ${CMAKE_CUDA_COMPILER} .c)
        if (NOT CMAKE_CUDA_HOST_COMPILER STREQUAL "")
            list(APPEND NVCC_CMD -ccbin ${CMAKE_CUDA_HOST_COMPILER})
        endif()

        execute_process(
            COMMAND ${NVCC_CMD} -Xcompiler "-dumpfullversion -dumpversion"
            OUTPUT_VARIABLE CUDA_CCVER
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )

        message(STATUS "CUDA host compiler is GNU ${CUDA_CCVER}")

        ggml_get_flags("GNU" ${CUDA_CCVER})
        list(APPEND CUDA_CXX_FLAGS ${CXX_FLAGS} ${GF_CXX_FLAGS})  # This is passed to -Xcompiler later
    endif()

    list(APPEND CUDA_CXX_FLAGS -Wno-pedantic)

    list(JOIN   CUDA_CXX_FLAGS " " CUDA_CXX_FLAGS_JOINED)  # pass host compiler flags as a single argument

    if (NOT CUDA_CXX_FLAGS_JOINED STREQUAL "")
        list(APPEND CUDA_FLAGS -Xcompiler ${CUDA_CXX_FLAGS_JOINED})
    endif()

    target_compile_options(ggml-cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${CUDA_FLAGS}>")
else()
    message(FATAL_ERROR "CUDA Toolkit not found")
endif()
