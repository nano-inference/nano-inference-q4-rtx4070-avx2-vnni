cmake_minimum_required(VERSION 3.14...3.28) # for add_link_options and implicit target directories.
project("nano-inference" C CXX)
include(CheckIncludeFileCXX)

### Nano Inference version
set(NANO_VERSION_MAJOR 1)
set(NANO_VERSION_MINOR 2)
set(NANO_VERSION_PATCH 0)
set(NANO_VERSION_BASE "${NANO_VERSION_MAJOR}.${NANO_VERSION_MINOR}.${NANO_VERSION_PATCH}")

# whether this is a development/nightly build
# set this to OFF when making a release from a release tag (vX.Y.Z)
# ref: https://github.com/ggml-org/ggml/discussions/1579
option(NANO_BUILD_IS_DEV "nano: dev build" ON)

if (NANO_BUILD_IS_DEV)
    set(NANO_VERSION "${NANO_VERSION_BASE}-dev")
else()
    # TODO: check that the current commit is tagged correctly according to the version specified above
    set(NANO_VERSION "${NANO_VERSION_BASE}")
endif()

message(STATUS "Nano Inference version: ${NANO_VERSION}")

#set(CMAKE_WARN_DEPRECATED YES)
set(CMAKE_WARN_UNUSED_CLI YES)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

message("CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")

# Add path to modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(NANO_STANDALONE ON)
else()
    set(NANO_STANDALONE OFF)
endif()

option(BUILD_SHARED_LIBS "build shared libraries" ON)

set(NANO_TOOLS_INSTALL_DEFAULT ${NANO_STANDALONE})

#
# option list
#

# debug
option(NANO_ALL_WARNINGS "nano: enable all compiler warnings" ON)

# build
option(NANO_FATAL_WARNINGS "nano: enable -Werror flag" OFF)

# sanitizers
option(NANO_SANITIZE_THREAD    "nano: enable thread sanitizer"    OFF)
option(NANO_SANITIZE_ADDRESS   "nano: enable address sanitizer"   OFF)
option(NANO_SANITIZE_UNDEFINED "nano: enable undefined sanitizer" OFF)

# utils
option(NANO_BUILD_COMMON "nano: build common utils library" ${NANO_STANDALONE})

# extra artifacts
option(NANO_BUILD_TESTS     "nano: build tests"                                                                ${NANO_STANDALONE})
option(NANO_BUILD_TOOLS     "nano: build tools"                                                                ${NANO_STANDALONE})

option(NANO_TOOLS_INSTALL "nano: install tools" ${NANO_TOOLS_INSTALL_DEFAULT})
option(NANO_TESTS_INSTALL "nano: install tests" ON)


# Required for relocatable CMake package
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/build-info.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/common.cmake)

if (NOT DEFINED NANO_BUILD_NUMBER)
    set(NANO_BUILD_NUMBER        ${BUILD_NUMBER})
endif()
if (NOT DEFINED NANO_BUILD_COMMIT)
    set(NANO_BUILD_COMMIT        ${BUILD_COMMIT})
endif()

# override ggml options
set(GGML_ALL_WARNINGS   ${NANO_ALL_WARNINGS})
set(GGML_FATAL_WARNINGS ${NANO_FATAL_WARNINGS})

# change the default for these ggml options
if (NOT DEFINED GGML_CUDA_GRAPHS)
    set(GGML_CUDA_GRAPHS_DEFAULT ON)
endif()

#
# 3rd-party
#

if (NOT TARGET ggml)
    set(GGML_BUILD_NUMBER ${NANO_BUILD_NUMBER})
    set(GGML_BUILD_COMMIT ${NANO_BUILD_COMMIT})
    add_subdirectory(ggml)
endif()

#
# build the library
#

add_subdirectory(src)

#
# utils, programs, examples and tests
#

add_subdirectory(vendor)

if (NANO_BUILD_COMMON)
    add_subdirectory(common)
endif()

if (NANO_BUILD_COMMON AND NANO_BUILD_TESTS)
    include(CTest)
    add_subdirectory(tests)
endif()

if (NANO_BUILD_COMMON AND NANO_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

#
# install
#

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(NANO_INCLUDE_INSTALL_DIR ${CMAKE_INSTALL_INCLUDEDIR} CACHE PATH "Location of header  files")
set(NANO_LIB_INSTALL_DIR     ${CMAKE_INSTALL_LIBDIR}     CACHE PATH "Location of library files")
set(NANO_BIN_INSTALL_DIR     ${CMAKE_INSTALL_BINDIR}     CACHE PATH "Location of binary  files")

set(NANO_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/nano.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/nano-cpp.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/nano-ext.h)

set_target_properties(nano
    PROPERTIES
        PUBLIC_HEADER "${NANO_PUBLIC_HEADERS}")

install(TARGETS nano LIBRARY PUBLIC_HEADER)

if (NANO_BUILD_COMMON)
    install(TARGETS nano-common LIBRARY)
endif()

configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/nano-config.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/nano-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/nano
    PATH_VARS NANO_INCLUDE_INSTALL_DIR
              NANO_LIB_INSTALL_DIR
              NANO_BIN_INSTALL_DIR )

write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/nano-config-version.cmake
        VERSION ${NANO_VERSION}
    COMPATIBILITY SameMajorVersion)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/nano-config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/nano-config-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/nano)

configure_file(cmake/nano.pc.in
        "${CMAKE_CURRENT_BINARY_DIR}/nano.pc"
        @ONLY)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/nano.pc"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
