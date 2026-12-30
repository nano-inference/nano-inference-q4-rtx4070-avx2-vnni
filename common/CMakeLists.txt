find_package(Threads REQUIRED)

nano_add_compile_flags()

#
# nano-common-base
#

# Build info header

if(EXISTS "${PROJECT_SOURCE_DIR}/.git")
    set(GIT_DIR "${PROJECT_SOURCE_DIR}/.git")

    # Is git submodule
    if(NOT IS_DIRECTORY "${GIT_DIR}")
        file(READ ${GIT_DIR} REAL_GIT_DIR_LINK)
        string(REGEX REPLACE "gitdir: (.*)\n$" "\\1" REAL_GIT_DIR ${REAL_GIT_DIR_LINK})
        string(FIND "${REAL_GIT_DIR}" "/" SLASH_POS)
        if (SLASH_POS EQUAL 0)
            set(GIT_DIR "${REAL_GIT_DIR}")
        else()
            set(GIT_DIR "${PROJECT_SOURCE_DIR}/${REAL_GIT_DIR}")
        endif()
    endif()

    if(EXISTS "${GIT_DIR}/index")
        # For build-info.cpp below
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GIT_DIR}/index")
    else()
        message(WARNING "Git index not found in git repository.")
    endif()
else()
    message(WARNING "Git repository not found; to enable automatic generation of build info, make sure Git is installed and the project is a Git repository.")
endif()

set(TEMPLATE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/cli/build-info.cpp.in")
set(OUTPUT_FILE   "${CMAKE_CURRENT_BINARY_DIR}/build-info.cpp")

configure_file(${TEMPLATE_FILE} ${OUTPUT_FILE})

set(TARGET nano-common-base)
add_library(${TARGET} STATIC ${OUTPUT_FILE})

target_include_directories(${TARGET} PUBLIC . cli)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

#
# nano-common
#

set(TARGET nano-common)

add_library(${TARGET}
    cli/arg.cpp
    cli/arg.h
    cli/common.cpp
    cli/common.h
    cli/log.cpp
    cli/log.h
    chat/chat-peg-parser.cpp
    chat/chat-peg-parser.h
    chat/chat.cpp
    chat/chat.h
    chat/json-schema-to-grammar.cpp
    chat/json-schema-to-grammar.h
    chat/json-schema.cpp
    chat/json-schema.h
    chat/json.cpp
    chat/json.h
    chat/parsers/parsers.cpp
    chat/parsers/parsers.h
    chat/parsers/qwen3-coder.cpp
    chat/peg-parser.cpp
    chat/peg-parser.h
    chat/trie.cpp
    chat/trie.h
    chat/utf8.cpp
    chat/utf8.h
    chat/jinja/lexer.cpp
    chat/jinja/lexer.h
    chat/jinja/parser.cpp
    chat/jinja/parser.h
    chat/jinja/runtime.cpp
    chat/jinja/runtime.h
    chat/jinja/value.cpp
    chat/jinja/value.h
    chat/jinja/string.cpp
    chat/jinja/string.h
    chat/jinja/caps.cpp
    chat/jinja/caps.h
    sampling/reasoning-budget.cpp
    sampling/reasoning-budget.h
    sampling/sampling.cpp
    sampling/sampling.h
    speculative/speculative.cpp
    speculative/speculative.h
    )

set_target_properties(${TARGET} PROPERTIES
    VERSION ${NANO_VERSION_BASE}
    SOVERSION ${NANO_VERSION_MAJOR}
)

target_include_directories(${TARGET} PUBLIC . cli chat sampling speculative)
target_link_libraries     (${TARGET} PUBLIC vendor::nlohmann)
target_compile_features   (${TARGET} PUBLIC cxx_std_17)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_link_libraries(${TARGET} PUBLIC nano-common-base nano Threads::Threads)
