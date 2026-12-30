# nano-perplexity-impl: perplexity logic, reusable by app

set(TARGET nano-perplexity-impl)

add_library(${TARGET} perplexity.cpp)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC nano-common nano ${CMAKE_THREAD_LIBS_INIT})

if(NANO_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# nano-perplexity executable

set(TARGET nano-perplexity)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE nano-perplexity-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(NANO_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
