add_subdirectory(hash)
add_subdirectory(nlohmann)

# only used by server
if (NANO_BUILD_COMMON)
    add_subdirectory(cpp-httplib)
endif()
