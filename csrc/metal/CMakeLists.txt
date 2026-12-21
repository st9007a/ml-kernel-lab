find_program(XCRUN_EXECUTABLE xcrun REQUIRED)

set(METAL_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders")
set(METAL_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel/vector_add.metal")
set(METAL_AIR "${METAL_OUTPUT_DIR}/vector_add.air")
set(METAL_LIBRARY "${METAL_OUTPUT_DIR}/kernels.metallib")

file(MAKE_DIRECTORY "${METAL_OUTPUT_DIR}")

set(METAL_FLAGS)

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    list(APPEND METAL_FLAGS -O0 -frecord-sources)
elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    list(APPEND METAL_FLAGS -O2 -frecord-sources)
else()
    list(APPEND METAL_FLAGS -O2)
endif()

add_custom_command(
    OUTPUT "${METAL_AIR}"
    COMMAND "${XCRUN_EXECUTABLE}" -sdk macosx metal
            ${METAL_FLAGS}
            -c "${METAL_SOURCE}"
            -o "${METAL_AIR}"
    DEPENDS "${METAL_SOURCE}"
    COMMENT "Compiling vector_add.metal"
    VERBATIM
)

add_custom_command(
    OUTPUT "${METAL_LIBRARY}"
    COMMAND "${XCRUN_EXECUTABLE}" -sdk macosx metal
            ${METAL_FLAGS}
            "${METAL_AIR}"
            -o "${METAL_LIBRARY}"
    DEPENDS "${METAL_AIR}"
    COMMENT "Linking kernels.metallib"
    VERBATIM
)

add_custom_target(metal_kernels ALL
    DEPENDS "${METAL_LIBRARY}"
)

add_library(metal_runtime STATIC runtime/metal_cpp.cpp)
target_include_directories(metal_runtime PUBLIC "${PROJECT_SOURCE_DIR}/third-party/metal-cpp")
target_link_libraries(metal_runtime PUBLIC "-framework Foundation" "-framework Metal")

if(BUILD_TESTING)
    add_executable(test_vector_add tests/test_vector_add.cpp)
    target_link_libraries(test_vector_add PRIVATE metal_runtime)
    target_compile_definitions(test_vector_add PRIVATE METAL_LIBRARY_PATH="${METAL_LIBRARY}")
    add_dependencies(test_vector_add metal_kernels)
    add_test(NAME metal.vector_add COMMAND test_vector_add)
endif()
