find_program(XCRUN_EXECUTABLE xcrun REQUIRED)

set(METAL_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders")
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

file(GLOB METAL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernel/*.metal"
)

set(METAL_AIR_FILES)
foreach(source IN LISTS METAL_SOURCES)
    get_filename_component(name "${source}" NAME_WLE)
    set(air "${METAL_OUTPUT_DIR}/${name}.air")
    list(APPEND METAL_AIR_FILES "${air}")

    add_custom_command(
        OUTPUT "${air}"
        COMMAND "${XCRUN_EXECUTABLE}" -sdk macosx metal
                ${METAL_FLAGS}
                -c "${source}"
                -o "${air}"
        DEPENDS "${source}"
        COMMENT "Compiling ${name}.metal"
        VERBATIM
    )
endforeach()

add_custom_command(
    OUTPUT "${METAL_LIBRARY}"
    COMMAND "${XCRUN_EXECUTABLE}" -sdk macosx metal
            ${METAL_FLAGS}
            ${METAL_AIR_FILES}
            -o "${METAL_LIBRARY}"
    DEPENDS ${METAL_AIR_FILES}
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
