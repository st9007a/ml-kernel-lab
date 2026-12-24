include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.17.0
    GIT_SHALLOW TRUE
)
set(INSTALL_GTEST OFF)
set(BUILD_GMOCK OFF)
FetchContent_MakeAvailable(googletest)

add_executable(metal_tests
    test_vector_add.cpp
    test_swiglu.cpp
)
target_link_libraries(metal_tests PRIVATE metal_runtime GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(metal_tests)
