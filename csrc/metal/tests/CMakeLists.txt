add_executable(metal_tests
    test_vector_add.cpp
    test_swiglu.cpp
)
target_link_libraries(metal_tests PRIVATE metal_runtime GTest::gtest_main)

gtest_discover_tests(metal_tests)
