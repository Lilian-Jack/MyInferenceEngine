find_package(Catch2 3 REQUIRED)

add_executable(tests
    cpp/test_tensor.cpp)


target_link_libraries(tests
    PRIVATE
        engine_tensor
        Catch2::Catch2WithMain
)

target_compile_options(tests
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

include(Catch)
catch_discover_tests(tests)