find_package(Catch2 3 REQUIRED)

add_executable(tests
    cpp/test_tensor.cpp
    cpp/test_loader_onnx.cpp
    cpp/test_tanh.cpp
    cpp/test_gemm.cpp
    cpp/test_engine.cpp)


target_link_libraries(tests
    PRIVATE
        engine
        Catch2::Catch2WithMain
)

target_compile_options(tests
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
)

target_compile_definitions(tests PRIVATE
    MODELS_DIR="${CMAKE_SOURCE_DIR}/models"
)

include(Catch)
catch_discover_tests(tests)