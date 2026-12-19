add_executable(tools
    inspect_onnx.cpp)

target_link_libraries(tools
    PRIVATE
        engine
)

target_compile_options(tools
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)
