add_library(engine_tensor STATIC
    src/tensor.cpp)

target_include_directories(engine_tensor
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_compile_options(engine_tensor
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
)