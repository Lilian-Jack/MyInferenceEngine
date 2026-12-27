find_package(Protobuf REQUIRED)

add_library(onnx_proto STATIC)

protobuf_generate(
    TARGET onnx_proto
    LANGUAGE cpp
    PROTOS ${CMAKE_CURRENT_SOURCE_DIR}/proto/onnx.proto
    IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/proto   
)

#permet de rendre onnx_proto utilisable par les autres components
target_include_directories(onnx_proto PUBLIC ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(onnx_proto PUBLIC protobuf::libprotobuf)


add_library(engine STATIC
    src/tensor.cpp
    src/onnx_loader.cpp
    src/kernels.cpp
    src/engine.cpp)

target_include_directories(engine
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_link_libraries(engine PUBLIC onnx_proto)

set_target_properties(engine onnx_proto PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_compile_options(engine
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
)