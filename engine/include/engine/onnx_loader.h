#pragma once
#include "graph.h"

namespace engine {
    std::vector<float> data_to_vector(onnx::TensorProto tensor_proto);
    Graph load_onnx(const std::string & path);
}