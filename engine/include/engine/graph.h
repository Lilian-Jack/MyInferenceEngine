#pragma once
#include <vector>
#include <string>
#include <variant>
#include <map>
#include <cstdint>
#include "engine/tensor.h"

namespace engine {
    enum class OpType {
        Gemm,
        Tanh
    };

    using AttributeValue = std::variant<
        std::int64_t,
        float
    >;

    //struct plutot qu'un map pour garder l'ordre dans inputs et outputs
    struct ValueInfo {
        std::string name;
        std::vector<std::size_t> dimensions;
    };

    struct Node {
        std::string name;
        OpType type;
        std::vector<std::string> inputs;
        std::vector<std::string> outputs;
        std::map<std::string,AttributeValue> attributes; 
    };

    struct Graph {
        std::vector<ValueInfo> inputs;
        std::vector<ValueInfo> outputs;
        std::vector<Node> nodes;
        std::map<std::string, engine::Tensor> initializers; 
    };
}
