#pragma once
#include "engine/tensor.h"
#include "engine/graph.h"
#include "engine/kernels.h"
#include <vector>
#include <map>
#include <string>
#include <variant>
namespace engine {
    using Operator = std::variant<
            engine::kernels::GemmAttributes,
            engine::kernels::TanhAttributes
    >;
    
    class Engine {
    public:
        explicit Engine(Graph && graph);
        Engine(const Engine & engine)=delete;
        Engine& operator=(const Engine & engine)=delete;
        
        const Tensor& run(const Tensor& observations);

        std::vector<std::vector<size_t>> get_input_shape() const;

    private:

        struct NodeEngine {
            Operator op;
            std::vector<engine::Tensor*> inputs;
            std::vector<engine::Tensor*> outputs;
        };

        std::map<std::string,engine::Tensor> _library;
        std::vector<NodeEngine> _nodes;

        std::vector<Tensor*> _inputs;
        std::vector<Tensor*> _outputs;
    };
}