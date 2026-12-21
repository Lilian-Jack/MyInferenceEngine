#include "onnx_loader.h"
#include "proto/onnx.pb.h"
#include <iostream>
#include <fstream>
#include <string>
#include <cstring>
#include <vector>
#include <variant>

namespace engine {
    std::vector<float> data_to_vector(onnx::TensorProto tensor_proto){
        std::vector<float> values;
        if (!tensor_proto.raw_data().empty()) {
            const std::string& raw = tensor_proto.raw_data();
            if(tensor_proto.data_type()==onnx::TensorProto::FLOAT){
                values.resize((raw.size()/sizeof(float)));

                std::memcpy(values.data(),raw.data(),raw.size());
            }
            }
        else if (tensor_proto.float_data_size() > 0) {
            if(tensor_proto.data_type()==onnx::TensorProto::FLOAT){
                std::vector<float> values;
                values.assign(tensor_proto.float_data().begin(), tensor_proto.float_data().end());
            }
        }
        return values;
    }
    Graph load_onnx(const std::string & path){
        onnx::ModelProto model;
        
        //1.Ouverture et chargement du fichier
        std::ifstream file(path, std::ios_base::binary);
        if(!file.is_open()) {
            throw std::runtime_error("Impossible d'ouvrir le fichier : " + std::string(path));
        }
        if(!model.ParseFromIstream(&file)){
            throw std::runtime_error("Erreur de parsing ONNX\n");
        }

        const auto& graph_proto = model.graph();
        engine::Graph graph_engine;

        //2.Parses des inputs et outputs du graphe
        for(const auto & input : graph_proto.input()){
            engine::ValueInfo info;
            info.name = input.name();
            const auto & shape = input.type().tensor_type().shape();
            for(const auto & dim : shape.dim()){
                if(!dim.has_dim_value() || dim.dim_value() <= 0){
                    throw std::runtime_error("Dimension dynamique ou incorrect pour : " + input.name());
                }    
                info.dimensions.push_back(static_cast<size_t>(dim.dim_value()));
            }
            graph_engine.inputs.push_back(std::move(info));
        }

        for(const auto & output : graph_proto.output()){
            engine::ValueInfo info;
            info.name = output.name();
            const auto & shape = output.type().tensor_type().shape();
            for(const auto & dim : shape.dim()){
                if(!dim.has_dim_value() || dim.dim_value() <= 0){
                    throw std::runtime_error("Dimension dynamique ou incorrect pour : " + output.name());
                }    
                info.dimensions.push_back(static_cast<size_t>(dim.dim_value()));
            }
            graph_engine.outputs.push_back(std::move(info));
        }

        //3.Parses des nodes
        for(const auto & node_proto : graph_proto.node()){
            engine::Node node_engine;
            node_engine.name = node_proto.name();
            const std::string & op = node_proto.op_type();
            if(op=="Tanh") node_engine.type = engine::OpType::Tanh;
            else if(op=="Gemm") node_engine.type = engine::OpType::Gemm;

             for(const std::string & input : node_proto.input()) node_engine.inputs.push_back(std::move(input)); 
             for(const std::string & output : node_proto.output()) node_engine.outputs.push_back(std::move(output));
             
             for(const auto & attribute : node_proto.attribute()){
                switch (attribute.type()) {
                case onnx::AttributeProto::FLOAT:
                    node_engine.attributes[attribute.name()] = attribute.f();
                    break;
                case onnx::AttributeProto::INT:
                    node_engine.attributes[attribute.name()] = attribute.i();
                    break;
                default:
                    throw std::runtime_error("Problème d'attributs pour le node : " + node_proto.name());
                    break;
            }
             }
        }

        //4.Parses des initializers
         for(const auto & initializer : graph_proto.initializer()){
            std::vector<size_t> dimensions;
            for (const auto& dim : initializer.dims()) {
                dimensions.push_back(static_cast<size_t>(dim));
            }
            graph_engine.initializers[initializer.name()] = Tensor(dimensions,data_to_vector(initializer));
         }

        return graph_engine;

    }
}