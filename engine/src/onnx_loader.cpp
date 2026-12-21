#include "engine/onnx_loader.h"
#include "proto/onnx.pb.h"
#include <fstream>
#include <string>
#include <cstring>
#include <vector>
#include <variant>
#include <stdexcept>

namespace engine {
    namespace {
        std::vector<float> data_to_vector(const onnx::TensorProto &tensor_proto){
            std::vector<float> values;
            if (!tensor_proto.raw_data().empty()) {
                const std::string& raw = tensor_proto.raw_data();
                if(tensor_proto.data_type()==onnx::TensorProto::FLOAT){
                    if(raw.size() != 0 && raw.size() % sizeof(float) == 0){
                        values.resize((raw.size()/sizeof(float)));
                        std::memcpy(values.data(),raw.data(),raw.size());
                    }else throw std::runtime_error("Taille des données incohérentes pour le tensor :" + tensor_proto.name());

                }else throw std::runtime_error("Type inconnue pour le tensor : " + tensor_proto.name());
            }
            else if (tensor_proto.float_data_size() > 0) {
                if(tensor_proto.data_type()==onnx::TensorProto::FLOAT){
                    values.assign(tensor_proto.float_data().begin(), tensor_proto.float_data().end());
                }else throw std::runtime_error("Type inconnue pour le tensor : " + tensor_proto.name());
            }else throw std::runtime_error("Aucune donnée disponible pour l'initializer : " + tensor_proto.name());
            return values;
        }

        ValueInfo info_proto_to_info(const onnx::ValueInfoProto & value_info_proto){
            engine::ValueInfo info;
            info.name = value_info_proto.name();
            const auto & shape = value_info_proto.type().tensor_type().shape();
            for(const auto & dim : shape.dim()){
                if(!dim.has_dim_value() || dim.dim_value() <= 0){
                    throw std::runtime_error("Dimension dynamique ou incorrect pour : " + value_info_proto.name());
                }    
                info.dimensions.push_back(static_cast<size_t>(dim.dim_value()));
            }
            return info;
        }
    }

    Graph load_onnx(const std::string & path){
        onnx::ModelProto model;
        
        //1.Ouverture et chargement du fichier
        std::ifstream file(path, std::ios_base::binary);
        if(!file.is_open()) {
            throw std::runtime_error("Impossible d'ouvrir le fichier : " + std::string(path));
        }
        if(!model.ParseFromIstream(&file)){
            throw std::runtime_error("Erreur de parsing ONNX");
        }

        const auto& graph_proto = model.graph();
        engine::Graph graph_engine;

        //2.Parses des initializers
        for(const auto & initializer : graph_proto.initializer()){
            std::vector<size_t> dimensions;
            for (const auto& dim : initializer.dims()) {
                if(dim < 0) throw std::runtime_error("Dimension négative pour l'initializer : " + initializer.name());
                dimensions.push_back(static_cast<size_t>(dim));
            }
            auto [it, inserted] = graph_engine.initializers.try_emplace(initializer.name(),Tensor(dimensions,data_to_vector(initializer)));
            if(!inserted) throw std::runtime_error("Initializer déjà existant : " + initializer.name());
        }

        //3.Parses des inputs et outputs du graphe
        for(const auto & input : graph_proto.input()){
            //certains fichier ONNX peuvent avoir les initialisateurs dans leurs entrées donc on évite de les remettre
            if(graph_engine.initializers.contains(input.name())) continue;
            graph_engine.inputs.push_back(info_proto_to_info(input));
        }

        for(const auto & output : graph_proto.output()){
            graph_engine.outputs.push_back(info_proto_to_info(output));
        }

        //4.Parses des nodes
        for(const auto & node_proto : graph_proto.node()){
            engine::Node node_engine;
            node_engine.name = node_proto.name();
            const std::string & op = node_proto.op_type();
            if(op=="Tanh") node_engine.type = engine::OpType::Tanh;
            else if(op=="Gemm") node_engine.type = engine::OpType::Gemm;
            else throw std::runtime_error("Opérateur inconnu pour le node :" +node_proto.name() + " de type : " + op);
            for(const std::string & input : node_proto.input()) node_engine.inputs.push_back(input); 
            for(const std::string & output : node_proto.output()) node_engine.outputs.push_back(output);
             
            for(const auto & attribute : node_proto.attribute()){
                switch (attribute.type()) {
                case onnx::AttributeProto::FLOAT:
                    node_engine.attributes[attribute.name()] = attribute.f();
                    break;
                case onnx::AttributeProto::INT:
                    node_engine.attributes[attribute.name()] = attribute.i();
                    break;
                default:
                    throw std::runtime_error("Problème d'attributs pour le node : " + node_proto.name() + " et l'attribut : " + attribute.name());
                }
            }

            graph_engine.nodes.push_back(std::move(node_engine));
        }

        return graph_engine;

    }
}