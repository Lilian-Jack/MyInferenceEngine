#include "proto/onnx.pb.h"
#include <iostream>
#include <fstream>
#include <string>
#include <cstring>
#include <vector>
int main(int argc, char* argv[]){
    onnx::ModelProto model;
    if(argc!=2){
        std::cerr << "Nombre d'argument incorrect\n";
        return 1;
    }
    std::ifstream file(argv[1], std::ios_base::binary);

    if(!file.is_open()) {
        std::cerr << "Impossible d'ouvrir le fichier : " + std::string(argv[1]);
        return 1;
    }
    if(!model.ParseFromIstream(&file)){
        std::cerr << "Erreur de parsing ONNX\n";
        return 1;
    }

    const auto& graph = model.graph();
    
    std::cout << "Nombre de noeuds : " << graph.node_size() << "\n";
    int n = 1;
    for(const auto& node : graph.node()){
        std::cout << "Node " + std::to_string(n) + " : " + node.name()  + "\n";
        std::cout << "  Type node : " + node.op_type() + "\n";
        std::cout << "  Input name : \n";
        for(const auto & input : node.input()) std::cout << "      " + input + "\n";
        std::cout << "  Output name : \n";
        for(const auto & output : node.output()) std::cout << "      " + output + "\n";
        
        std::cout << "  Attributes : \n";
        for(const auto & attribute : node.attribute()){
            std::cout << "      " + attribute.name() + " " + onnx::AttributeProto_AttributeType_Name(attribute.type()) + " ";
            switch (attribute.type()) {
                case onnx::AttributeProto::FLOAT:
                    std::cout << attribute.f();
                    break;
                case onnx::AttributeProto::INT:
                    std::cout << attribute.i();
                    break;
                case onnx::AttributeProto::STRING:
                    std::cout << attribute.s();
                    break;
                case onnx::AttributeProto::FLOATS:
                    for (float value : attribute.floats()) {
                        std::cout << value << " ";
                    }
                    break;
                case onnx::AttributeProto::INTS:
                    for (int64_t value : attribute.ints()) {
                        std::cout << value << " ";
                    }
                    break;
                case onnx::AttributeProto::STRINGS:
                    for (const auto& value : attribute.strings()) {
                        std::cout << value << " ";
                    }
                    break;
                case onnx::AttributeProto::TENSOR:
                    std::cout << "[TensorProto]";
                    break;
                case onnx::AttributeProto::GRAPH:
                    std::cout << "[GraphProto]";
                    break;
                default:
                    std::cout << "[Type non supporté]";
                    break;
            }
            std::cout << '\n';
        }
        n++;
    }
    std::cout << "Initializer : \n";
        for(const auto & initializer : graph.initializer()){
            std::cout << "  Nom : " << initializer.name() << '\n';
            std::cout << "      Dimensions : ";
            for (const auto& dim : initializer.dims()) {
                std::cout <<  dim << " ";
            }
            std::cout << '\n';
            std::cout << "      Data type : " << onnx::TensorProto_DataType_Name(initializer.data_type()) << '\n';

            std::cout << "      raw_data size : "
                    << initializer.raw_data().size()
                    << " octets\n";

            std::cout << "      float_data size : "
                    << initializer.float_data_size()
                    << " valeurs\n";

            if (!initializer.raw_data().empty()) {
                std::cout << "      Stockage utilisé : raw_data\n";
                const std::string& raw = initializer.raw_data();
                if(initializer.data_type()==onnx::TensorProto::FLOAT){
                    std::vector<float> values(raw.size()/sizeof(float));

                    std::memcpy(values.data(),raw.data(),raw.size());

                    std::cout << "Trois premières valeurs : " + std::to_string(values[0]) +"," + std::to_string(values[1]) + "," + std::to_string(values[2]) + "\n";
                }
            }
            else if (initializer.float_data_size() > 0) {
                std::cout << "      Stockage utilisé : float_data\n";
                if(initializer.data_type()==onnx::TensorProto::FLOAT){
                    std::vector<float> values;
                    values.assign(initializer.float_data().begin(), initializer.float_data().end());

                    std::cout << "Trois premières valeurs : " + std::to_string(values[0]) +"," + std::to_string(values[1]) + "," + std::to_string(values[2]) + "\n";
                }
            }
            else {
                std::cout << "      Aucune donnée trouvée dans raw_data ou float_data\n";
            }
        }
}

