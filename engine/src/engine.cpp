#include "engine/engine.h"
#include <unordered_set>
#include <map>
#include <unordered_map>
#include <queue>
#include <cstdint>
#include <cassert>
#include <iterator>
#include <vector>
#include <iostream>
#include <format>
#include <algorithm>
#include <string>
namespace {
    engine::Operator node_to_operator(const engine::Node& node){
        switch(node.type){
        case engine::OpType::Gemm:{
            engine::kernels::GemmAttributes op{};
            if(auto it = node.attributes.find("alpha"); it != node.attributes.end()){
                if(const float* ptr = std::get_if<float>(&it->second)) op.alpha = *ptr;
                else throw std::runtime_error("Type incohérent dans node_to_operator");
            }
            if(auto it = node.attributes.find("beta"); it!=node.attributes.end()){
                if(const float * ptr = std::get_if<float>(&it->second)) op.beta = *ptr;
                else throw std::runtime_error("Type incohérent dans node_to_operator");
            }
            if(auto it = node.attributes.find("transA"); it!=node.attributes.end()){
                if(const std::int64_t * ptr = std::get_if<std::int64_t>(&it->second)) op.transA = *ptr;
                else throw std::runtime_error("Type incohérent dans node_to_operator");
            }
            if(auto it = node.attributes.find("transB"); it!=node.attributes.end()){
                if(const std::int64_t * ptr = std::get_if<std::int64_t>(&it->second)) op.transB = *ptr;
                else throw std::runtime_error("Type incohérent dans node_to_operator");
            }
            return op;
        }
        case engine::OpType::Tanh:{
            return engine::kernels::TanhAttributes{};
        }
        default:
            throw std::runtime_error("Opérateur non supporté par le moteur au niveau de node_to_operator !");
        }
    }

    std::vector<engine::Node> topological_sort_nodes(const std::vector<engine::Node> &nodes, const std::unordered_set<std::string>& availables){
        //permet de retrouver le noeud qui produit un tenseur
        std::unordered_map<std::string,size_t> producers;
        for(size_t i = 0; i < nodes.size(); i++){
            for(const std::string & output : nodes[i].outputs){
                if(availables.contains(output)) throw std::runtime_error("Un noeuds ne peut pas produires un tensor déjà disponible !");
                auto [it, inserted] = producers.try_emplace(output,i);
                if(!inserted)  throw std::runtime_error("Deux noeuds partagents le même output : " + output);
            }
        }
        //nombres de dépendances restantes pour chaque noeuds
        std::vector<size_t> nb_dependancies(nodes.size(), 0);
        
        //sucesseurs pour chaque noeud
        std::vector<std::unordered_set<size_t>> successeurs(nodes.size());

        //construction du graph des dépendances
        for(size_t i = 0; i < nodes.size(); i++){
            
            for(const std::string & input : nodes[i].inputs){
                if(input.empty() || availables.contains(input)) continue;

                auto it = producers.find(input);

                if (it == producers.end()) {
                    throw std::runtime_error("Producteur introuvable pour le tenseur : " + input);
                }
                //on insére le noeud dans la liste des successeurs du noeud qui produit son input. Si c'est la première insertion on ajoute +1 au nombre de dépendances
                if(successeurs[it->second].insert(i).second) nb_dependancies[i]++;
            }
        }

        std::vector<engine::Node> sorted_nodes;
        std::queue<size_t> queue;

        //on ajoute les noeuds sans dépendances
        for(size_t i = 0; i < nodes.size(); i++){
            if(nb_dependancies[i]==0) queue.push(i);
        }

        //algorithme de Kahn (O(nb_sommets + nb_arretes))
        while(!queue.empty()){
            size_t node_zero = queue.front();
            queue.pop();
            sorted_nodes.push_back(nodes[node_zero]);
            for(const auto & succeseur : successeurs[node_zero]){
                nb_dependancies[succeseur]--;
                if(nb_dependancies[succeseur]==0) queue.push(succeseur) ;
            }

        }
        if(sorted_nodes.size()!=nodes.size()) throw std::runtime_error("Tri topologique incorrect, présence d'un cycle");
        return sorted_nodes;
    }

    std::vector<std::vector<size_t>> get_dimensions_outputs(const engine::Operator&  op, const std::vector<std::vector<size_t>>& inputs){
        std::vector<std::vector<size_t>> dimensions;
        if(const auto* ptr = std::get_if<engine::kernels::GemmAttributes>(&op)){
            if(inputs.size()<2 || inputs.size()>3) throw std::runtime_error("Nombre d'inputs incorrect pour l'opérateur gemm dans get_dimensions_outputs");
            if(inputs[0].size() != 2 || inputs[1].size() != 2) throw std::runtime_error(std::format(
                                                                    "Gemm attend deux matrices 2D : dims=({}, {}) | input0=[{}]",
                                                                    inputs[0].size(), inputs[1].size(),
                                                                    [&] { std::string s; for (auto x : inputs[0]) s += std::to_string(x) + " "; return s; }()
                                                                ));

            size_t rows_a = ptr->transA ? inputs[0][1] : inputs[0][0];
            size_t cols_a = ptr->transA ? inputs[0][0] : inputs[0][1];

            size_t rows_b = ptr->transB ? inputs[1][1] : inputs[1][0];
            size_t cols_b = ptr->transB ? inputs[1][0] : inputs[1][1];

            size_t M = rows_a;
            size_t N = cols_b;
            if(rows_b!=cols_a) throw std::runtime_error("Valeur de K incohérente pour la matrice A et B");

            if(inputs.size()==3 && 
                    !(inputs[2]==std::vector<size_t>{1,N} ||
                     inputs[2]==std::vector<size_t>{M,N} ||
                     inputs[2]==std::vector<size_t>{M,1} ||
                     inputs[2]==std::vector<size_t>{N} ||
                     inputs[2]==std::vector<size_t>{1} ||
                     inputs[2]==std::vector<size_t>{1,1} ||
                     inputs[2]==std::vector<size_t>{}))  throw std::runtime_error("Dimensions incohérentes pour la matrice C d'un noeud Gemm");
            dimensions.push_back({M,N});
        }
        else if(std::holds_alternative<engine::kernels::TanhAttributes>(op)){
            if(inputs.size()!=1) throw std::runtime_error("Nombres d'inputs incohérent pour l'opérateur tanh dans get_dimensions_outputs");
            dimensions.push_back(inputs[0]);
        }else throw std::runtime_error("Opérateur non supporté par le moteur au niveau de get_dimensions_outputs!");
        return dimensions;
    }
}

namespace engine {
    Engine::Engine(Graph && graph)
    {
        //1. Déplacement des initialisateurs dans _library et ajout dans availables (set pour faire le tri topologique)
        std::unordered_set<std::string> availables;

        for(auto & initializer : graph.initializers){
            availables.insert(initializer.first);
            _library.insert(std::move(initializer));
        }

        //2. Allocation des entrées du graph et ajout dans _library, availables et _inputs
        for(const auto& input : graph.inputs){
            auto [it, inserted]= _library.try_emplace(input.name,Tensor(input.dimensions));
            if(inserted){
                availables.insert(it->first);
                _inputs.push_back(&it->second);
            }else throw std::runtime_error("Inputs présent en double avec l'input : " + it->first);
        }

        //3. Tri topologique des noeuds du graphe
        std::vector<engine::Node> sorted_nodes = topological_sort_nodes(graph.nodes,availables);

        //4. Itération sur chaque noeud triée et création des noeuds de l'engine
        for(const auto & node : sorted_nodes){
            try{
                NodeEngine node_engine;
                //4.1 Création de l'opérateur
                node_engine.op = node_to_operator(node);

                //4.2 Récupération des dimensions des entrées pour déterminer la dimension des outputs et ajout des les inputs du node engine l'adresse des inputs
                std::vector<std::vector<size_t>> dimensions_inputs;
                for(const auto & name_input : node.inputs) {
                    //on ignore les entrées optionnelles non utilisés (comme la matrice C d'un gemm)
                    if(name_input.empty()) continue;
                    Tensor * t = &_library.at(name_input);
                    if(t->shape().size()==0) throw std::runtime_error("Tensor de dimensions 0 pour : " + name_input);
                    dimensions_inputs.push_back(t->shape());
                    node_engine.inputs.push_back(t);
                }

                //4.3 Calcul des dimensions des outputs
                std::vector<std::vector<size_t>> dimensions_outputs = get_dimensions_outputs(node_engine.op,dimensions_inputs);

                if(dimensions_outputs.size()!=node.outputs.size()) throw std::runtime_error("Les dimensions des outputs ne correspondent pas au nombre d'ouputs");

                //4.4 Allocation des sorties dans library et ajouts des outputs dans les outputs du node engine
                for(size_t i = 0; i<node.outputs.size(); i++){
                    auto [it, inserted] = _library.try_emplace(node.outputs[i],Tensor(dimensions_outputs[i]));
                    if(inserted) node_engine.outputs.push_back(&it->second);
                    else throw std::runtime_error("Output présent en double sur l'ouput : " + it->first);
                }

                //4.5 ajout du node engine final à _nodes
                _nodes.push_back(std::move(node_engine));
            }catch(const std::exception & e){
                throw std::runtime_error("Erreur le node " + node.name + " : " + e.what());
            }
        }

        //5 Vérification des dimensions des outputs finaux 
        for(const auto & output : graph.outputs){
            if(auto it = _library.find(output.name); it!=_library.end()){
                if(it->second.shape()==output.dimensions) _outputs.push_back(&it->second);
                else throw std::runtime_error("Un des output finaux n'a pas les mêmes dimensions que celui du graph : " + output.name); 
            }else throw std::runtime_error("Output finaux non présent dans _library : " + output.name);
        }
    }

    const Tensor& Engine::run(const Tensor& observations){
        //1. Vérification des dimensions de l'observations
        if(observations.shape()!=_inputs[0]->shape()) throw std::runtime_error("Dimensions incohérentes pour le premier input.");
        std::copy(observations.data(),observations.data() + observations.getSize(),_inputs[0]->data());

        //2.Execution dans l'ordre topologique de chaque noeud du graph
        for(const auto& node : _nodes){
            if(const auto* ptr = std::get_if<engine::kernels::GemmAttributes>(&node.op)){
                engine::kernels::GemmInput input{
                    .A = *node.inputs[0],
                    .B = *node.inputs[1],
                    .C = node.inputs.size()==3 ? node.inputs[2] : nullptr 
                };
                engine::kernels::gemm(input,*node.outputs[0],*ptr);
            }
            else if(std::get_if<engine::kernels::TanhAttributes>(&node.op)){
                engine::kernels::tanh(*node.inputs[0],*node.outputs[0]);
            }else throw std::runtime_error("Opérateur inconnu rencontré pendant l'inférence !");
        }

        //3. renvoit de l'ouput final
        return *_outputs[0];

    }

    std::vector<std::vector<size_t>>  Engine::get_input_shape() const {
        std::vector<std::vector<size_t>> input_shape;
        for(auto input : _inputs){
            input_shape.push_back(input->shape());
        }
        return input_shape;
    }
}