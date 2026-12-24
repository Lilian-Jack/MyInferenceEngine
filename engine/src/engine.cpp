#include "engine/engine.h"
#include <unordered_set>
#include <map>
#include <unordered_map>
#include <queue>
#include <cstdint>
#include <cassert>
#include <algorithm>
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
            if(inputs[0].size() != 2 || inputs[1].size() != 2) throw std::runtime_error("Gemm attend deux matrices 2D");
            
            size_t rows_a = ptr->transA ? inputs[0][1] : inputs[0][0];
            size_t cols_a = ptr->transA ? inputs[0][0] : inputs[0][1];

            size_t rows_b = ptr->transB ? inputs[1][1] : inputs[1][0];
            size_t cols_b = ptr->transB ? inputs[1][0] : inputs[1][1];

            size_t M = rows_a;
            size_t N = cols_b;
            if(rows_b=!cols_a) throw std::runtime_error("Valeur de K incohérente pour la matrice A et B");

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
        //1.Allocation puis ajouts des initializers dans library (création du set de noms available pour le tri)
        //2.Allocation des différents tensors avec vérification des dimensions
        //3.Tri topologique

        //4.Pour chaque node
        //4.1 Création d'un node engine 
        //4.2 calcul de l'operator
        //4.3 Ajout des tensors alloué

        //5.Création d'un std::map producer et consommer pour connaitre les inputs et outputs et vérifier que les sorties sont bien produites
    }
}