#include "engine/engine.h"
#include <unordered_set>
#include <map>
#include <unordered_map>
#include <queue>
namespace {
    engine::Operator node_to_operator(const engine::Node& node){
        
    }

    std::vector<engine::Node> topological_sort_nodes(const std::vector<engine::Node> &nodes, const std::unordered_set<std::string>& availables){
        //permet de retrouver le noeud qui produit un tenseur
        std::unordered_map<std::string,size_t> producers;
        for(size_t i = 0; i < nodes.size(); i++){
            for(const std::string & output : nodes[i].outputs){
                producers[output] = i;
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

    std::vector<size_t> get_dimensions_outputs(const engine::Operator&  op, const std::vector<std::vector<size_t>>& inputs){

    }
}

namespace engine {
    Engine::Engine(Graph && graph)
    {

    }
}