#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "engine/engine.h"
#include "engine/tensor.h"
#include "engine/onnx_loader.h"
#include <numeric>
#include <vector>
#include <map>
#include <stdexcept>
#include <filesystem>
#include <algorithm>
#include <iterator>
#include <fstream>
#include <iostream>
#include <cmath>

TEST_CASE("Test première observation réelle, lunarlander"){
    const std::filesystem::path model_path = std::filesystem::path(MODELS_DIR) / "ppo_lunar_lander.onnx";
    engine::Graph graphe_test(engine::load_onnx(model_path.string()));

    engine::Engine engine_test(std::move(graphe_test));

    std::vector<float> obs{-0.0025891303084790707f, 1.4086090326309204f, -0.2622573971748352f, -0.10271677374839783f, 0.0030068547930568457f, 0.059405189007520676f, 0.0f, 0.0f};
    engine::Tensor input({1,8},obs); 

    REQUIRE_NOTHROW(engine_test.run(input));
    const engine::Tensor& output = engine_test.run(input);

    REQUIRE(output.data()[0]==Catch::Approx(2.0539625f).margin(0.00001f));
    REQUIRE(output.data()[1]==Catch::Approx(-2.2405102f).margin(0.00001f));
    REQUIRE(output.data()[2]==Catch::Approx(-5.3979445f).margin(0.00001f));
    REQUIRE(output.data()[3]==Catch::Approx(5.6736746f).margin(0.00001f));

    auto it = std::max_element(output.data(), output.data() + output.getSize());

    size_t argmax = std::distance(output.data(), it);
    REQUIRE(argmax==3);
}

TEST_CASE("Test pour 1240 observations, comparaison avec les outputs de onnxruntime sur lunarlander"){
    //création de l'engine
    const std::filesystem::path model_path = std::filesystem::path(MODELS_DIR) / "ppo_lunar_lander.onnx";
    engine::Graph graphe_test(engine::load_onnx(model_path.string()));

    engine::Engine engine_test(std::move(graphe_test));

    //chargement du dataset
    const std::filesystem::path dataset_path = std::filesystem::path(MODELS_DIR) / "resultatOnnxruntimeLunarLander";
    std::ifstream file(dataset_path.string(), std::ios::binary);
    uint32_t n;

    if(!file.is_open()){
        throw std::runtime_error("Impossible d'ouvrir le dataset");
    }

    file.read(reinterpret_cast<char*>(&n), sizeof(n));

    if(!file){
        throw std::runtime_error("Erreur lecture header");
    }

    std::vector<float> observations(n * 8);
    std::vector<float> outputs(n * 4);

    file.read(
        reinterpret_cast<char*>(observations.data()),
        observations.size() * sizeof(float)
    );

    file.read(
        reinterpret_cast<char*>(outputs.data()),
        outputs.size() * sizeof(float)
    );

    if (!file) {
        throw std::runtime_error("Erreur lecture dataset");
    }
    std::cout << "Nombre d'obsevations : " + std::to_string(n) << std::endl;
    float max_difference = 0.0f;
    float difference = 0;
    for(size_t i=0; i<n;i++){
        //std::cout << "Obsevations : " + std::to_string(i) << std::endl;
        //on prend les 8 valeurs de l'observation i
        std::vector obs(observations.begin() + i * 8, observations.begin() + (i+1) * 8);
        engine::Tensor input({1,8},obs); 

        std::vector output(outputs.begin() + i * 4, outputs.begin() + (i+1) * 4);
        engine::Tensor output_onnxruntime({1,4},output); 
        const engine::Tensor& output_myengine = engine_test.run(input);
        
        for(size_t j = 0; j<output_onnxruntime.getSize(); j++){
            REQUIRE(output_onnxruntime.data()[j]==Catch::Approx(output_myengine.data()[j]).margin(0.00001f));
            difference = std::abs(output_onnxruntime.data()[j] - output_myengine.data()[j]);
            if(max_difference<difference)max_difference = difference;
        }

        //vérification de l'accord sur le choix à prendre
        auto it_engine = std::max_element(output_myengine.data(), output_myengine.data() + output_myengine.getSize());
        size_t argmax_myengine = std::distance(output_myengine.data(), it_engine);

        auto it_runtime = std::max_element(output_onnxruntime.data(), output_onnxruntime.data() + output_onnxruntime.getSize());
        size_t argmax_onnxruntime = std::distance(output_onnxruntime.data(), it_runtime);

        REQUIRE(argmax_myengine==argmax_onnxruntime);
    }
    std::cout << "Ecart maximal entre deux valeurs d'outpus : " << max_difference << std::endl; 

}