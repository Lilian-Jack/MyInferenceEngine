#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "engine/onnx_loader.h"
#include "engine/graph.h"
#include "engine/tensor.h"
#include <numeric>
#include <vector>
#include <map>
#include <stdexcept>
#include <filesystem>

TEST_CASE("Loading lunar lander"){
    const std::filesystem::path model_path = std::filesystem::path(MODELS_DIR) / "ppo_lunar_lander.onnx";
    REQUIRE_THROWS(engine::load_onnx("blabla"));
    REQUIRE_NOTHROW(engine::load_onnx(model_path.string()));

    engine::Graph graphe_test(engine::load_onnx(model_path.string()));

    REQUIRE(graphe_test.nodes.size() == 5);
    REQUIRE(graphe_test.nodes.at(0).type==engine::OpType::Gemm);
    REQUIRE(graphe_test.nodes.at(0).attributes.contains("beta"));
    REQUIRE(graphe_test.nodes.at(0).attributes.at("beta")== engine::AttributeValue{1.0f});
    REQUIRE(graphe_test.nodes.at(0).attributes.contains("transB"));
    REQUIRE(graphe_test.nodes.at(0).attributes.at("transB") == engine::AttributeValue{1});
    REQUIRE(graphe_test.inputs.at(0).dimensions == std::vector<std::size_t>{1, 8});
    REQUIRE(graphe_test.outputs.at(0).dimensions == std::vector<std::size_t>{1,4});
    REQUIRE(graphe_test.initializers.size() == 6);
    REQUIRE(graphe_test.initializers.contains("policy.mlp_extractor.policy_net.0.weight"));
    const auto & init_test = graphe_test.initializers.at("policy.mlp_extractor.policy_net.0.weight");
    REQUIRE(init_test.shape() == std::vector<std::size_t>{64,8});
    REQUIRE(init_test.data()[0] == Catch::Approx(-0.15526f).margin(0.0001f));
    REQUIRE(init_test.data()[1] == Catch::Approx(0.09776f).margin(0.0001f));
    REQUIRE(init_test.data()[2] == Catch::Approx(0.00364f).margin(0.0001f));
}