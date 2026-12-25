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

TEST_CASE("Test première observation réelle"){
    const std::filesystem::path model_path = std::filesystem::path(MODELS_DIR) / "ppo_lunar_lander.onnx";
    engine::Graph graphe_test(engine::load_onnx(model_path.string()));

    engine::Engine engine_test(std::move(graphe_test));

    std::vector<float> obs{-0.0025891303084790707f, 1.4086090326309204f, -0.2622573971748352f, -0.10271677374839783f, 0.0030068547930568457f, 0.059405189007520676f, 0.0f, 0.0f};
    engine::Tensor input({1,8},obs); 

    REQUIRE_NOTHROW(engine_test.run(input));
    engine::Tensor output = engine_test.run(input);

    REQUIRE(output.data()[0]==Catch::Approx(2.0539625f).margin(0.00001f));
    REQUIRE(output.data()[1]==Catch::Approx(-2.2405102f).margin(0.00001f));
    REQUIRE(output.data()[2]==Catch::Approx(-5.3979445f).margin(0.00001f));
    REQUIRE(output.data()[3]==Catch::Approx(5.6736746f).margin(0.00001f));
}