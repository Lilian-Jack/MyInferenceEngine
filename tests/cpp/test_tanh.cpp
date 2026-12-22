#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "engine/tensor.h"
#include "engine/kernels.h"
TEST_CASE("Tanh operator"){
    std::vector<float> values = {1.0f,2.0f,-3.0f,-100.0f,100.0f,0.0f};
    std::vector<size_t> dims = {2,3};
    engine::Tensor input(dims,values);
    engine::Tensor output(dims);

    engine::kernels::tanh(input,output);

    REQUIRE(output.getValue({0,0})== Catch::Approx(0.76159f).margin(0.0001f));
    REQUIRE(output.getValue({0,1})== Catch::Approx(0.96402f).margin(0.0001f));
    REQUIRE(output.getValue({0,2})== Catch::Approx(-0.99505f).margin(0.0001f));
    REQUIRE(output.getValue({1,0})== Catch::Approx(-1.0f).margin(0.0001f));
    REQUIRE(output.getValue({1,1})== Catch::Approx(1.0f).margin(0.0001f));
    REQUIRE(output.getValue({1,2})== Catch::Approx(0.0f).margin(0.0001f));
    
}