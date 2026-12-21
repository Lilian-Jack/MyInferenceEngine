#include <catch2/catch_test_macros.hpp>
#include "engine/tensor.h"
#include <numeric>
#include <stdexcept>
TEST_CASE("Tensor dimensions") {

    engine::Tensor tensor({2, 3, 4});

    engine::Tensor tensorVide({});

    REQUIRE(tensor.getSize() == 24);
    REQUIRE(tensorVide.getSize() == 1);
    
}

TEST_CASE("Tensor index access") {

    engine::Tensor tensor({2, 3, 4});
    std::vector<float> v(tensor.getSize());
    std::iota(v.begin(), v.end(), 1);
    tensor.setData(v);
    tensor.setValue({0,0,1},20.0f);
    REQUIRE(tensor.getValue({0,0,1})==20.0f);
    REQUIRE(tensor.getValue({1,0,0})==13.0f);
    REQUIRE(tensor.getValue({0,1,0})==5.0f);
    REQUIRE(tensor.getValue({1,2,3})==24.0f);
    REQUIRE_THROWS(tensor.getValue({1}));
    REQUIRE_THROWS(engine::Tensor({2,2},{1,2,3}));
    REQUIRE_THROWS_AS(tensor.getValue({2,0,0}),std::out_of_range);
}