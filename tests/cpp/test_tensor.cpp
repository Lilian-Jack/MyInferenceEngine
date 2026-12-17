#include <catch2/catch_test_macros.hpp>
#include "tensor.h"

TEST_CASE("Tensor dimensions") {

    Tensor tensor({2, 3, 4});

    REQUIRE(tensor.getSize() == 24);
}

TEST_CASE("Tensor index access") {

    Tensor tensor({2, 3, 4});

    tensor.data()[0] = 42.0f;

    REQUIRE(tensor.getIndex({0, 0, 0}) == 42.0f);
}