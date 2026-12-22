#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "engine/kernels.h"
#include "engine/tensor.h"

TEST_CASE("Gemm carre"){
    engine::Tensor A({2,2},{1,2,3,4});
    engine::Tensor B({2,2},{1,3,2,4});
    engine::Tensor Y({2,2});

    engine::kernels::GemmInput input{A,B};
    engine::kernels::GemmAttributes attributes;

    engine::kernels::gemm(input,Y,attributes);

    REQUIRE(Y.getValue({0,0})== Catch::Approx(5.0f));
    REQUIRE(Y.getValue({0,1})== Catch::Approx(11.0f));
    REQUIRE(Y.getValue({1,0})== Catch::Approx(11.0f));
    REQUIRE(Y.getValue({1,1})== Catch::Approx(25.0f));
}
TEST_CASE("Gemm rectangulaire"){
    engine::Tensor A({2,3},{1,2,3,4,5,6});
    engine::Tensor B({3,2},{1,4,2,5,3,6});
    engine::Tensor Y({2,2});

    engine::kernels::GemmInput input{A,B};
    engine::kernels::GemmAttributes attributes;

    engine::kernels::gemm(input,Y,attributes);

    REQUIRE(Y.getValue({0,0})== Catch::Approx(14.0f));
    REQUIRE(Y.getValue({0,1})== Catch::Approx(32.0f));
    REQUIRE(Y.getValue({1,0})== Catch::Approx(32.0f));
    REQUIRE(Y.getValue({1,1})== Catch::Approx(77.0f));
}

TEST_CASE("Gemm transB"){
    engine::Tensor A({2,3},{1,2,3,4,5,6});
    engine::Tensor B({2,3},{1,2,3,4,5,6});
    engine::Tensor Y({2,2});

    engine::kernels::GemmInput input{A,B};
    engine::kernels::GemmAttributes attributes;
    attributes.transB = true;
    engine::kernels::gemm(input,Y,attributes);

    REQUIRE(Y.getValue({0,0})== Catch::Approx(14.0f));
    REQUIRE(Y.getValue({0,1})== Catch::Approx(32.0f));
    REQUIRE(Y.getValue({1,0})== Catch::Approx(32.0f));
    REQUIRE(Y.getValue({1,1})== Catch::Approx(77.0f));
}

TEST_CASE("Gemm bias C"){
    engine::Tensor A({2,3},{1,2,3,4,5,6});
    engine::Tensor B({3,2},{1,4,2,5,3,6});
    engine::Tensor C({2},{10,20});
    engine::Tensor Y({2,2});

    engine::kernels::GemmInput input{A,B,&C};
    engine::kernels::GemmAttributes attributes;
    engine::kernels::gemm(input,Y,attributes);

    REQUIRE(Y.getValue({0,0})== Catch::Approx(24.0f));
    REQUIRE(Y.getValue({0,1})== Catch::Approx(52.0f));
    REQUIRE(Y.getValue({1,0})== Catch::Approx(42.0f));
    REQUIRE(Y.getValue({1,1})== Catch::Approx(97.0f));
}

TEST_CASE("Gemm alpha = 2"){
    engine::Tensor A({2,3},{1,2,3,4,5,6});
    engine::Tensor B({3,2},{1,4,2,5,3,6});
    engine::Tensor Y({2,2});

    engine::kernels::GemmInput input{A,B};
    engine::kernels::GemmAttributes attributes;
    attributes.alpha=2;

    engine::kernels::gemm(input,Y,attributes);

    REQUIRE(Y.getValue({0,0})== Catch::Approx(28.0f));
    REQUIRE(Y.getValue({0,1})== Catch::Approx(64.0f));
    REQUIRE(Y.getValue({1,0})== Catch::Approx(64.0f));
    REQUIRE(Y.getValue({1,1})== Catch::Approx(154.0f));
}

TEST_CASE("Gemm beta = 0.5"){
    engine::Tensor A({2,3},{1,2,3,4,5,6});
    engine::Tensor B({3,2},{1,4,2,5,3,6});
    engine::Tensor C({2},{10,20});
    engine::Tensor Y({2,2});

    engine::kernels::GemmInput input{A,B,&C};
    engine::kernels::GemmAttributes attributes;
    attributes.beta = 0.5;
    engine::kernels::gemm(input,Y,attributes);

    REQUIRE(Y.getValue({0,0})== Catch::Approx(19.0f));
    REQUIRE(Y.getValue({0,1})== Catch::Approx(42.0f));
    REQUIRE(Y.getValue({1,0})== Catch::Approx(37.0f));
    REQUIRE(Y.getValue({1,1})== Catch::Approx(87.0f));
}

TEST_CASE("Trans B non rectangulaire"){
    engine::Tensor A({1,3},{1,2,3});
    engine::Tensor B({2,3},{1,2,3,4,5,6});

    engine::Tensor Y({1,2});

    engine::kernels::GemmInput input{A,B};
    engine::kernels::GemmAttributes attributes;
    attributes.transB = true;
    engine::kernels::gemm(input,Y,attributes);

    REQUIRE(Y.getValue({0,0})== Catch::Approx(14.0f));
    REQUIRE(Y.getValue({0,1})== Catch::Approx(32.0f));
}