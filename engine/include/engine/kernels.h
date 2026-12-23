#pragma once
#include "engine/tensor.h"

namespace engine::kernels {
    struct GemmAttributes {
        float alpha = 1.0f;
        float beta = 1.0f; 
        bool transA = false;
        bool transB = false;
    };

    struct TanhAttributes {
        //vide la structure permet simplement de reconnaitre un noeud Tanh dans le moteur
    };

    struct GemmInput {
        const Tensor & A;
        const Tensor & B;
        //C est optionnelle
        const Tensor * C = nullptr;
    };

    void tanh(const Tensor & input, Tensor & output);
    void gemm(const GemmInput & input , Tensor & output, const GemmAttributes & attributes);
}