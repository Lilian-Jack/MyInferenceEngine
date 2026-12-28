#include "engine/kernels.h"
#include <algorithm>
#include <vector>
#include <iterator>
#include <cassert>
#include <cmath>
#include <span>

namespace engine::kernels {
    void tanh(const Tensor & input, Tensor & output){
        assert(input.shape()==output.shape());
        //span permet d'avoir une vue globale sur la séquence de float
        std::span<const float> values(input.data(),input.getSize());
        std::span<float> results(output.data(), output.getSize());
        
        for(size_t i = 0; i<input.getSize(); i++){
            results[i] = std::tanh(values[i]);
        }
    }


    void gemm(const GemmInput & input , Tensor & output, const GemmAttributes & attributes){
        assert(
            input.A.shape().size() == 2 &&
            input.B.shape().size() == 2 &&
            (input.C == nullptr || input.C->shape().size() <= 2) &&
            output.shape().size() == 2
        );
        
        size_t a_rows, a_cols;
        size_t b_rows, b_cols;
        if(!attributes.transA){
            a_rows = input.A.shape()[0];
            a_cols = input.A.shape()[1];
        }
        else {
            a_rows = input.A.shape()[1];
            a_cols = input.A.shape()[0];
        }
        if(!attributes.transB){
            b_rows = input.B.shape()[0];
            b_cols = input.B.shape()[1];
        }
        else {
            b_rows = input.B.shape()[1];
            b_cols = input.B.shape()[0];
        }

        size_t M = a_rows;
        size_t K = a_cols;
        size_t N = b_cols;
        if(b_rows != K){
            throw std::runtime_error("Dimensions incompatibles pour GEMM");
        }
        assert(output.shape()[0] == M && output.shape()[1] == N);
        float somme,a,b;
        for(size_t i = 0; i < M; i++){
            for(size_t j = 0; j < N; j++){
                somme = 0;
                for(size_t z = 0; z < K; z++){
                    a = (attributes.transA) ? input.A.data()[z * input.A.shape()[1] + i] : input.A.data()[i * input.A.shape()[1] + z];
                    b = (attributes.transB) ? input.B.data()[j * input.B.shape()[1] + z] : input.B.data()[z * input.B.shape()[1] + j];
                    somme+= a * b;
                }
                somme *= attributes.alpha;
                if(input.C !=nullptr){
                    float c_value = 0.0f;
                    const auto & shape = input.C->shape();
                    if(shape==output.shape()){
                        c_value = input.C->data()[i * N + j];                        
                    }
                    else if(shape==std::vector<size_t>{1,N} || shape==std::vector<size_t>{N}){
                        c_value = input.C->data()[j];
                    }
                    else if(shape==std::vector<size_t>{M,1}){
                        c_value = input.C->data()[i];
                    }
                    else if(shape==std::vector<size_t>{1,1} || shape==std::vector<size_t>{1} || shape==std::vector<size_t>{}){
                        c_value = input.C->data()[0];
                    }
                    else {
                        throw std::invalid_argument("Dimension invalide pour le broadcasting de C");
                    }
                    somme += c_value*attributes.beta;
                } 
                output.data()[i * N + j] = somme;
            }
        }
    }
}