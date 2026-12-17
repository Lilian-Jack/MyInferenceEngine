#pragma once
#include <vector>
#include <cstddef>

class Tensor {
    public:
        explicit Tensor(std::vector<float> data, std::vector<size_t> dimensions);
        explicit Tensor(std::vector<size_t> dimensions);
        

        size_t getSize() const {return _data.size();}

        float* data() noexcept{return _data.data();}

        size_t* shape() noexcept{return _shape.data();}

        float getIndex(const std::vector<size_t> &indices);

    private:
        void calculStrides();

        std::vector<float> _data;
        std::vector<size_t> _shape;
        std::vector<size_t> _strides;
};  