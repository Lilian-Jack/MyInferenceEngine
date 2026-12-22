#pragma once
#include <vector>
#include <cstddef>
#include <stdexcept>

namespace engine {
    class Tensor {
    public:
        explicit Tensor(std::vector<size_t> dimensions, std::vector<float> data);
        explicit Tensor(std::vector<size_t> dimensions);
        

        size_t getSize() const {return _data.size();}

        //float * plutot que std::vector<float>& pour éviter de donner trop de pouvoir, empêche un data().resize(10)
        float* data() noexcept {return _data.data();}
        const float* data() const noexcept {return _data.data();}

        const std::vector<size_t>& shape() const noexcept{return _shape;}

        void setValue(const std::vector<size_t> &indices, float value);
        void fill(float value);
        void setData(std::vector<float> data);

        
        const float& getValue(const std::vector<size_t>& indices) const;

    private:
        void calculStrides();
        size_t calculIndex(const std::vector<size_t>& indices) const;

        std::vector<float> _data;
        std::vector<size_t> _shape;
        std::vector<size_t> _strides;
    };  
}
