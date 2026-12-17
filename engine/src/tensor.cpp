#include "tensor.h"

Tensor::Tensor(std::vector<size_t> dimensions)
    :_shape(std::move(dimensions)){
    size_t size = 1;
    for(auto dim : _shape) size *= dim;
    _data.resize(size);
    calculStrides();
}

Tensor::Tensor(std::vector<float> data, std::vector<size_t> dimensions)
    :_data(std::move(data)), _shape(std::move(dimensions)){
    calculStrides();
}

float Tensor::getIndex(const std::vector<size_t> &indices){
    size_t index = 0;

    for(size_t i = 0; i<indices.size(); i++){
        index+= indices[i] *_strides[i];
    }

    return _data[index];
}

void Tensor::calculStrides(){
    _strides.resize(_shape.size());

    size_t size = 1;

    for(size_t i = _strides.size(); i-- > 0;)
    {
        _strides[i] = size;
        size *= _shape[i];
    }
}