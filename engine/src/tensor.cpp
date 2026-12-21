#include "engine/tensor.h"
#include <algorithm>
#include <utility>
namespace engine {
    Tensor::Tensor(std::vector<size_t> dimensions)
        :_shape(std::move(dimensions)){
        //pour un tenseur à zéro dimension la taille est donc de 1 
        size_t size = 1;
        for(auto dim : _shape) size *= dim;
        _data.resize(size);
        calculStrides();
    }

    Tensor::Tensor(std::vector<size_t> dimensions, std::vector<float> data)
        :_shape(std::move(dimensions)){
        size_t size = 1;
        for(auto dim : _shape) size *= dim;
        if(size!=data.size()) throw std::invalid_argument("Les dimensions du tenseur ne correspondent pas aux dimensions des datas fournies.");
        _data = std::move(data);
        calculStrides();
    }

    void Tensor::setValue(const std::vector<size_t> &indices, float value){
        _data[calculIndex(indices)]=value;
    }

    void Tensor::fill(float value){
        std::fill(_data.begin(),_data.end(),value);
    }

    void Tensor::setData(std::vector<float> data){
        if(data.size()!=_data.size()) throw std::invalid_argument("Le vecteur ne correspond pas aux dimensions du tenseur");
        _data = std::move(data);
    }

    const float& Tensor::getValue(const std::vector<size_t>& indices) const {
        return _data[calculIndex(indices)];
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

    size_t Tensor::calculIndex(const std::vector<size_t>& indices) const{
        if(indices.size()!=_strides.size()) throw std::invalid_argument("Les indices ne correspondent pas aux dimensions du tenseur.");
        size_t index = 0;
        for(size_t i = 0; i<indices.size(); i++){
            if(indices[i] >= _shape[i]) throw std::out_of_range("Indice hors limites du tenseur.");
            index+= indices[i] *_strides[i];
        }
        return index;
    }
}
