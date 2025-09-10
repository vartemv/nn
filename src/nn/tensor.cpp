#include "nn/tensor.h"
#include <iostream>
#include <vector>

Tensor::Tensor(float data, bool requires_grad,
               std::function<void(const std::vector<float> &)> gradfn,
               std::vector<std::shared_ptr<Tensor>> parents)
    : _data{data}, _shape{}, _stride{}, _requires_grad(requires_grad), _gradfn(gradfn),
      _parents(parents)
{
    if (_requires_grad)
    {
        zero_grad();
    }
};

Tensor::Tensor(std::vector<float> data, bool requires_grad,
               std::function<void(const std::vector<float> &)> gradfn,
               std::vector<std::shared_ptr<Tensor>> parents)
    : _data(data), _shape{data.size()}, _stride{1}, _requires_grad(requires_grad), _gradfn(gradfn),
      _parents(parents)
{
    if (_requires_grad)
    {
        zero_grad();
    }
};

Tensor::Tensor(std::vector<std::vector<float>> data, bool requires_grad,
               std::function<void(const std::vector<float> &)> gradfn,
               std::vector<std::shared_ptr<Tensor>> parents)
    : _shape{data.size(), data[0].size()},
      _stride{data[0].size(), 1}, // shape[0] == rows, shape[1] == columns
      _requires_grad(requires_grad), _gradfn(gradfn), _parents(parents)
{

    std::size_t expected_columns = data[0].size();
    for (std::size_t i = 0; i < data.size(); i++)
    {
        if (data[i].size() != expected_columns)
        {
            throw std::invalid_argument("Dimensions are not consistent");
        }
    }

    for (std::size_t i = 0; i < data.size(); i++)
    {
        for (std::size_t j = 0; j < data[i].size(); j++)
        {
            _data.push_back(data[i][j]);
        }
    }

    if (_requires_grad){
        zero_grad();
    }
};

const float &Tensor::item() const
{

    if (_data.size() == 1)
    {
        return _data[0];
    }
    else
    {
        throw std::runtime_error("Item should be called only on tensors with one element");
    }
}

float &Tensor::item()
{

    if (_data.size() == 1)
    {
        return _data[0];
    }
    else
    {
        throw std::runtime_error("Item should be called only on tensors with one element");
    }
}

const float &Tensor::operator()(std::size_t i) const
{
    if (_shape.size() == 0)
    {
        throw std::runtime_error("Use item() method instead, vector is scalar");
    }
    if (_shape.size() == 1)
    {
        if (i >= _shape[0])
        {
            throw std::invalid_argument("Index" + std::to_string(i) + "is out of bounds" +
                                        " for array of size " + std::to_string(_shape[0]));
        }
        return _data[i];
    }
    throw std::invalid_argument("This tensor was flattened from 2d vec, use both indexes");
}

float &Tensor::operator()(std::size_t i)
{
    if (_shape.size() == 0)
    {
        throw std::runtime_error("Use item() method instead, vector is scalar");
    }
    if (_shape.size() == 1)
    {
        if (i >= _shape[0])
        {
            throw std::invalid_argument("Index" + std::to_string(i) + "is out of bounds" +
                                        " for array of size " + std::to_string(_shape[0]));
        }
        return _data[i];
    }
    throw std::invalid_argument("This tensor was flattened from 2d vec, use both indexes");
}

const float &Tensor::operator()(std::size_t i, std::size_t j) const
{
    if (_shape.size() == 2)
    {
        if (i >= _shape[0])
        {
            throw std::invalid_argument("Row index " + std::to_string(i) +
                                        " is out of bounds for tensor with " +
                                        std::to_string(_shape[0]) + " rows");
        }

        if (j >= _shape[1])
        {
            throw std::invalid_argument("Column index " + std::to_string(j) +
                                        " is out of bounds for tensor with " +
                                        std::to_string(_shape[1]) + " columns");
        }

        return (_data[i * _stride[0] + j * _stride[1]]);
    }
    throw std::invalid_argument("Double index is only for 2d");
}

float &Tensor::operator()(std::size_t i, std::size_t j)
{
    if (_shape.size() == 2)
    {
        if (i >= _shape[0])
        {
            throw std::invalid_argument("Row index " + std::to_string(i) +
                                        " is out of bounds for tensor with " +
                                        std::to_string(_shape[0]) + " rows");
        }

        if (j >= _shape[1])
        {
            throw std::invalid_argument("Column index " + std::to_string(j) +
                                        " is out of bounds for tensor with " +
                                        std::to_string(_shape[1]) + " columns");
        }

        return (_data[i * _stride[0] + j * _stride[1]]);
    }
    throw std::invalid_argument("Double index is only for 2d");
}

const std::vector<std::size_t> &Tensor::shape() const { return _shape; }
const std::vector<std::size_t> &Tensor::stride() const { return _stride; }

std::ostream &operator<<(std::ostream &os, const Tensor &obj)
{
    std::string string_repr = "[";
    if (obj.shape().size() == 0)
    {
        os << obj.item();
        return os;
    }
    else if (obj.shape().size() == 1)
    {
        for (std::size_t i = 0; i < obj.shape()[0]; i++)
        {
            string_repr += std::to_string(obj(i));
            if (i != obj.shape()[0] - 1)
            {
                string_repr += ',';
            }
        }
        string_repr += ']';
    }
    else
    {
        for (std::size_t i = 0; i < obj.shape()[0]; i++)
        {

            string_repr += "[";
            for (std::size_t j = 0; j < obj.shape()[1]; j++)
            {
                string_repr += std::to_string(obj(i, j));
                if (j != obj.shape()[1] - 1)
                {
                    string_repr += ',';
                }
            }
            string_repr += "]";

            if (i != obj.shape()[0] - 1)
            {
                string_repr += ',';
            }
        }
        string_repr += "]";
    }
    os << string_repr;
    return os;
}

std::shared_ptr<Tensor> Tensor::operator+(std::shared_ptr<Tensor> other)
{
    // scalar addition
    if (_shape.size() == 0 && other->_shape.size() == 0)
    {
        float result = item() + other->item();
        if(_requires_grad || other -> requires_grad()){
            std::shared_ptr<Tensor> self = shared_from_this();
            std::vector<std::shared_ptr<Tensor>> parents{self, other};
            std::function<void(const std::vector<float>&)> gradfn = 
            [self, other](const std::vector<float> &grad_output){
                self->add_to_grad({grad_output[0]});
                other->add_to_grad({grad_output[0]});
            };
            return std::make_shared<Tensor>(result, true, gradfn, parents);
        }

        return std::make_shared<Tensor>(result);
    }

    //  scalar + 1D tensor
    if (_shape.size() == 0 && other->_shape.size() == 1)
    {
        std::vector<float> result;
        for (std::size_t i = 0; i < other->_shape[0]; i++)
        {
            result.push_back(item() + (*other)(i));
        }
        return std::make_shared<Tensor>(result);
    }

    // scalar + 2d tensor

    if (_shape.size() == 0 && other->_shape.size() == 2)
    {
        std::vector<std::vector<float>> result(other->_shape[0],
                                               std::vector<float>(other->_shape[1]));
        for (std::size_t i = 0; i < other->_shape[0]; i++)
        {
            for (std::size_t j = 0; j < other->_shape[1]; j++)
            {
                result[i][j] = item() + (*other)(i, j);
            }
        }
        return std::make_shared<Tensor>(result);
    }
    // 1D tensor + scalar
    if (_shape.size() == 1 && other->_shape.size() == 0)
    {
        std::vector<float> result;
        for (std::size_t i = 0; i < _shape[0]; i++)
        {
            result.push_back((*this)(i) + other->item());
        }
        return std::make_shared<Tensor>(result);
    }

    // 2d tensor + scalar
    if (_shape.size() == 2 && other->_shape.size() == 0)
    {
        std::vector<std::vector<float>> result(_shape[0], std::vector<float>(_shape[1]));
        for (std::size_t i = 0; i < _shape[0]; i++)
        {
            for (std::size_t j = 0; j < _shape[1]; j++)
            {
                result[i][j] = (*this)(i, j) + other->item();
            }
        }
        return std::make_shared<Tensor>(result);
    }

    // 1D tensor + 1D tensor
    if (_shape.size() == 1 && other->_shape.size() == 1)
    {
        std::vector<float> result;
        if (_shape[0] == other->_shape[0])
        {
            for (int i = 0; i < _shape[0]; i++)
            {
                result.push_back((*this)(i) + (*other)(i));
            }
            return std::make_shared<Tensor>(result);
        }
        else
        {
            throw std::invalid_argument("Vectors should have same dimensions");
        }
    }

    if (_shape.size() == 2 && other->_shape.size() == 2)
    {
        std::vector<std::vector<float>> result(_shape[0], std::vector<float>(_shape[1]));
        if (_shape[0] == other->_shape[0] && _shape[1] == other->_shape[1])
        {
            for (int i = 0; i < _shape[0]; i++)
            {
                for (int j = 0; j < _shape[1]; j++)
                {
                    result[i][j] = (*this)(i, j) + (*other)(i, j);
                }
            }
            return std::make_shared<Tensor>(result);
        }
        else
        {
            throw std::invalid_argument("2d vectors should have same dimensions");
        }
    }
}

std::shared_ptr<Tensor> Tensor::operator*(std::shared_ptr<Tensor> other)
{
    if (_shape.size() == 0 || other->shape().size() == 0)
    {
        throw std::invalid_argument("Multiplication is not defined for scalars");
    }

    if (_shape.size() == 1 && other->_shape.size() == 1)
    {
        float result = 0.0f;
        for (int i = 0; i < _shape[0]; i++)
        {

            result += (*this)(i) * (*other)(i);
        }
        return std::make_shared<Tensor>(result);
    }

    if (_shape.size() == 1 && other->_shape.size() == 2)
    {

        if (_shape[0] != other->_shape[0])
        {
            throw std::invalid_argument("1d*2d: amount of columns should be equal amount of rows");
        }

        std::vector<float> result(other->_shape[1]);

        for (int i = 0; i < other->_shape[1]; i++)
        {
            for (int j = 0; j < other->_shape[0]; j++)
            {
                result[i] += (*this)(j) * (*other)(j, i);
            }
        }

        return std::make_shared<Tensor>(result);
    }

    if (_shape.size() == 2 && other->_shape.size() == 1)
    {

        if (_shape[0] != other->_shape[0])
        {
            throw std::invalid_argument("2d*1d: amount of columns should be equal amount of rows");
        }

        std::vector<float> result(_shape[1]);

        for (int i = 0; i < _shape[1]; i++)
        {
            for (int j = 0; j < _shape[0]; j++)
            {
                result[i] += (*this)(j, i) * (*other)(j);
            }
        }

        return std::make_shared<Tensor>(result);
    }

    if (_shape.size() == 2 && other->_shape.size() == 2)
    {

        if (_shape[1] != other->_shape[0])
        {
            throw std::invalid_argument("2d*2d: amount of columns should be equal amount of rows");
        }

        std::vector<std::vector<float>> result(_shape[0],
                                               std::vector<float>(other->_shape[1], 0.0f));

        for (int i = 0; i < _shape[0]; i++)
        {
            for (int j = 0; j < other->_shape[1]; j++)
            {
                for (int k = 0; k < other->_shape[0]; k++)
                {
                    result[i][j] += (*this)(i, k) * (*other)(k, j);
                }
            }
        }

        return std::make_shared<Tensor>(result);
    }
}

const bool &Tensor::requires_grad() const { return _requires_grad; }

const std::vector<float> &Tensor::grad() const { return _grad; }

void Tensor::add_to_grad(const std::vector<float> &grad_update)
{
    if (!_requires_grad)
    {
        return;
    }
    if (_grad.size() != grad_update.size())
    {
        throw std::runtime_error("Gradient shape mismatch during accumulation");
    }
    for (std::size_t i = 0; i < _grad.size(); i++)
    {
        _grad[i] += grad_update[i];
    }
}

void Tensor::zero_grad() { _grad = std::vector<float>(_data.size(), 0.0f); }

std::size_t Tensor::numel() const { return _data.size(); }