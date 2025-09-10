#include <iostream>
#include <vector>
#include "nn/tensor.h"

using namespace std;

int main(){

    vector<vector<float>> vec_2d {{1.0,2.0,3.0}, {1.0,2.0,3.0}};
    vector<float> vec_1d {1.0,2.0,3.0};
    float number = 5.0;

    Tensor tensor_number(number);
    Tensor tensor_1d(vec_1d);
    Tensor tensor_2d(vec_2d);

    cout << tensor_number << endl;
    cout << tensor_1d << endl;
    cout << tensor_2d << endl;
    return 0;
}