#include <gtest/gtest.h>
#include "nn/tensor.h"

TEST(TensorTest, Creation) {
    // Scalar tensor
    Tensor scalar(3.14);
    EXPECT_TRUE(scalar.shape().empty());
    EXPECT_EQ(scalar.item(), 3.14f);
    EXPECT_THROW(scalar(0), std::runtime_error);

    // 1D tensor
    std::vector<float> vec_data = {1.0f, 2.0f, 3.0f};
    Tensor vec(vec_data);
    ASSERT_EQ(vec.shape().size(), 1);
    EXPECT_EQ(vec.shape()[0], 3);
    EXPECT_EQ(vec(0), 1.0f);
    EXPECT_EQ(vec(1), 2.0f);
    EXPECT_EQ(vec(2), 3.0f);
    EXPECT_THROW(vec(3), std::invalid_argument);
    EXPECT_THROW(vec(0, 0), std::invalid_argument);

    // 2D tensor
    std::vector<std::vector<float>> mat_data = {{1.0f, 2.0f}, {3.0f, 4.0f}};
    Tensor mat(mat_data);
    ASSERT_EQ(mat.shape().size(), 2);
    EXPECT_EQ(mat.shape()[0], 2);
    EXPECT_EQ(mat.shape()[1], 2);
    EXPECT_EQ(mat(0, 0), 1.0f);
    EXPECT_EQ(mat(0, 1), 2.0f);
    EXPECT_EQ(mat(1, 0), 3.0f);
    EXPECT_EQ(mat(1, 1), 4.0f);
    EXPECT_THROW(mat(2, 0), std::invalid_argument);
    EXPECT_THROW(mat(0, 2), std::invalid_argument);
    EXPECT_THROW(mat(0), std::invalid_argument);

    // Inconsistent 2D tensor
    std::vector<std::vector<float>> bad_data = {{1.0f, 2.0f}, {3.0f}};
    EXPECT_THROW(Tensor t(bad_data), std::invalid_argument);

    // Operator<< output
    std::stringstream ss1;
    ss1 << scalar;
    EXPECT_EQ(ss1.str(), "3.14");

    std::stringstream ss2;
    ss2 << vec;
    EXPECT_EQ(ss2.str(), "[1.000000,2.000000,3.000000]");

    std::stringstream ss3;
    ss3 << mat;
    EXPECT_EQ(ss3.str(), "[[1.000000,2.000000],[3.000000,4.000000]]");
}

TEST(TensorTest, Addition) {
    // Scalar + scalar
    Tensor scalar1(2.0f);
    Tensor scalar2(3.0f);
    auto result1 = scalar1 + std::make_shared<Tensor>(scalar2);
    EXPECT_EQ(result1->item(), 5.0f);

    // Scalar + 1D tensor
    Tensor vec1({1.0f, 2.0f, 3.0f});
    auto result2 = scalar1 + std::make_shared<Tensor>(vec1);
    EXPECT_EQ((*result2)(0), 3.0f);
    EXPECT_EQ((*result2)(1), 4.0f);
    EXPECT_EQ((*result2)(2), 5.0f);

    // 1D tensor + scalar
    auto result3 = vec1 + std::make_shared<Tensor>(scalar2);
    EXPECT_EQ((*result3)(0), 4.0f);
    EXPECT_EQ((*result3)(1), 5.0f);
    EXPECT_EQ((*result3)(2), 6.0f);

    // 1D tensor + 1D tensor
    Tensor vec2({4.0f, 5.0f, 6.0f});
    auto result4 = vec1 + std::make_shared<Tensor>(vec2);
    EXPECT_EQ((*result4)(0), 5.0f);
    EXPECT_EQ((*result4)(1), 7.0f);
    EXPECT_EQ((*result4)(2), 9.0f);

    // Scalar + 2D tensor
    Tensor mat({{1.0f, 2.0f}, {3.0f, 4.0f}});
    auto result5 = scalar1 + std::make_shared<Tensor>(mat);
    EXPECT_EQ((*result5)(0, 0), 3.0f);
    EXPECT_EQ((*result5)(0, 1), 4.0f);
    EXPECT_EQ((*result5)(1, 0), 5.0f);
    EXPECT_EQ((*result5)(1, 1), 6.0f);

    // 2D tensor + scalar
    auto result6 = mat + std::make_shared<Tensor>(scalar2);
    EXPECT_EQ((*result6)(0, 0), 4.0f);
    EXPECT_EQ((*result6)(0, 1), 5.0f);
    EXPECT_EQ((*result6)(1, 0), 6.0f);
    EXPECT_EQ((*result6)(1, 1), 7.0f);  
}

TEST(TensorTest, Multiplication) {
    // 1D * 1D (dot product)
    Tensor v1({1.0f, 2.0f, 3.0f});
    Tensor v2({4.0f, 5.0f, 6.0f});
    auto dot = v1 * std::make_shared<Tensor>(v2);
    EXPECT_EQ(dot->item(), 32.0f); // 1*4 + 2*5 + 3*6 = 32

    // 1D * 2D (row vector * matrix)
    Tensor row(std::vector<float>{1.0f, 2.0f});
    Tensor mat({{3.0f, 4.0f}, {5.0f, 6.0f}});
    auto row_mat = row * std::make_shared<Tensor>(mat);
    EXPECT_EQ(row_mat->shape().size(), 1);
    EXPECT_EQ(row_mat->shape()[0], 2);
    EXPECT_EQ((*row_mat)(0), 13.0f); 
    EXPECT_EQ((*row_mat)(1), 16.0f); 

    // 2D * 1D (matrix * column vector)
    Tensor col(std::vector<float>{7.0f, 8.0f});
    Tensor mat2({{1.0f, 2.0f}, {3.0f, 4.0f}});
    auto mat_col = mat2 * std::make_shared<Tensor>(col);
    EXPECT_EQ(mat_col->shape().size(), 1);
    EXPECT_EQ(mat_col->shape()[0], 2);
    EXPECT_EQ((*mat_col)(0), 31.0f); // 1*7 + 3*8 = 7 + 24 = 31
    EXPECT_EQ((*mat_col)(1), 46.0f); // 2*7 + 4*8 = 14 + 32 = 46

    //2D * 2D (matrix multiplication)
    Tensor m1({{1.0f, 2.0f}, 
               {3.0f, 4.0f}});
    
    Tensor m2({{5.0f, 6.0f}, 
               {7.0f, 8.0f}});
    auto mm = m1 * std::make_shared<Tensor>(m2);
    EXPECT_EQ(mm->shape().size(), 2);
    EXPECT_EQ(mm->shape()[0], 2);
    EXPECT_EQ(mm->shape()[1], 2);
    EXPECT_EQ((*mm)(0, 0), 19.0f); // 1*5 + 2*7 = 19
    EXPECT_EQ((*mm)(0, 1), 22.0f); // 1*6 + 2*8 = 22
    EXPECT_EQ((*mm)(1, 0), 43.0f); // 3*5 + 4*7 = 43
    EXPECT_EQ((*mm)(1, 1), 50.0f); // 3*6 + 4*8 = 50

    // Exception: scalar * 1D
    Tensor scalar(2.0f);
    EXPECT_THROW(scalar * std::make_shared<Tensor>(v1), std::invalid_argument);

    // Exception: shape mismatch
    Tensor v3(std::vector<float>{1.0f, 2.0f});
    EXPECT_THROW(v1 * std::make_shared<Tensor>(v3), std::exception);
}
