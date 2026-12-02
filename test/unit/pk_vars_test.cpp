#include <stan/math/rev.hpp>
#include <stan/math/torsten/dsolve/pk_vars.hpp>
#include <gtest/gtest.h>
#include <vector>

namespace {

void expect_matrix_operands(const std::vector<stan::math::var>& operands,
                            const std::vector<stan::math::var>& prefix,
                            const stan::math::matrix_v& matrix) {
  ASSERT_EQ(operands.size(), prefix.size() + matrix.size());
  for (size_t i = 0; i < prefix.size(); ++i) {
    EXPECT_EQ(operands[i].vi_, prefix[i].vi_);
  }
  for (Eigen::Index i = 0; i < matrix.size(); ++i) {
    EXPECT_EQ(operands[prefix.size() + i].vi_, matrix.coeff(i).vi_);
  }
  stan::math::set_zero_all_adjoints_nested();
  stan::math::var total = 0.0;
  for (size_t i = 0; i < operands.size(); ++i) {
    total += static_cast<double>(i + 1) * operands[i];
  }
  total.grad();
  for (Eigen::Index i = 0; i < matrix.size(); ++i) {
    EXPECT_DOUBLE_EQ(matrix.coeff(i).adj(), prefix.size() + i + 1);
  }
}

TEST(pk_vars, transient_matrix_operands) {
  stan::math::nested_rev_autodiff nested;
  stan::math::var time = 2.0;
  torsten::PKRec<stan::math::var> initial(1);
  initial << 3.0;
  const std::vector<stan::math::var> rate{4.0};
  stan::math::matrix_v matrix(2, 2);
  matrix << 1.0, 2.0, 3.0, 4.0;
  expect_matrix_operands(torsten::dsolve::pk_vars(time, initial, rate, matrix),
                         {time, initial[0], rate[0]}, matrix);
}

TEST(pk_vars, steady_state_matrix_operands) {
  stan::math::nested_rev_autodiff nested;
  stan::math::var amount = 2.0, rate = 3.0, interval = 4.0;
  stan::math::matrix_v matrix(2, 2);
  matrix << 1.0, 2.0, 3.0, 4.0;
  expect_matrix_operands(torsten::dsolve::pk_vars(amount, rate, interval, matrix),
                         {amount, rate, interval}, matrix);
}

TEST(pk_vars, empty_and_data_matrices) {
  stan::math::nested_rev_autodiff nested;
  torsten::PKRec<double> initial(0);
  const std::vector<double> rate;
  const stan::math::matrix_v empty(0, 0);
  const Eigen::MatrixXd data = Eigen::MatrixXd::Ones(2, 2);
  EXPECT_TRUE(torsten::dsolve::pk_vars(1.0, initial, rate, empty).empty());
  EXPECT_TRUE(torsten::dsolve::pk_vars(1.0, 2.0, 3.0, empty).empty());
  EXPECT_TRUE(torsten::dsolve::pk_vars(1.0, initial, rate, data).empty());
  EXPECT_TRUE(torsten::dsolve::pk_vars(1.0, 2.0, 3.0, data).empty());
}

}  // namespace
