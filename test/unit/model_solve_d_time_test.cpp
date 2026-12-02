#include <stan/math/rev.hpp>
#include <stan/math/torsten/model_solve_d.hpp>
#include <stan/math/torsten/pmx_onecpt_model.hpp>
#include <stan/math/torsten/mpi/precomputed_gradients.hpp>
#include <gtest/gtest.h>
#include <cmath>
#include <vector>

namespace {

template <typename T>
void expect_local_end_time_gradient() {
  using stan::math::var;
  stan::math::nested_rev_autodiff nested;
  const std::vector<double> theta{1.0, 2.0, 3.0}, rate{0.0, 0.0};
  const torsten::PMXOneCptModel<double> model(theta);
  torsten::PKRec<T> y(2);
  y << 0.0, 5.0;
  var t1 = 1.0;
  // The solve takes derivatives only on its own nested tape. This outer
  // adjoint must neither enter the packed gradient nor be overwritten.
  t1.adj() = 123.0;
  const Eigen::VectorXd packed = torsten::model_solve_d(
      model, y, 0.0, t1, rate, torsten::dsolve::PMXAnalyiticalIntegrator());
  const auto operands = torsten::dsolve::pk_vars(t1, y, rate, theta);
  ASSERT_EQ(packed.size(), 2 * (1 + operands.size()));
  const double central = 5.0 * std::exp(-0.5);
  EXPECT_NEAR(packed[0], 0.0, 1e-12);
  EXPECT_NEAR(packed[1], central, 1e-12);
  // End time is the first operand in this analytical model's layout.
  EXPECT_NEAR(packed[2], 0.0, 1e-12);
  EXPECT_NEAR(packed[3], -0.5 * central, 1e-12);
  EXPECT_DOUBLE_EQ(t1.adj(), 123.0);

  auto reconstructed = torsten::mpi::precomputed_gradients(packed, operands);
  nested.set_zero_all_adjoints();
  reconstructed[1].grad();
  EXPECT_NEAR(t1.adj(), -0.5 * central, 1e-12);
  if constexpr (stan::is_var<T>::value) {
    EXPECT_NEAR(y[1].adj(), std::exp(-0.5), 1e-12);
  }
}

TEST(model_solve_d, end_time_with_data_initial_state) {
  expect_local_end_time_gradient<double>();
}

TEST(model_solve_d, end_time_with_variable_initial_state) {
  expect_local_end_time_gradient<stan::math::var>();
}

}  // namespace
