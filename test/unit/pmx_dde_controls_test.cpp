#include <stan/math/torsten/pmx_solve_dde_rk45.hpp>
#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

TEST(pmx_dde_controls, defaults_and_fractional_truncation) {
  std::ostringstream msgs;
  const auto defaults = torsten::internal::pmx_dde_controls(&msgs);
  EXPECT_EQ(1000000, defaults.max_num_steps);
  EXPECT_EQ(100, defaults.as_max_num_steps);
  EXPECT_EQ(&msgs, defaults.msgs);
  for (double steps : {1.0, 1.75, 12.0, 12.75, 1000000.0}) {
    const auto c = torsten::internal::pmx_dde_controls(
        1e-8, 2e-8, steps, 3e-8, 4e-8, steps, &msgs);
    EXPECT_EQ(static_cast<long int>(steps), c.max_num_steps);  // NOLINT(runtime/int)
    EXPECT_EQ(static_cast<long int>(steps), c.as_max_num_steps);  // NOLINT(runtime/int)
    EXPECT_EQ(1e-8, c.rtol);
    EXPECT_EQ(2e-8, c.atol);
    EXPECT_EQ(3e-8, c.as_rtol);
    EXPECT_EQ(4e-8, c.as_atol);
    EXPECT_EQ(&msgs, c.msgs);
  }
}

TEST(pmx_dde_controls, rejects_invalid_counts_before_conversion) {
  const double upper
      = std::ldexp(1.0, std::numeric_limits<long int>::digits);  // NOLINT(runtime/int)
  for (double steps : {std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity(),
                       -upper, -1.0, -0.5, 0.0, 0.5,
                       std::nextafter(1.0, 0.0), upper,
                       std::nextafter(upper, INFINITY),
                       std::numeric_limits<double>::max()}) {
    SCOPED_TRACE(steps);
    EXPECT_THROW(torsten::internal::pmx_dde_controls(
                     1e-6, 1e-6, steps, nullptr),
                 std::domain_error);
    EXPECT_THROW(torsten::internal::pmx_dde_controls(
                     1e-6, 1e-6, 1000, 1e-6, 1e-6, steps, nullptr),
                 std::domain_error);
  }
}

TEST(pmx_dde_controls, representable_upper_boundary) {
  const double upper
      = std::ldexp(1.0, std::numeric_limits<long int>::digits);  // NOLINT(runtime/int)
  // On 64-bit long, double(LONG_MAX) is already outside the valid range.
  // The next smaller double is safe, including on 32-bit-long platforms.
  const double last = std::nextafter(upper, 0.0);
  const auto c = torsten::internal::pmx_dde_controls(
      1e-6, 1e-6, last, 1e-6, 1e-6, last, nullptr);
  EXPECT_EQ(static_cast<long int>(last), c.max_num_steps);  // NOLINT(runtime/int)
  EXPECT_EQ(static_cast<long int>(last), c.as_max_num_steps);  // NOLINT(runtime/int)
  EXPECT_THROW(torsten::internal::pmx_dde_controls(
                   1e-6, 1e-6, upper, nullptr),
               std::domain_error);
  EXPECT_THROW(torsten::internal::pmx_dde_controls(
                   1e-6, 1e-6, 1000, 1e-6, 1e-6, upper, nullptr),
               std::domain_error);
}

TEST(pmx_dde_controls, errors_name_the_control) {
  try {
    torsten::internal::pmx_dde_controls(1e-6, 1e-6, INFINITY, nullptr);
    FAIL() << "non-finite integrator count was accepted";
  } catch (const std::domain_error& e) {
    EXPECT_NE(std::string::npos, std::string(e.what()).find("max_num_steps"));
  }
  try {
    torsten::internal::pmx_dde_controls(
        1e-6, 1e-6, 1000, 1e-6, 1e-6, INFINITY, nullptr);
    FAIL() << "non-finite steady-state count was accepted";
  } catch (const std::domain_error& e) {
    EXPECT_NE(std::string::npos,
              std::string(e.what()).find("steady-state max_num_steps"));
  }
}

namespace {

struct stationary_rhs {
  template <typename T0, typename T1, typename T2, typename T3>
  Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1>
  operator()(const T0&, const Eigen::Matrix<T1, -1, 1>&,
             const Eigen::Matrix<T2, -1, -1>&,
             const std::vector<T3>&, const std::vector<double>&,
             const std::vector<int>&, std::ostream*) const {
    using scalar = stan::return_type_t<T0, T1, T2, T3>;
    return Eigen::Matrix<scalar, -1, 1>::Zero(1);
  }
};

}  // namespace

TEST(pmx_dde_controls, steady_state_limit_above_int_max) {
  if (std::numeric_limits<long int>::digits  // NOLINT(runtime/int)
      <= std::numeric_limits<int>::digits) {
    GTEST_SKIP() << "long has no additional range over int";
  }
  // The limit is large, but this zero-dose stationary regimen converges in
  // a few periods. This checks that the solver uses the long limit without
  // executing billions of iterations (or narrowing it to a negative int).
  const double large_limit
      = std::ldexp(1.0, std::numeric_limits<int>::digits);
  const std::vector<double> time{0, 0.5}, amt{0, 0}, rate{0, 0}, ii{1, 0};
  const std::vector<int> evid{1, 0}, cmt{1, 1}, addl{0, 0}, ss{1, 0};
  const std::vector<double> theta{1};
  const Eigen::VectorXd tau = Eigen::VectorXd::Constant(1, 1.0);
  const Eigen::VectorXd history = Eigen::VectorXd::Constant(1, 2.0);
  const auto result = torsten::pmx_solve_dde_rk45(
      stationary_rhs(), 1, time, amt, rate, ii, evid, cmt, addl, ss,
      theta, tau, history, 1e-8, 1e-8, 1000, 1e-8, 1e-8, large_limit, nullptr);
  ASSERT_EQ(1, result.rows());
  ASSERT_EQ(2, result.cols());
  EXPECT_DOUBLE_EQ(2.0, result(0, 0));
  EXPECT_DOUBLE_EQ(2.0, result(0, 1));
}
