#include <stan/math/rev.hpp>
#include <stan/math/torsten/pmx_solve_dde_rk45.hpp>
#include <gtest/gtest.h>
#include <cmath>
#include <vector>

namespace {
using stan::math::var;
struct delayed_pulse_rhs {
  template <typename T0, typename T1, typename T2, typename T3>
  Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1>
  operator()(const T0&, const Eigen::Matrix<T1, -1, 1>& y,
             const Eigen::Matrix<T2, -1, -1>& lag,
             const std::vector<T3>& theta, const std::vector<double>&,
             const std::vector<int>&, std::ostream*) const {
    Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1> out(2);
    out(0) = -theta[0] * y(0);
    out(1) = -theta[1] * y(1) + lag(0, 0);
    return out;
  }
};

// Closed-form periodic response to repeated boluses. The phase index is
// data; all sample points stay away from a dose or its delayed arrival.
var periodic_component(int c, double t, const std::vector<var>& theta,
                       const var& tau, const var& amount,
                       const var& interval, const var& dose_time) {
  const var& a = theta[0];
  const var& b = theta[1];
  if (c == 0) {
    const double cycle = std::floor((t - dose_time.val()) / interval.val());
    const var u = t - dose_time - cycle * interval;
    return amount * stan::math::exp(-a * u)
           / (-stan::math::expm1(-a * interval));
  }
  const double cycle
      = std::floor((t - dose_time.val() - tau.val()) / interval.val());
  const var v = t - dose_time - tau - cycle * interval;
  return amount
         * (stan::math::exp(-b * v) / (-stan::math::expm1(-b * interval))
            - stan::math::exp(-a * v) / (-stan::math::expm1(-a * interval)))
         / (a - b);
}

void compare(var actual, var expected,
             const std::vector<var>& params) {
  EXPECT_NEAR(expected.val(), actual.val(), 2e-7);
  stan::math::set_zero_all_adjoints_nested();
  expected.grad();
  std::vector<double> gradients;
  for (const auto& p : params) gradients.push_back(p.adj());
  stan::math::set_zero_all_adjoints_nested();
  actual.grad();
  for (size_t p = 0; p < params.size(); ++p) {
    EXPECT_NEAR(gradients[p], params[p].adj(), 2e-6)
        << "parameter " << p;
  }
}
void pulse_regression(bool steady) {
  stan::math::nested_rev_autodiff nested;
  std::vector<var> theta{100.0, 1.0};
  Eigen::Matrix<var, -1, 1> tau(1);
  tau(0) = 10.0;
  var dose = 1.0;
  const Eigen::VectorXd history = Eigen::VectorXd::Zero(2);
  std::vector<double> observations;
  // Covers one full maximum-delay window plus another period; early and
  // late phases catch the response hidden by the near-zero dose endpoints.
  for (int period = 0; period <= 10; ++period) {
    for (double phase : {0.01, 0.1, 0.4, 0.8}) observations.push_back(period + phase);
  }
  auto solve = [&] {
    std::vector<double> time{steady ? 0.0 : -80.0};
    time.insert(time.end(), observations.begin(), observations.end());
    const size_t n = time.size();
    std::vector<var> amt(n, 0.0);
    amt[0] = dose;
    std::vector<double> rate(n, 0.0), ii(n, 0.0);
    ii[0] = 1.0;
    std::vector<int> evid(n, 0), cmt(n, 1), addl(n, 0), ss(n, 0);
    evid[0] = 1;
    addl[0] = steady ? 11 : 91;
    ss[0] = steady ? 1 : 0;
    return torsten::pmx_solve_dde_rk45(
        delayed_pulse_rhs(), 2, time, amt, rate, ii, evid, cmt, addl, ss,
        theta, tau, history, 1e-10, 1e-10, 100000, 1e-8, 1e-8, 1000, nullptr);
  };
  const auto result = solve();
  const var interval = 1.0, dose_time = 0.0;
  const std::vector<var> params{theta[0], theta[1], tau(0), dose};
  for (size_t j = 0; j < observations.size(); ++j) {
    SCOPED_TRACE(observations[j]);
    for (int c = 0; c < 2; ++c) {
      SCOPED_TRACE(c);
      const var expected = periodic_component(c, observations[j], theta, tau(0),
                                              dose, interval, dose_time);
      compare(result(c, j + 1), expected, params);
    }
  }
}

struct stationary_value_rhs {
  template <typename T0, typename T1, typename T2, typename T3>
  Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1>
  operator()(const T0&, const Eigen::Matrix<T1, -1, 1>& y,
             const Eigen::Matrix<T2, -1, -1>&,
             const std::vector<T3>& theta, const std::vector<double>&,
             const std::vector<int>&, std::ostream*) const {
    Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1> out(1);
    out(0) = -y(0) + theta[0];
    return out;
  }
};

struct period_two_rhs {
  template <typename T0, typename T1, typename T2, typename T3>
  Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1>
  operator()(const T0&, const Eigen::Matrix<T1, -1, 1>& y,
             const Eigen::Matrix<T2, -1, -1>&,
             const std::vector<T3>&, const std::vector<double>&,
             const std::vector<int>&, std::ostream*) const {
    Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1> out(2);
    const double omega = std::acos(-1.0);
    out(0) = -omega * y(1);
    out(1) = omega * y(0);
    return out;
  }
};
}  // namespace

TEST(pmx_dde_history, long_run_positive_control) {
  pulse_regression(false);
}

TEST(pmx_dde_history, steady_state_values_and_gradients_across_delay_window) {
  pulse_regression(true);
}

TEST(pmx_dde_history, stationary_values_do_not_imply_stationary_sensitivities) {
  stan::math::nested_rev_autodiff nested;
  // The primal trajectory is identically zero from the first period, but
  // d(y)/d(theta) = 1 - exp(-t) has not converged then. Its SS limit is 1.
  const std::vector<var> theta{0.0};
  const std::vector<double> time{0.0}, amt{0.0}, rate{0.0}, ii{1.0};
  const std::vector<int> evid{1}, cmt{1}, addl{0}, ss{1};
  auto result = torsten::pmx_solve_dde_rk45(
      stationary_value_rhs(), 1, time, amt, rate, ii, evid, cmt, addl, ss,
      theta, Eigen::VectorXd::Constant(1, 0.25), Eigen::VectorXd::Zero(1),
      1e-11, 1e-11, 100000, 1e-8, 1e-8, 100, nullptr);
  EXPECT_DOUBLE_EQ(0.0, result(0, 0).val());
  result(0, 0).grad();
  EXPECT_NEAR(1.0, theta[0].adj(), 2e-7);
}

TEST(pmx_dde_history, refuses_burn_in_shorter_than_delay) {
  // An endpoint-only check accepts the first period of this system.
  const std::vector<double> time{0.0}, amt{1.0}, rate{0.0}, ii{1.0};
  const std::vector<int> evid{1}, cmt{1}, addl{0}, ss{1};
  const std::vector<double> theta{100.0, 1.0};
  EXPECT_THROW(torsten::pmx_solve_dde_rk45(
      delayed_pulse_rhs(), 2, time, amt, rate, ii, evid, cmt, addl, ss,
      theta, Eigen::VectorXd::Constant(1, 10.0), Eigen::VectorXd::Zero(2),
      1e-10, 1e-10, 100000, 1e-8, 1e-8, 10, nullptr), std::domain_error);
}

TEST(pmx_dde_history, decimal_interval_and_moving_dose_gradients) {
  stan::math::nested_rev_autodiff nested;
  std::vector<var> theta{100.0, 10.0};
  Eigen::Matrix<var, -1, 1> tau(1);
  tau(0) = 0.3;
  const var dose = 1.0, interval = 0.1, dose_time = 0.0;
  const std::vector<double> observations{0.017, 0.073, 0.217, 0.373};
  std::vector<var> time{dose_time};
  time.insert(time.end(), observations.begin(), observations.end());
  const size_t n = time.size();
  std::vector<var> amt(n, 0.0), ii(n, 0.0);
  amt[0] = dose;
  ii[0] = interval;
  const std::vector<double> rate(n, 0.0);
  std::vector<int> evid(n, 0), cmt(n, 1), addl(n, 0), ss(n, 0);
  evid[0] = 1;
  addl[0] = 4;
  ss[0] = 1;
  const auto result = torsten::pmx_solve_dde_rk45(
      delayed_pulse_rhs(), 2, time, amt, rate, ii, evid, cmt, addl, ss,
      theta, tau, Eigen::VectorXd::Zero(2),
      1e-11, 1e-11, 100000, 1e-8, 1e-8, 1000, nullptr);
  const std::vector<var> params{theta[0], theta[1], tau(0), dose,
                                interval, dose_time};
  for (size_t j = 0; j < observations.size(); ++j) {
    SCOPED_TRACE(observations[j]);
    for (int c = 0; c < 2; ++c) {
      SCOPED_TRACE(c);
      const var expected = periodic_component(c, observations[j], theta, tau(0),
                                              dose, interval, dose_time);
      compare(result(c, j + 1), expected, params);
    }
  }
}

TEST(pmx_dde_history, refuses_period_doubled_orbit) {
  // This orbit repeats every two dosing intervals, not every interval.
  // Histories from 2 and 4 periods agree, so doubling alone aliases it.
  const std::vector<double> time{0.0}, amt{0.0}, rate{0.0}, ii{1.0};
  const std::vector<int> evid{1}, cmt{1}, addl{0}, ss{1};
  Eigen::VectorXd history(2);
  history << 1.0, 0.0;
  EXPECT_THROW(torsten::pmx_solve_dde_rk45(
      period_two_rhs(), 2, time, amt, rate, ii, evid, cmt, addl, ss,
      std::vector<double>{}, Eigen::VectorXd::Constant(1, 0.25), history,
      1e-10, 1e-10, 100000, 1e-7, 1e-7, 16, nullptr), std::domain_error);
}
