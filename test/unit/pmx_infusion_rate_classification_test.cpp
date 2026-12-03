#include <stan/math/torsten/pmx_dde_schedule.hpp>
#include <gtest/gtest.h>
#include <vector>

namespace {

using ER = torsten::NONMENEventsRecord<double, double, double, double>;
using EM = torsten::EventsManager<
    ER, torsten::NonEventParameters<double, double, std::vector,
                                    std::tuple<double, double>>>;

TEST(pmx_infusion_rate_classification, small_event_gradients_are_not_zero) {
  using stan::math::var;
  stan::math::nested_rev_autodiff nested;
  const var f = 0.5;
  torsten::PMXDdeParameters params;
  params.add(f);
  stan::math::nested_rev_autodiff local_nested;
  torsten::PMXDdeLocalParameters local(params);
  const var f_local = local.copy(f);
  for (double amount : {4.0, 4.e-13, 4.e-16}) {
    const Eigen::VectorXd g = local.gradient(f_local * amount);
    ASSERT_EQ(g.size(), 1);
    EXPECT_DOUBLE_EQ(g(0), amount);
  }
  EXPECT_EQ(local.gradient(f_local * 0.0).size(), 0);
}

// Dose and rate are scaled together: changing mass units must not turn
// an infusion into a bolus. F = 0.5 makes the infusion last two time units.
TEST(pmx_infusion_rate_classification, transient_mass_units) {
  for (double scale : {1.0, 1.e-12, 1.e-13, 1.e-16}) {
    SCOPED_TRACE(scale);
    const std::vector<double> time{0, 1, 3}, amt{4 * scale, 0, 0},
        rate{scale, 0, 0}, ii(3, 0);
    const std::vector<int> evid{1, 0, 0}, cmt(3, 1), addl(3, 0), ss(3, 0);
    const std::vector<std::vector<double>> theta{{1}}, biovar{{0.5}}, tlag{{0}};
    const ER rec(1, time, amt, rate, ii, evid, cmt, addl, ss);
    const EM em(rec, theta, biovar, tlag);
    EXPECT_FALSE(em.events().is_bolus_dosing(0));
    EXPECT_EQ(em.event(0).jump(0), 0);
    ASSERT_EQ(em.events().size(), 4);
    EXPECT_DOUBLE_EQ(em.events().time(2), 2);
    double delivered = 0;
    for (int i = 1; i < em.events().size(); ++i) {
      delivered += em.rates(i)[0]
                   * (em.events().time(i) - em.events().time(i - 1));
    }
    EXPECT_NEAR(delivered / scale, 2, 1.e-14);
  }
}

// A model that records the steady-state arguments and supplies a known
// predose state. This isolates the event's bolus action from any solver.
struct steady_state_model {
  mutable double amount = -1;
  mutable double rate = -1;

  template <typename Integrator>
  torsten::PKRec<double> solve(double, double a, double r, double, int,
                              const Integrator&) const {
    amount = a;
    rate = r;
    return torsten::PKRec<double>::Constant(1, 3);
  }

  template <typename Integrator>
  void solve(torsten::PKRec<double>&, double, double,
             const std::vector<double>&, const Integrator&) const {}
};

TEST(pmx_infusion_rate_classification, steady_state_does_not_add_infusion_as_bolus) {
  for (double r : {0.0, 1.e-13, 1.e-12, 1.0}) {
    SCOPED_TRACE(r);
    // Keep an O(1) amount so a spurious bolus cannot hide in roundoff.
    torsten::Event<double, double, double, double, double> event(
        4, 0, 0, 12, torsten::PKRec<double>::Constant(1, 2), {0}, r, 1);
    steady_state_model model;
    torsten::PKRec<double> y = torsten::PKRec<double>::Zero(1);
    event(y, model, 0);
    EXPECT_DOUBLE_EQ(model.amount, 2);
    EXPECT_DOUBLE_EQ(model.rate, r);
    EXPECT_DOUBLE_EQ(y(0), r == 0 ? 5 : 3);
  }
}

TEST(pmx_infusion_rate_classification, dde_amount_and_bioavailability_sensitivities) {
  using stan::math::var;
  for (int steady : {0, 1}) {
    for (double r : {0.0, 1.e-13, 1.e-12, 1.0}) {
      SCOPED_TRACE(steady);
      SCOPED_TRACE(r);
      stan::math::nested_rev_autodiff nested;
      const double scale = r == 0 ? 1 : r;
      const std::vector<double> time{0, 1, 3}, amt{4 * scale, 0, 0},
          rate{r, 0, 0}, ii{4, 0, 0};
      const std::vector<int> evid{1, 0, 0}, cmt(3, 1), addl(3, 0), ss{steady, 0, 0};
      const std::vector<std::vector<double>> theta{{1}}, tlag{{0}}, x_r{{}};
      const std::vector<std::vector<int>> x_i{{}};
      const std::vector<std::vector<var>> biovar{{var(0.5)}};
      torsten::PMXDdeParameters params;
      params.add(biovar);
      const auto events = torsten::pmx_dde_events(
          1, time, amt, rate, ii, evid, cmt, addl, ss, theta, biovar, tlag,
          x_r, x_i, params);
      const auto& dose = events[0];
      EXPECT_DOUBLE_EQ(dose.amount / scale, r == 0 ? 2 : 0);
      if (r == 0) {
        ASSERT_EQ(dose.amount_sensitivities.size(), 1);
        EXPECT_DOUBLE_EQ(dose.amount_sensitivities(0) / scale, 4);
      } else {
        EXPECT_EQ(dose.amount_sensitivities.size(), 0);
        ASSERT_EQ(events.size(), 4);
        EXPECT_DOUBLE_EQ(events[2].time, 2);
        ASSERT_EQ(events[2].time_sensitivities.size(), 1);
        EXPECT_DOUBLE_EQ(events[2].time_sensitivities(0), 4);
      }
      if (steady) {
        EXPECT_DOUBLE_EQ(dose.ss_amount / scale, 2);
        EXPECT_DOUBLE_EQ(dose.ss_rate, r);
        ASSERT_EQ(dose.ss_amount_sensitivities.size(), 1);
        EXPECT_DOUBLE_EQ(dose.ss_amount_sensitivities(0) / scale, 4);
      }
    }
  }
}

}  // namespace
