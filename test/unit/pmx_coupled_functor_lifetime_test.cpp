#include <stan/math/rev.hpp>
#include <stan/math/torsten/pmx_coupled_model.hpp>
#include <stan/math/torsten/model_factory.hpp>
#include <gtest/gtest.h>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {

// Heap-backed state makes ownership observable without calling a dangling
// functor. The RHS also uses that state in the value and parameter gradient.
struct stateful_coupled_rhs {
  std::shared_ptr<double> scale;

  template <typename T0, typename T1, typename T2, typename T3>
  Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1>
  operator()(const T0& t, const Eigen::Matrix<T1, -1, 1>& y,
             const Eigen::Matrix<T2, -1, 1>& y_pk,
             const std::vector<T3>& theta, const std::vector<double>& x_r,
             const std::vector<int>& x_i, std::ostream* msgs) const {
    using scalar = stan::return_type_t<T0, T1, T2, T3>;
    const double offset = x_r.empty() ? 0.0 : x_r[0] * x_i[0];
    Eigen::Matrix<scalar, -1, 1> rhs(1);
    rhs[0] = *scale * (theta.back() + offset);
    return rhs;
  }
};

template <typename Model, typename Integrator>
void expect_stateful_solution(const Model& model,
                              const std::vector<stan::math::var>& theta,
                              int ncmt, double offset,
                              const Integrator& integrator) {
  stan::math::set_zero_all_adjoints_nested();
  torsten::PKRec<stan::math::var> y
      = torsten::PKRec<stan::math::var>::Zero(ncmt);
  const std::vector<double> rate(ncmt, 0.0);
  model.solve(y, 0.0, 2.0, rate, integrator);
  EXPECT_NEAR(y[ncmt - 1].val(), 5.0 * (theta.back().val() + offset), 1e-8);
  y[ncmt - 1].grad();
  EXPECT_NEAR(theta.back().adj(), 5.0, 1e-8);
  for (size_t i = 0; i + 1 < theta.size(); ++i) {
    EXPECT_NEAR(theta[i].adj(), 0.0, 1e-8);
  }
}

template <template <typename> class PK, bool WithData>
void expect_factory_functor_lifetime() {
  using stan::math::var;
  using ER = torsten::NONMENEventsRecord<double, double, double, double>;
  using no_data = torsten::NonEventParameters<double, var, std::vector,
                                             std::tuple<double, double>>;
  using with_data = torsten::NonEventParameters<double, var, std::vector,
                                               std::tuple<double, double>,
                                               double, int>;
  using EM = torsten::EventsManager<ER,
      std::conditional_t<WithData, with_data, no_data>>;
  using model_t = torsten::PKCoupledModel<PK<var>, stateful_coupled_rhs>;
  using factory_t = torsten::model_factory<model_t, EM, int, stateful_coupled_rhs>;

  stan::math::nested_rev_autodiff nested;
  const int ncmt = PK<var>::Ncmt + 1;
  std::vector<std::vector<var>> theta
      = PK<var>::Ncmt == 2
          ? std::vector<std::vector<var>>{{1.0, 10.0, 2.0, 0.3}}
          : std::vector<std::vector<var>>{{1.0, 2.0, 10.0, 20.0, 2.0, 0.3}};
  const std::vector<double> time{0.0, 2.0}, zero{0.0, 0.0};
  const std::vector<int> izero{0, 0}, cmt{1, 1};
  const std::vector<std::vector<double>> biovar{std::vector<double>(ncmt, 1.0)};
  const std::vector<std::vector<double>> tlag{std::vector<double>(ncmt, 0.0)};
  const std::vector<std::vector<double>> x_r{{0.25}};
  const std::vector<std::vector<int>> x_i{{2}};
  const ER rec(ncmt, time, zero, zero, zero, izero, cmt, izero, izero);
  const EM em = [&] {
    if constexpr (WithData) {
      return EM(0, rec, theta, biovar, tlag, x_r, x_i);
    } else {
      return EM(0, rec, theta, biovar, tlag);
    }
  }();

  std::weak_ptr<double> state;
  auto make_rhs = [&] {
    auto scale = std::make_shared<double>(2.5);
    state = scale;
    return stateful_coupled_rhs{scale};
  };
  {
    const model_t model = [&] {
      if constexpr (WithData) {
        return factory_t::model(em, 0, torsten::par_index_seq<double, int>{},
                                1, make_rhs());
      } else {
        return factory_t::model(em, 0, torsten::par_index_seq<>{}, 1, make_rhs());
      }
    }();
    // The factory argument and the temporary RHS are both gone. A model
    // that borrowed either fails here safely, before evaluating dead state.
    ASSERT_FALSE(state.expired());

    using namespace torsten::dsolve;
    const PMXOdeIntegrator<PMXVariadicOdeSystem,
        PMXOdeintIntegrator<odeint_scheme_rk45>> rk45(1e-10, 1e-10, 1000, nullptr);
    const PMXOdeIntegrator<PMXVariadicOdeSystem,
        PMXCvodesIntegrator<CV_BDF, CV_STAGGERED>> bdf(1e-10, 1e-10, 1000, nullptr);
    const double offset = WithData ? 0.5 : 0.0;
    expect_stateful_solution(model, theta[0], ncmt, offset, rk45);
    expect_stateful_solution(model, theta[0], ncmt, offset, bdf);
  }
  EXPECT_TRUE(state.expired());
}

TEST(pmx_coupled_functor_lifetime, onecpt) {
  expect_factory_functor_lifetime<torsten::PMXOneCptModel, false>();
}

TEST(pmx_coupled_functor_lifetime, onecpt_with_data) {
  expect_factory_functor_lifetime<torsten::PMXOneCptModel, true>();
}

TEST(pmx_coupled_functor_lifetime, twocpt) {
  expect_factory_functor_lifetime<torsten::PMXTwoCptModel, false>();
}

TEST(pmx_coupled_functor_lifetime, twocpt_with_data) {
  expect_factory_functor_lifetime<torsten::PMXTwoCptModel, true>();
}

}  // namespace
