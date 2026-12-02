#include <gtest/gtest.h>
#include <stan/math.hpp>
#include <stan/math/torsten/pmx_csda.hpp>
#include <test/unit/util.hpp>
#include <boost/range/numeric.hpp>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>
#include <complex>
#include <stdexcept>

struct ComplexStepDerivativeScalTest : public ::testing::Test {
  struct Fexp {
    template <typename T>
    inline T operator()(const T &theta, const std::vector<double> &x_r,
                        const std::vector<int> &x_i, std::ostream *msgs) const {
      return exp(theta) / sqrt(theta) - 0.5 * exp(theta) * pow(theta, -1.5);
    }
  };

  struct Fv {
    template <typename T>
    inline std::vector<T> operator()(const std::vector<T> &y,
                                     const std::vector<double> &x_r,
                                     const std::vector<int> &x_i,
                                     std::ostream *msgs) const {
      T x = boost::inner_product(y, y, y[0]);
      return std::vector<T>(y.size(), x);
    }
  };

  void SetUp() {}
  Fexp f;
  Fv fv;
  const std::vector<double> x_r;
  const std::vector<int> x_i;
  std::ostream *msgs = nullptr;
};

// FIXME: failed test

// TEST_F(ComplexStepDerivativeScalTest, func_exp_sqrt) {
//   using torsten::pk_csda;
//   using stan::math::var;

//   /* f near x = 0 has very large derivative */
//   var x = 0.01;
//   var y = pk_csda(f, x, x_r, x_i, 1.e-20, msgs);

//   ASSERT_FLOAT_EQ(y.val(), f(x.val(), x_r, x_i, msgs));

//   std::vector<stan::math::var> xv{x};
//   std::vector<double> g1, g;
//   var y1 = f(x, x_r, x_i, msgs);
//   stan::math::set_zero_all_adjoints();
//   y1.grad(xv, g1);
//   stan::math::set_zero_all_adjoints();
//   y.grad(xv, g);
//   ASSERT_FLOAT_EQ(g[0], g1[0]);
// }

// TEST_F(ComplexStepDerivativeScalTest, func_exp_sqrt_default_h) {
//   using torsten::pk_csda;
//   using stan::math::var;

//   /* f near x = 0 has very large derivative */
//   var x = 0.01;
//   var y = pk_csda(f, x, x_r, x_i, msgs);

//   ASSERT_FLOAT_EQ(y.val(), f(x.val(), x_r, x_i, msgs));

//   std::vector<stan::math::var> xv{x};
//   std::vector<double> g1, g;
//   var y1 = f(x, x_r, x_i, msgs);
//   stan::math::set_zero_all_adjoints();
//   y1.grad(xv, g1);
//   stan::math::set_zero_all_adjoints();
//   y.grad(xv, g);
//   ASSERT_FLOAT_EQ(g[0], g1[0]);
// }

TEST_F(ComplexStepDerivativeScalTest, directional_derivative) {
  using torsten::pk_csda;
  using namespace std::placeholders;
  const double h = 1.e-8;
  std::vector<double> y{1.0, 0.1, 2.0};
  std::vector<double> dy{0.0, -1.0, -1.0};
  std::vector<double> g = pk_csda(fv, y, dy, x_r, x_i, msgs);
  auto fvv = std::bind(fv, _1, x_r, x_i, msgs);
  std::vector<double> g1 = pk_csda(fvv, y, dy);
  std::vector<double> f1 = fv(y, x_r, x_i, msgs);  
  std::transform(y.begin(), y.end(), dy.begin(), y.begin(),
                 [&h](const double &x1, const double &x2) -> double {
                    return x1 + h * x2; });
  std::vector<double> f2 = fv(y, x_r, x_i, msgs);  
  for (size_t i = 0 ; i < y.size(); ++i) {
    EXPECT_FLOAT_EQ(g[i], (f2[i] - f1[i]) / h);
    EXPECT_FLOAT_EQ(g1[i], g[i]);
  }


}

TEST_F(ComplexStepDerivativeScalTest, scalar_chain_rule) {
  auto square = [](const auto& x, const std::vector<double>&,
                   const std::vector<int>&, std::ostream*) { return x * x; };
  for (double weight : {0.0, 1.0, 3.0, -2.0}) {
    stan::math::nested_rev_autodiff nested;
    stan::math::var x = 2.0;
    const auto y = torsten::pk_csda(square, x, x_r, x_i, 1e-20, msgs);
    EXPECT_DOUBLE_EQ(y.val(), 4.0);
    stan::math::var objective = weight * y + x;
    objective.grad();
    EXPECT_DOUBLE_EQ(x.adj(), 4.0 * weight + 1.0);
  }
}

TEST_F(ComplexStepDerivativeScalTest, composed_and_unused_scalar_results) {
  stan::math::nested_rev_autodiff nested;
  auto square = [](const auto& x, const std::vector<double>&,
                   const std::vector<int>&, std::ostream*) { return x * x; };
  stan::math::var x = 2.0;
  const auto unused = torsten::pk_csda(square, x, x_r, x_i, msgs);
  const auto inner = torsten::pk_csda(square, x, x_r, x_i, msgs);
  auto outer = torsten::pk_csda(square, inner, x_r, x_i, msgs);
  EXPECT_DOUBLE_EQ(outer.val(), 16.0);
  outer.grad();
  EXPECT_DOUBLE_EQ(x.adj(), 32.0);
  EXPECT_DOUBLE_EQ(unused.adj(), 0.0);
}

TEST_F(ComplexStepDerivativeScalTest, directional_derivative_output_size) {
  using cplx = std::complex<double>;
  const std::vector<double> y{2.0, 3.0}, dy{5.0, 7.0};
  for (size_t n : {0u, 1u, 2u, 4u}) {
    auto f = [n](const std::vector<cplx>& x) {
      std::vector<cplx> result(n);
      for (size_t i = 0; i < n; ++i) {
        result[i] = static_cast<double>(i + 1) * x[0] + x[1] * x[1];
      }
      return result;
    };
    auto f_data = [&](const std::vector<cplx>& x, const std::vector<double>&,
                      const std::vector<int>&, std::ostream*) { return f(x); };
    const auto g = torsten::pk_csda(f, y, dy);
    const auto g_data = torsten::pk_csda(f_data, y, dy, x_r, x_i, msgs);
    ASSERT_EQ(g.size(), n);
    ASSERT_EQ(g_data.size(), n);
    for (size_t i = 0; i < n; ++i) {
      EXPECT_NEAR(g[i], 5.0 * (i + 1) + 42.0, 1e-12);
      EXPECT_NEAR(g_data[i], 5.0 * (i + 1) + 42.0, 1e-12);
    }
  }
  EXPECT_EQ(y, (std::vector<double>{2.0, 3.0}));
  EXPECT_EQ(dy, (std::vector<double>{5.0, 7.0}));
}

TEST_F(ComplexStepDerivativeScalTest, directional_derivative_empty_input) {
  using cplx = std::complex<double>;
  auto f = [](const std::vector<cplx>&) { return std::vector<cplx>(3, 2.0); };
  auto f_data = [&](const std::vector<cplx>& x, const std::vector<double>&,
                    const std::vector<int>&, std::ostream*) { return f(x); };
  const std::vector<double> empty, expected(3, 0.0);
  EXPECT_EQ(torsten::pk_csda(f, empty, empty), expected);
  EXPECT_EQ(torsten::pk_csda(f_data, empty, empty, x_r, x_i, msgs), expected);
}

TEST_F(ComplexStepDerivativeScalTest, directional_derivative_input_size) {
  using cplx = std::complex<double>;
  int calls = 0;
  auto f = [&](const std::vector<cplx>& x) {
    ++calls;
    return x;
  };
  auto f_data = [&](const std::vector<cplx>& x, const std::vector<double>&,
                    const std::vector<int>&, std::ostream*) { return f(x); };
  const std::vector<double> y{2.0, 3.0};
  for (size_t n : {0u, 1u, 3u}) {
    const std::vector<double> dy(n, 1.0);
    EXPECT_THROW(torsten::pk_csda(f, y, dy), std::invalid_argument);
    EXPECT_THROW(torsten::pk_csda(f_data, y, dy, x_r, x_i, msgs),
                 std::invalid_argument);
  }
  EXPECT_EQ(calls, 0);
}
