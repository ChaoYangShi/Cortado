#pragma once

#include <cstddef>
#include <limits>

#include <Eigen/Dense>

namespace cortado {

using Scalar = double;
using Index = std::size_t;

using Vec2 = Eigen::Matrix<Scalar, 2, 1>;
using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
using VecX = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
using Mat2 = Eigen::Matrix<Scalar, 2, 2>;
using Mat3 = Eigen::Matrix<Scalar, 3, 3>;
using MatX = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;

using Point2 = Vec2;

// A spacetime point packs the planar position (x, y) with a time coordinate t.
using Point3 = Vec3;

inline constexpr Scalar kEpsilon = 1.0e-9;
inline constexpr Scalar kInfinity = std::numeric_limits<Scalar>::infinity();
inline constexpr Scalar kPi = 3.141592653589793238462643383279502884;

enum class SolveStatus {
  kUnknown,
  kSuccess,
  kInfeasible,
  kUnbounded,
  kMaxIterations,
  kInvalidInput,
  kFailure
};

}  // namespace cortado
