#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <cortado/core/types.h>
#include <cortado/gcs/solver.h>
#include <cortado/geometry/half_space.h>
#include <cortado/geometry/polygon.h>

namespace cortado::cbf {

enum class DynamicsModel {
  kSingleIntegrator2D,
  kDoubleIntegrator2D
};

// Linear control constraint in the form a.dot(u) <= b.
struct CbfConstraint {
  VecX a;
  Scalar b = 0.0;
};

struct CbfOptions {
  DynamicsModel model = DynamicsModel::kDoubleIntegrator2D;
  Scalar dt = 0.01;
  Scalar alpha_1 = 2.0;
  Scalar alpha_2 = 2.0;
  Scalar position_gain = 4.0;
  Scalar velocity_gain = 2.0;
  Scalar max_velocity = kInfinity;
  Scalar max_control = kInfinity;
  Scalar epsilon = kEpsilon;
  std::size_t projection_iterations = 16;
};

struct RobotState {
  Vec2 position = Vec2::Zero();
  Vec2 velocity = Vec2::Zero();
};

struct CbfResult {
  SolveStatus status = SolveStatus::kUnknown;
  Vec2 control = Vec2::Zero();
  std::vector<CbfConstraint> active_constraints;
  Scalar min_barrier_value = kInfinity;
};

struct TrajectoryCommand {
  SolveStatus status = SolveStatus::kUnknown;
  Vec2 target_position = Vec2::Zero();
  Vec2 target_velocity = Vec2::Zero();
  Vec2 nominal_control = Vec2::Zero();
  std::size_t segment_index = 0;
};

class CbfFilter {
 public:
  explicit CbfFilter(CbfOptions options = CbfOptions{});

  void setOptions(const CbfOptions& options);
  const CbfOptions& options() const;

  void setObstacles(std::vector<geometry::Polygon> obstacles);
  const std::vector<geometry::Polygon>& obstacles() const;

  void setSafeRegion(const geometry::Polygon& region);
  void clearSafeRegion();
  const std::optional<geometry::Polygon>& safeRegion() const;

  CbfResult filter(const RobotState& state, const Vec2& nominal_control) const;
  CbfResult filterTrajectory(const RobotState& state,
                             const gcs::Trajectory& trajectory,
                             Scalar time) const;

  Scalar barrierValue(const RobotState& state,
                      const geometry::HalfSpace& half_space) const;
  std::vector<CbfConstraint> buildConstraints(const RobotState& state) const;
  TrajectoryCommand nominalControlFromTrajectory(
      const RobotState& state,
      const gcs::Trajectory& trajectory,
      Scalar time) const;

 private:
  CbfOptions options_;
  std::vector<geometry::Polygon> obstacles_;
  std::optional<geometry::Polygon> safe_region_;
};

}  // namespace cortado::cbf
