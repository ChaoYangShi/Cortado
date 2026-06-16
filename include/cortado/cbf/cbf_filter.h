#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <cortado/core/types.h>
#include <cortado/gcs/solver.h>
#include <cortado/geometry/half_space.h>
#include <cortado/geometry/polygon.h>
#include <cortado/st/relative_transform.h>

namespace cortado::cbf {

enum class DynamicsModel {
  kSingleIntegrator2D,
  kDoubleIntegrator2D,
  kAckermannKinematic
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
  Scalar wheelbase = 2.7;
  Scalar min_speed = 0.0;
  Scalar max_speed = kInfinity;
  Scalar max_acceleration = 3.0;
  Scalar max_deceleration = 5.0;
  Scalar max_steering = 0.55;
  Scalar max_steering_rate = 0.6;
  Scalar ackermann_linearization_epsilon = 1.0e-4;
  Scalar epsilon = kEpsilon;
  std::size_t projection_iterations = 16;
};

struct RobotState {
  Vec2 position = Vec2::Zero();
  Vec2 velocity = Vec2::Zero();
};

struct AckermannRobotState {
  Scalar x = 0.0;
  Scalar y = 0.0;
  Scalar heading = 0.0;
  Scalar speed = 0.0;
  Scalar steering = 0.0;
};

struct AckermannControl {
  Scalar acceleration = 0.0;
  Scalar steering_rate = 0.0;
};

struct CbfResult {
  SolveStatus status = SolveStatus::kUnknown;
  Vec2 control = Vec2::Zero();
  std::vector<CbfConstraint> active_constraints;
  Scalar min_barrier_value = kInfinity;
};

struct AckermannCbfResult {
  SolveStatus status = SolveStatus::kUnknown;
  AckermannControl control;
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

  // Time-varying corridor walls in absolute spacetime form (from the ST
  // planner). At control time they are sliced into ordinary 2D half-spaces, so
  // the safety filter tracks a moving safe corridor as time advances.
  void setSpacetimeWalls(std::vector<st::SpacetimeHalfSpace> walls);
  void clearSpacetimeWalls();
  const std::vector<st::SpacetimeHalfSpace>& spacetimeWalls() const;

  CbfResult filter(const RobotState& state, const Vec2& nominal_control) const;
  // Filter against the static constraints plus the spacetime corridor walls
  // evaluated at absolute time `time`.
  CbfResult filterAtTime(const RobotState& state,
                         const Vec2& nominal_control,
                         Scalar time) const;
  AckermannCbfResult filterAckermann(
      const AckermannRobotState& state,
      const AckermannControl& nominal_control,
      Scalar time = 0.0) const;
  CbfResult filterTrajectory(const RobotState& state,
                             const gcs::Trajectory& trajectory,
                             Scalar time) const;

  Scalar barrierValue(const RobotState& state,
                      const geometry::HalfSpace& half_space) const;
  std::vector<CbfConstraint> buildConstraints(const RobotState& state) const;
  std::vector<CbfConstraint> buildAckermannConstraints(
      const AckermannRobotState& state,
      const AckermannControl& linearization_control = AckermannControl{},
      Scalar time = 0.0) const;
  TrajectoryCommand nominalControlFromTrajectory(
      const RobotState& state,
      const gcs::Trajectory& trajectory,
      Scalar time) const;
  AckermannRobotState predictAckermann(
      const AckermannRobotState& state,
      const AckermannControl& control) const;

 private:
  CbfOptions options_;
  std::vector<geometry::Polygon> obstacles_;
  std::optional<geometry::Polygon> safe_region_;
  std::vector<st::SpacetimeHalfSpace> spacetime_walls_;
};

}  // namespace cortado::cbf
