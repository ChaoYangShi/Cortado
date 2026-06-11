#pragma once

#include <vector>

#include <cortado/core/types.h>
#include <cortado/gcs/solver.h>

namespace cortado::mpc {

struct AckermannState {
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

struct AckermannMpcOptions {
  Scalar dt = 0.1;
  std::size_t horizon_steps = 20;
  Scalar wheelbase = 2.7;
  Scalar max_speed = 20.0;
  Scalar min_speed = 0.0;
  Scalar max_acceleration = 3.0;
  Scalar max_deceleration = 5.0;
  Scalar max_steering = 0.55;
  Scalar max_steering_rate = 0.6;
  Scalar max_yaw_rate = kInfinity;
  Scalar position_gain = 1.8;
  Scalar heading_gain = 3.0;
  Scalar speed_gain = 1.2;
  Scalar lookahead_time = 0.4;
  Scalar reference_speed = 6.0;
  Scalar progress_direction_weight = 0.0;
  Vec2 forward_direction = Vec2::Zero();
};

struct AckermannTrajectory {
  std::vector<AckermannState> states;
  std::vector<AckermannControl> controls;
  std::vector<Scalar> time;
};

struct AckermannMpcResult {
  SolveStatus status = SolveStatus::kUnknown;
  AckermannTrajectory trajectory;
  Scalar tracking_error = kInfinity;
};

class AckermannMpc {
 public:
  explicit AckermannMpc(AckermannMpcOptions options = AckermannMpcOptions{});

  void setOptions(const AckermannMpcOptions& options);
  const AckermannMpcOptions& options() const;

  AckermannMpcResult solve(const AckermannState& initial_state,
                           const gcs::Trajectory& reference) const;

  AckermannState step(const AckermannState& state,
                      const AckermannControl& control) const;

 private:
  AckermannMpcOptions options_;
};

Scalar normalizeAngle(Scalar angle);
Vec2 position(const AckermannState& state);

}  // namespace cortado::mpc
