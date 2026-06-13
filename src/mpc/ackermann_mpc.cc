#include <cortado/mpc/ackermann_mpc.h>

#include <algorithm>
#include <cmath>

namespace cortado::mpc {
namespace {

Scalar Clamp(Scalar value, Scalar lower, Scalar upper) {
  return std::min(std::max(value, lower), upper);
}

Scalar ClampSymmetric(Scalar value, Scalar limit) {
  if (!std::isfinite(limit) || limit < 0.0) {
    return value;
  }
  return Clamp(value, -limit, limit);
}

Scalar PositiveOr(Scalar value, Scalar fallback) {
  return value > kEpsilon && std::isfinite(value) ? value : fallback;
}

Scalar ReferenceTime(const gcs::Trajectory& reference, std::size_t index) {
  if (reference.time.size() == reference.points.size()) {
    return reference.time[index];
  }
  return static_cast<Scalar>(index);
}

std::size_t NearestReferenceIndex(const gcs::Trajectory& reference,
                                  const Vec2& point,
                                  std::size_t start_index = 0) {
  if (reference.points.empty()) {
    return 0;
  }

  Scalar best_distance = kInfinity;
  std::size_t best = std::min(start_index, reference.points.size() - 1);
  for (std::size_t i = best; i < reference.points.size(); ++i) {
    const Scalar distance = (reference.points[i] - point).squaredNorm();
    if (distance < best_distance) {
      best_distance = distance;
      best = i;
    }
  }
  return best;
}

std::size_t LookaheadReferenceIndex(const gcs::Trajectory& reference,
                                    std::size_t nearest,
                                    Scalar lookahead) {
  if (reference.points.empty()) {
    return 0;
  }

  const Scalar start_time = ReferenceTime(reference, nearest);
  for (std::size_t i = nearest; i < reference.points.size(); ++i) {
    if (ReferenceTime(reference, i) - start_time >= lookahead) {
      return i;
    }
  }
  return reference.points.size() - 1;
}

Vec2 ReferenceDirection(const gcs::Trajectory& reference, std::size_t index) {
  if (reference.points.size() < 2) {
    return Vec2(1.0, 0.0);
  }
  if (index + 1 < reference.points.size()) {
    const Vec2 delta = reference.points[index + 1] - reference.points[index];
    if (delta.norm() > kEpsilon) {
      return delta.normalized();
    }
  }
  if (index > 0) {
    const Vec2 delta = reference.points[index] - reference.points[index - 1];
    if (delta.norm() > kEpsilon) {
      return delta.normalized();
    }
  }
  return Vec2(1.0, 0.0);
}

Scalar ReferenceSpeed(const gcs::Trajectory& reference,
                      std::size_t index,
                      Scalar fallback) {
  if (reference.points.size() < 2) {
    return fallback;
  }
  const std::size_t next = std::min(index + 1, reference.points.size() - 1);
  const std::size_t prev = next > 0 ? next - 1 : next;
  if (next == prev) {
    return fallback;
  }
  const Scalar dt = std::max(ReferenceTime(reference, next) -
                                 ReferenceTime(reference, prev),
                             kEpsilon);
  const Scalar speed = (reference.points[next] - reference.points[prev]).norm() / dt;
  return std::isfinite(speed) && speed > kEpsilon ? speed : fallback;
}

bool StateIsFinite(const AckermannState& state) {
  return std::isfinite(state.x) && std::isfinite(state.y) &&
         std::isfinite(state.heading) && std::isfinite(state.speed) &&
         std::isfinite(state.steering);
}

}  // namespace

Scalar normalizeAngle(Scalar angle) {
  while (angle > kPi) {
    angle -= 2.0 * kPi;
  }
  while (angle < -kPi) {
    angle += 2.0 * kPi;
  }
  return angle;
}

Vec2 position(const AckermannState& state) {
  return Vec2(state.x, state.y);
}

AckermannMpc::AckermannMpc(AckermannMpcOptions options)
    : options_(options) {}

void AckermannMpc::setOptions(const AckermannMpcOptions& options) {
  options_ = options;
}

const AckermannMpcOptions& AckermannMpc::options() const {
  return options_;
}

AckermannState AckermannMpc::step(const AckermannState& state,
                                  const AckermannControl& control) const {
  const Scalar dt = PositiveOr(options_.dt, 0.1);
  const Scalar wheelbase = PositiveOr(options_.wheelbase, 2.7);

  AckermannState next = state;
  const Scalar acceleration =
      Clamp(control.acceleration, -options_.max_deceleration,
            options_.max_acceleration);
  const Scalar steering_rate =
      ClampSymmetric(control.steering_rate, options_.max_steering_rate);

  next.speed = Clamp(state.speed + acceleration * dt, options_.min_speed,
                     options_.max_speed);
  next.steering =
      ClampSymmetric(state.steering + steering_rate * dt, options_.max_steering);

  Scalar yaw_rate = next.speed * std::tan(next.steering) / wheelbase;
  yaw_rate = ClampSymmetric(yaw_rate, options_.max_yaw_rate);
  next.heading = normalizeAngle(state.heading + yaw_rate * dt);
  next.x = state.x + next.speed * std::cos(next.heading) * dt;
  next.y = state.y + next.speed * std::sin(next.heading) * dt;
  return next;
}

AckermannMpcResult AckermannMpc::solve(
    const AckermannState& initial_state,
    const gcs::Trajectory& reference) const {
  AckermannMpcResult result;
  if (!StateIsFinite(initial_state) || reference.points.empty() ||
      options_.dt <= 0.0 || options_.horizon_steps == 0 ||
      options_.wheelbase <= kEpsilon || options_.max_speed < options_.min_speed ||
      options_.max_acceleration < 0.0 || options_.max_deceleration < 0.0 ||
      options_.max_steering < 0.0 || options_.max_steering_rate < 0.0) {
    result.status = SolveStatus::kInvalidInput;
    return result;
  }

  result.trajectory.states.reserve(options_.horizon_steps + 1);
  result.trajectory.controls.reserve(options_.horizon_steps);
  result.trajectory.time.reserve(options_.horizon_steps + 1);
  result.trajectory.states.push_back(initial_state);
  result.trajectory.time.push_back(0.0);

  AckermannState state = initial_state;
  std::size_t nearest = 0;
  Scalar accumulated_error = 0.0;

  for (std::size_t k = 0; k < options_.horizon_steps; ++k) {
    nearest = NearestReferenceIndex(reference, position(state), nearest);
    const std::size_t target_index =
        LookaheadReferenceIndex(reference, nearest, options_.lookahead_time);
    Vec2 target = reference.points[target_index];

    if (options_.forward_direction.squaredNorm() > kEpsilon * kEpsilon &&
        options_.progress_direction_weight > 0.0) {
      const Vec2 direction = options_.forward_direction.normalized();
      const Scalar deficit = direction.dot(target - position(state));
      if (deficit < 0.0) {
        target += -deficit * options_.progress_direction_weight * direction;
      }
    }

    const Vec2 error = target - position(state);
    const Vec2 path_direction = ReferenceDirection(reference, target_index);
    const Scalar tangent_heading =
        std::atan2(path_direction.y(), path_direction.x());
    // Cross-track error is measured at the NEAREST reference point, not at the
    // far lookahead target. Forming the cross product with the lookahead error
    // leaks its (large) longitudinal component -path_dir.y*error.x into the
    // lateral term whenever the path is tilted -- e.g. mid lane-change -- which
    // can overwhelm and flip the true lateral sign, steering the ego the wrong
    // way. The nearest point has near-zero longitudinal error by construction,
    // so its cross-track is clean. The lookahead target still drives the tangent
    // heading feed-forward above (curve preview); only the corrective term is
    // moved to the nearest point.
    const Vec2 nearest_point = reference.points[nearest];
    const Vec2 nearest_direction = ReferenceDirection(reference, nearest);
    const Vec2 nearest_error = nearest_point - position(state);
    const Scalar lateral_error = nearest_direction.x() * nearest_error.y() -
                                 nearest_direction.y() * nearest_error.x();
    const Scalar longitudinal_error = path_direction.dot(error);
    const Scalar target_heading =
        tangent_heading +
        std::atan2(options_.position_gain * lateral_error,
                   std::max(options_.lookahead_time, Scalar{1.0}));
    const Scalar heading_error = normalizeAngle(target_heading - state.heading);
    const Scalar reference_speed =
        std::min(options_.max_speed,
                 std::max(options_.min_speed,
                          std::max(options_.reference_speed,
                                   ReferenceSpeed(reference, nearest,
                                                  options_.reference_speed))));

    const Scalar desired_yaw_rate = options_.heading_gain * heading_error;
    const Scalar desired_steering =
        std::atan2(options_.wheelbase * desired_yaw_rate,
                   std::max(std::abs(state.speed), Scalar{0.2}));
    const Scalar steering_rate_command =
        options_.speed_gain *
        ClampSymmetric(desired_steering - state.steering, options_.max_steering);

    Scalar acceleration =
        options_.speed_gain * (reference_speed - state.speed) +
        options_.position_gain * std::max<Scalar>(0.0, longitudinal_error);
    if (std::abs(heading_error) > kPi / 3.0) {
      acceleration -= options_.speed_gain * state.speed;
    }

    AckermannControl control;
    control.acceleration =
        Clamp(acceleration, -options_.max_deceleration, options_.max_acceleration);
    control.steering_rate =
        ClampSymmetric(steering_rate_command, options_.max_steering_rate);

    state = step(state, control);
    accumulated_error += (position(state) - target).norm();
    result.trajectory.controls.push_back(control);
    result.trajectory.states.push_back(state);
    result.trajectory.time.push_back(static_cast<Scalar>(k + 1) * options_.dt);
  }

  result.status = SolveStatus::kSuccess;
  result.tracking_error =
      accumulated_error / static_cast<Scalar>(options_.horizon_steps);
  return result;
}

}  // namespace cortado::mpc
