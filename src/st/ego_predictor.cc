#include <cortado/st/ego_predictor.h>

#include <algorithm>
#include <cmath>

namespace cortado::st {
namespace {

// Smoothstep (3t^2 - 2t^3): C1-continuous ease from 0 to 1 over [0, 1]. Used to
// sketch the lateral lane transition without a velocity discontinuity at the
// endpoints. Clamped outside the unit interval.
Scalar SmoothStep(Scalar u) {
  const Scalar c = std::clamp(u, Scalar{0.0}, Scalar{1.0});
  return c * c * (3.0 - 2.0 * c);
}

}  // namespace

EgoPrediction PredictEgoKinematic(const EgoPredictionOptions& options) {
  EgoPrediction prediction;
  const Scalar eps = kEpsilon;

  Vec2 axis = options.travel_direction;
  const Scalar axis_norm = axis.norm();
  if (axis_norm <= eps || !axis.allFinite() ||
      options.horizon < 0.0 || options.dt <= 0.0) {
    return prediction;  // Invalid: leave empty (EgoPrediction::isValid false).
  }
  axis /= axis_norm;
  const Vec2 lateral(-axis.y(), axis.x());

  // Decompose the start position into longitudinal / lateral coordinates so the
  // two axes can be integrated independently.
  const Scalar start_s = axis.dot(options.start_position);
  const Scalar start_q = lateral.dot(options.start_position);
  const Scalar target_q = options.command.target_lateral;
  const Scalar transition =
      std::max(options.command.lateral_transition_time, eps);

  const std::size_t steps =
      static_cast<std::size_t>(std::floor(options.horizon / options.dt)) + 1;
  prediction.positions.reserve(steps);
  prediction.times.reserve(steps);

  for (std::size_t i = 0; i < steps; ++i) {
    const Scalar tau =
        std::min(options.horizon, static_cast<Scalar>(i) * options.dt);

    // Longitudinal: uniform-acceleration forward integration, clamped so a
    // decelerating profile never reverses along the lane.
    const Scalar speed = std::max(
        Scalar{0.0}, options.initial_speed +
                         options.longitudinal_acceleration * tau);
    Scalar s = start_s + options.initial_speed * tau +
               0.5 * options.longitudinal_acceleration * tau * tau;
    if (speed <= 0.0) {
      // Past the stopping time the position holds (no backward creep).
      const Scalar t_stop = options.initial_speed > 0.0
                                ? options.initial_speed /
                                      std::max(-options.longitudinal_acceleration,
                                               eps)
                                : 0.0;
      s = start_s + options.initial_speed * t_stop +
          0.5 * options.longitudinal_acceleration * t_stop * t_stop;
    }

    // Lateral: smoothstep transition toward the commanded target lane.
    const Scalar q =
        start_q + (target_q - start_q) * SmoothStep(tau / transition);

    prediction.positions.push_back(s * axis + q * lateral);
    prediction.times.push_back(options.t0 + tau);
  }

  return prediction;
}

EgoPrediction WarmStartFromTrajectory(const gcs::Trajectory& previous,
                                      Scalar t0,
                                      Scalar horizon,
                                      Scalar dt) {
  EgoPrediction prediction;
  const Scalar eps = kEpsilon;
  const std::vector<Vec2>& pts = previous.points;
  const std::vector<Scalar>& tms = previous.time;

  // Need at least two stamped points to define a terminal velocity for the
  // kinematic tail extension; otherwise signal the caller to cold-start.
  if (pts.size() < 2 || pts.size() != tms.size() || horizon < 0.0 || dt <= 0.0) {
    return prediction;
  }
  for (std::size_t i = 0; i < pts.size(); ++i) {
    if (!pts[i].allFinite() || !std::isfinite(tms[i]) ||
        (i > 0 && tms[i] + eps < tms[i - 1])) {
      return prediction;
    }
  }

  // Terminal velocity from the last finite-duration segment, for extrapolating
  // the tail beyond the previous horizon.
  const std::size_t n = pts.size();
  const Scalar tail_span = std::max(tms[n - 1] - tms[n - 2], eps);
  const Vec2 tail_velocity = (pts[n - 1] - pts[n - 2]) / tail_span;

  const std::size_t steps =
      static_cast<std::size_t>(std::floor(horizon / dt)) + 1;
  prediction.positions.reserve(steps);
  prediction.times.reserve(steps);

  for (std::size_t i = 0; i < steps; ++i) {
    const Scalar t = t0 + std::min(horizon, static_cast<Scalar>(i) * dt);
    Vec2 position;
    if (t <= tms.front()) {
      position = pts.front();
    } else if (t >= tms.back()) {
      // Roll past the previous horizon: extend at the terminal velocity.
      position = pts.back() + tail_velocity * (t - tms.back());
    } else {
      // Interpolate by absolute time -- exact at the previous sample points, so
      // the overlap region is reproduced without drift.
      std::size_t j = 1;
      while (j < tms.size() && t > tms[j]) {
        ++j;
      }
      const Scalar span = std::max(tms[j] - tms[j - 1], eps);
      const Scalar ratio = (t - tms[j - 1]) / span;
      position = pts[j - 1] + ratio * (pts[j] - pts[j - 1]);
    }
    prediction.positions.push_back(position);
    prediction.times.push_back(t);
  }

  return prediction;
}

EgoPrediction WarmStartSeed(const gcs::Trajectory& previous,
                            const WarmStartOptions& options) {
  // Roll the previous plan forward by roll_dt using the drift-free primitive.
  // It samples at t0 + k*dt; we pass roll_dt as t0 so the window advances, then
  // rebase the times back to the relative clock [0, horizon] below.
  EgoPrediction rolled = WarmStartFromTrajectory(
      previous, options.roll_dt, options.horizon, options.dt);
  if (!rolled.isValid() || rolled.positions.size() < 2) {
    return EgoPrediction{};  // Signal the caller to cold-start.
  }

  const Scalar eps = kEpsilon;
  Vec2 axis = options.travel_direction;
  const Scalar axis_norm = axis.norm();
  if (axis_norm <= eps || !axis.allFinite()) {
    return EgoPrediction{};
  }
  axis /= axis_norm;
  const Vec2 lateral(-axis.y(), axis.x());

  // Longitudinal pin: shift the rolled profile so its first sample sits at the
  // ego's current longitudinal coordinate, absorbing tracking lag ALONG the
  // lane only. Crucially we do NOT rigidly shift the lateral component -- doing
  // so would drag the tail off the target lane whenever the ego lags the seed
  // laterally, which is exactly what made a partial lane change collapse.
  const Scalar ego_s = axis.dot(options.ego_position);
  const Scalar ego_q = lateral.dot(options.ego_position);
  const Scalar long_shift = ego_s - axis.dot(rolled.positions.front());

  const Scalar target_q = options.command.target_lateral;
  const Scalar transition =
      std::max(options.command.lateral_transition_time, eps);

  EgoPrediction seed;
  const std::size_t n = rolled.positions.size();
  seed.positions.reserve(n);
  seed.times.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    // Rebase to the relative clock: the rolled sample at absolute time
    // (roll_dt + tau) becomes the seed sample at tau in [0, horizon].
    const Scalar tau = std::max(Scalar{0.0}, rolled.times[i] - options.roll_dt);
    const Scalar s = axis.dot(rolled.positions[i]) + long_shift;
    // Lateral re-sketched fresh toward the commanded lane: self-correcting, so
    // the seed always carries the target-lane intent (架构: warm-start biases
    // toward the target lane). The GCS time allocation still decides the actual
    // merge timing downstream.
    const Scalar q = ego_q + (target_q - ego_q) * SmoothStep(tau / transition);
    seed.positions.push_back(s * axis + q * lateral);
    seed.times.push_back(tau);
  }
  return seed;
}

gcs::Trajectory ShadowBrakeTrajectory(const ShadowBrakeOptions& options) {
  gcs::Trajectory trajectory;
  const Scalar eps = kEpsilon;

  Vec2 axis = options.travel_direction;
  const Scalar axis_norm = axis.norm();
  if (axis_norm <= eps || !axis.allFinite() || options.horizon < 0.0 ||
      options.dt <= 0.0 || !options.ego_position.allFinite()) {
    return trajectory;  // Invalid: leave empty (points.size() < 2).
  }
  axis /= axis_norm;
  const Vec2 lateral(-axis.y(), axis.x());

  const Scalar start_s = axis.dot(options.ego_position);
  const Scalar start_q = lateral.dot(options.ego_position);
  const Scalar target_q = options.lane_center_lateral;
  const Scalar decel = std::max(options.deceleration, eps);
  const Scalar v0 = std::max(options.initial_speed, Scalar{0.0});
  // Time to come to a full stop under the constant brake; past it the position
  // holds (no backward creep along the lane).
  const Scalar t_stop = v0 / decel;
  const Scalar settle = std::max(options.lateral_settle_time, eps);

  const std::size_t steps =
      static_cast<std::size_t>(std::floor(options.horizon / options.dt)) + 1;
  trajectory.points.reserve(steps);
  trajectory.time.reserve(steps);

  for (std::size_t i = 0; i < steps; ++i) {
    const Scalar tau =
        std::min(options.horizon, static_cast<Scalar>(i) * options.dt);

    // Longitudinal: decelerate at -decel, clamped at the stop point.
    const Scalar tb = std::min(tau, t_stop);
    const Scalar s = start_s + v0 * tb - 0.5 * decel * tb * tb;

    // Lateral: smoothstep back to the locked lane center.
    const Scalar q =
        start_q + (target_q - start_q) * SmoothStep(tau / settle);

    trajectory.points.push_back(s * axis + q * lateral);
    trajectory.time.push_back(options.t0 + tau);
  }

  return trajectory;
}

}  // namespace cortado::st
