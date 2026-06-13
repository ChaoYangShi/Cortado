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

}  // namespace cortado::st
