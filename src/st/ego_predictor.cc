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

}  // namespace cortado::st
