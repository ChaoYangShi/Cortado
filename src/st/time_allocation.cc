#include <cortado/st/time_allocation.h>

#include <algorithm>
#include <cmath>

namespace cortado::st {
namespace {

// Forward sweep: tighten each time from its predecessor. dt must be at least the
// time needed to traverse the segment at v_max, and the waypoint cannot be
// reached before its window opens.
void ForwardSweep(std::vector<Scalar>* times,
                  const std::vector<Scalar>& dt_min,
                  const std::vector<TimeWindow>& windows) {
  std::vector<Scalar>& t = *times;
  t[0] = std::max(t[0], windows[0].lower);
  for (std::size_t i = 1; i < t.size(); ++i) {
    const Scalar earliest = t[i - 1] + dt_min[i - 1];
    t[i] = std::max({t[i], earliest, windows[i].lower});
  }
}

// Backward sweep: tighten each time from its successor. The waypoint cannot be
// reached after its window closes, and the predecessor must leave enough time to
// traverse the segment at v_max.
void BackwardSweep(std::vector<Scalar>* times,
                   const std::vector<Scalar>& dt_min,
                   const std::vector<TimeWindow>& windows) {
  std::vector<Scalar>& t = *times;
  const std::size_t n = t.size();
  t[n - 1] = std::min(t[n - 1], windows[n - 1].upper);
  for (std::size_t i = n - 1; i-- > 0;) {
    const Scalar latest = t[i + 1] - dt_min[i];
    t[i] = std::min({t[i], latest, windows[i].upper});
  }
}

// Enforce the maximum dwell per segment (cannot travel slower than v_min):
// dt_i <= dt_max_i. Applied as a forward tightening of the upper reach.
void EnforceMaxDwell(std::vector<Scalar>* times,
                     const std::vector<Scalar>& dt_max) {
  std::vector<Scalar>& t = *times;
  for (std::size_t i = 1; i < t.size(); ++i) {
    if (std::isfinite(dt_max[i - 1])) {
      t[i] = std::min(t[i], t[i - 1] + dt_max[i - 1]);
    }
  }
}

bool Feasible(const std::vector<Scalar>& times,
              const std::vector<TimeWindow>& windows,
              const std::vector<Scalar>& dt_min,
              Scalar eps) {
  for (std::size_t i = 0; i < times.size(); ++i) {
    if (times[i] + eps < windows[i].lower ||
        times[i] - eps > windows[i].upper) {
      return false;
    }
    if (i > 0 && times[i] + eps < times[i - 1] + dt_min[i - 1]) {
      return false;
    }
  }
  return true;
}

}  // namespace

TimeAllocationResult AllocateTime(const std::vector<Vec2>& waypoints,
                                  const std::vector<TimeWindow>& windows,
                                  const TimeAllocationOptions& options) {
  TimeAllocationResult result;
  if (waypoints.size() < 2 || waypoints.size() != windows.size() ||
      options.max_speed <= options.epsilon ||
      options.max_speed < options.min_speed) {
    result.status = SolveStatus::kInvalidInput;
    return result;
  }

  const std::size_t n = waypoints.size();
  std::vector<Scalar> lengths(n - 1, 0.0);
  std::vector<Scalar> dt_min(n - 1, 0.0);
  std::vector<Scalar> dt_max(n - 1, kInfinity);
  for (std::size_t i = 0; i + 1 < n; ++i) {
    lengths[i] = (waypoints[i + 1] - waypoints[i]).norm();
    dt_min[i] = lengths[i] / options.max_speed;
    if (options.min_speed > options.epsilon) {
      dt_max[i] = lengths[i] / options.min_speed;
    }
  }

  // Initial guess: cruise at the reference speed, clamped to the segment bounds.
  const Scalar cruise_speed =
      std::clamp(options.reference_speed,
                 std::max(options.min_speed, options.epsilon),
                 options.max_speed);
  std::vector<Scalar> times(n, 0.0);
  times[0] = windows[0].lower;
  for (std::size_t i = 0; i + 1 < n; ++i) {
    const Scalar nominal = lengths[i] / cruise_speed;
    times[i + 1] =
        times[i] + std::clamp(nominal, dt_min[i],
                              std::isfinite(dt_max[i]) ? dt_max[i] : nominal);
  }

  // Project onto the difference + box constraint set, then smooth, and repeat.
  for (result.iterations = 0; result.iterations < options.max_iterations;
       ++result.iterations) {
    std::vector<Scalar> previous = times;

    ForwardSweep(&times, dt_min, windows);
    BackwardSweep(&times, dt_min, windows);
    EnforceMaxDwell(&times, dt_max);
    ForwardSweep(&times, dt_min, windows);

    // Jerk-minimizing smoothing on interior times: pull each toward the mean of
    // its neighbors so the speed profile (and thus acceleration) stays gentle.
    // This is what turns a feasible allocation into a comfortable one and lets
    // wait/merge trade-offs settle smoothly.
    if (options.smoothing_weight > 0.0) {
      for (std::size_t i = 1; i + 1 < n; ++i) {
        const Scalar midpoint = 0.5 * (times[i - 1] + times[i + 1]);
        times[i] += options.smoothing_weight * (midpoint - times[i]);
      }
    }

    Scalar delta = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      delta = std::max(delta, std::abs(times[i] - previous[i]));
    }
    if (delta <= options.tolerance) {
      break;
    }
  }

  // Final consistency projection in case smoothing nudged a constraint.
  ForwardSweep(&times, dt_min, windows);
  BackwardSweep(&times, dt_min, windows);

  if (!Feasible(times, windows, dt_min, options.epsilon * 10.0)) {
    result.status = SolveStatus::kInfeasible;
    result.times = std::move(times);
    return result;
  }

  result.speeds.resize(n - 1, 0.0);
  for (std::size_t i = 0; i + 1 < n; ++i) {
    const Scalar dt = std::max(times[i + 1] - times[i], options.epsilon);
    result.speeds[i] = lengths[i] / dt;
  }
  result.status = SolveStatus::kSuccess;
  result.times = std::move(times);
  return result;
}

}  // namespace cortado::st
