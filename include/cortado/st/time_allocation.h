#pragma once

#include <vector>

#include <cortado/core/types.h>

namespace cortado::st {

// Per-waypoint feasible passing-time window, derived from the time extents of
// the spacetime prisms the path threads through.
struct TimeWindow {
  Scalar lower = 0.0;
  Scalar upper = kInfinity;
};

struct TimeAllocationOptions {
  Scalar min_speed = 0.0;          // Lower speed bound (v_min).
  Scalar max_speed = 20.0;         // Upper speed bound (v_max).
  Scalar reference_speed = 6.0;    // Cruise speed for the initial guess.
  Scalar smoothing_weight = 0.5;   // Jerk-minimizing smoothing strength [0,1).
  std::size_t max_iterations = 64;
  Scalar tolerance = 1.0e-6;
  Scalar epsilon = kEpsilon;
};

struct TimeAllocationResult {
  SolveStatus status = SolveStatus::kUnknown;
  std::vector<Scalar> times;   // Monotonic passing time at each waypoint.
  std::vector<Scalar> speeds;  // Resulting average speed on each segment.
  std::size_t iterations = 0;
};

// Flexible time allocation over a fixed spatial path. The waypoint geometry is
// frozen (it comes out of the ST-GCS search); only the passing time at each
// waypoint is free. The solver finds monotonic times that lie inside each
// waypoint's window and respect the speed interval per segment
// (L_i / v_max <= dt_i <= L_i / v_min), while a jerk-minimizing smoothing step
// shapes a comfortable speed profile. Gaming behaviors such as
// "decelerate-and-wait" versus "accelerate-to-merge" emerge from the interplay
// between the windows and the speed bounds rather than from explicit rules.
//
// Implemented with lightweight Eigen-friendly forward/backward difference-
// constraint sweeps plus smoothing -- no external QP dependency.
TimeAllocationResult AllocateTime(const std::vector<Vec2>& waypoints,
                                  const std::vector<TimeWindow>& windows,
                                  const TimeAllocationOptions& options =
                                      TimeAllocationOptions{});

}  // namespace cortado::st
