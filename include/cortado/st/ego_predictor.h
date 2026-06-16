#pragma once

#include <vector>

#include <cortado/core/types.h>
#include <cortado/gcs/solver.h>
#include <cortado/st/corridor_builder.h>

namespace cortado::st {

// Topological command handed down by the upper behavior-planning layer. The
// algorithm layer does NOT decide whether to overtake or follow -- it receives
// an intent (e.g. "change to the left lane and pass") and realizes it. See
// 算法架构.md section 1.
struct ManeuverCommand {
  // Lateral coordinate of the target lane center the maneuver commits to. For a
  // lane-keep this equals the current lateral position; for an overtake it is
  // the passing lane center.
  Scalar target_lateral = 0.0;
  // Nominal duration over which the lateral transition to the target lane is
  // sketched in the warm-start. This is only an initial guess -- the actual
  // lane-change timing emerges from the GCS time allocation downstream, not
  // from any rule here.
  Scalar lateral_transition_time = 2.0;
};

// Configuration for the kinematic warm-start predictor. The warm-start is a
// constant / uniform-acceleration forward integration (cold start), biased
// toward the commanded target lane so the seed lands in the correct homotopy
// class. No obstacle sensing, no following/yielding decision -- those belong to
// the upper layer and to the GCS search respectively.
struct EgoPredictionOptions {
  Vec2 start_position = Vec2::Zero();      // Ego position at t0.
  Vec2 travel_direction = Vec2::UnitX();   // Lane heading (normalized inside).
  Scalar initial_speed = 0.0;              // Longitudinal speed at t0.
  Scalar longitudinal_acceleration = 0.0;  // Uniform accel along the lane.
  Scalar t0 = 0.0;                         // Absolute reference time.
  Scalar horizon = 7.0;                    // Prediction window (seconds).
  Scalar dt = 0.25;                        // Sampling step.

  ManeuverCommand command;                 // Upper-layer topological intent.
};

// Build an ego warm-start that realizes the upper layer's topological command.
// Longitudinally the ego integrates a constant / uniform-acceleration profile
// along `travel_direction`; laterally it transitions smoothly (smoothstep) from
// its start offset to the commanded target lane over lateral_transition_time.
// Because the seed is biased toward the target lane from the outset, the
// per-slice convex inflation lands in the commanded homotopy class (e.g. the
// passing lane) rather than colliding with a slower leader. The precise timing
// of the maneuver -- decelerate-and-wait versus accelerate-and-merge -- is left
// to emerge from the spacetime GCS time allocation, not decided here.
EgoPrediction PredictEgoKinematic(const EgoPredictionOptions& options);

// Rolling warm-start: reuse the previous frame's planned reference trajectory
// as this frame's ego prediction origin (算法架构.md section 1, steady state).
// The previous plan (absolute positions with physical time stamps) is resampled
// at this frame's slice times t0 + k*dt; samples inside the previous trajectory
// span are interpolated -- and reproduced exactly at the prior sample points, so
// no drift accumulates across frames (the engineering pitfall called out in the
// architecture notes) -- while the tail beyond the previous horizon is extended
// kinematically from the trajectory's terminal velocity, keeping the prediction
// window a full `horizon` long as it rolls forward.
//
// Returns an empty (invalid) prediction when the previous trajectory is too
// short to define a velocity; callers should then fall back to the cold-start
// PredictEgoKinematic.
EgoPrediction WarmStartFromTrajectory(const gcs::Trajectory& previous,
                                      Scalar t0,
                                      Scalar horizon,
                                      Scalar dt);

// Options for the high-level rolling warm-start seed builder. Bundles the
// rolling primitive above with the relative-frame bookkeeping that the planner
// requires of a seed, so callers never thread absolute time or hand-rebase.
struct WarmStartOptions {
  Vec2 ego_position = Vec2::Zero();       // True current ego position (pin anchor).
  Vec2 travel_direction = Vec2::UnitX();  // Lane heading (normalized inside).
  Scalar roll_dt = 0.0;                   // Real time elapsed since the last plan.
  Scalar horizon = 7.0;                   // Prediction window (seconds).
  Scalar dt = 0.25;                       // Sampling step.
  ManeuverCommand command;                // Upper-layer topological intent.
};

// High-level rolling warm-start seed. Decomposes the seed along the lane axis so
// each axis carries the right kind of information:
//   * Longitudinal -- the previous plan rolled forward by roll_dt, with its
//     first sample pinned to the ego's current longitudinal coordinate. This
//     preserves the GCS-allocated speed/timing profile (the wait-vs-accelerate
//     merge game lives here) while absorbing tracking lag along the lane.
//   * Lateral -- re-sketched every frame from the ego's current lateral offset
//     toward command.target_lateral via smoothstep. The lateral axis encodes
//     only the homotopy class (which lane), which the upper-layer command fixes;
//     rolling the old lateral shape instead lets a partial lane change collapse
//     because the seed forgets the target. Re-asserting the target each frame is
//     self-correcting -- the seed always aims at the commanded lane.
// Times are rebased to the planner's relative clock [0, horizon] (t0 = 0).
// Returns an empty (invalid) prediction when the previous trajectory is too
// short; callers should then cold-start with PredictEgoKinematic.
EgoPrediction WarmStartSeed(const gcs::Trajectory& previous,
                            const WarmStartOptions& options);

// Options for the §5 shadow brake trajectory: the background safety fall-back
// that the controller switches to with zero latency when the ST-GCS reports the
// corridor infeasible (a topological dead-lock). It is a pure kinematic
// strong-brake-to-stop along the locked current lane center -- it does NOT sense
// obstacles or plan; physical safety against intruders is the CBF backstop's
// job. See 算法架构.md section 5.
struct ShadowBrakeOptions {
  Vec2 ego_position = Vec2::Zero();        // True current ego position.
  Vec2 travel_direction = Vec2::UnitX();   // Lane heading (normalized inside).
  Scalar initial_speed = 0.0;              // Longitudinal speed at t0.
  Scalar lane_center_lateral = 0.0;        // Locked current lane center (lateral).
  Scalar deceleration = 5.0;               // Strong brake magnitude (m/s^2, >0).
  Scalar lateral_settle_time = 1.0;        // Smoothstep return-to-center window (s).
  Scalar t0 = 0.0;                         // Absolute reference time.
  Scalar horizon = 7.0;                    // Trajectory window (seconds).
  Scalar dt = 0.25;                        // Sampling step.
};

// Build the shadow brake trajectory directly in the ABSOLUTE frame with physical
// time stamps, ready for the MPC tracker. Longitudinally the ego decelerates at
// -deceleration and HOLDS at the stop point (never reverses); laterally it eases
// (smoothstep) back to the locked lane center over lateral_settle_time. Returns
// an empty (invalid: points.size() < 2) trajectory on invalid input.
gcs::Trajectory ShadowBrakeTrajectory(const ShadowBrakeOptions& options);

}  // namespace cortado::st
