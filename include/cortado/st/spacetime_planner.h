#pragma once

#include <vector>

#include <cortado/core/types.h>
#include <cortado/gcs/solver.h>
#include <cortado/geometry/polygon.h>
#include <cortado/st/corridor_builder.h>
#include <cortado/st/relative_transform.h>
#include <cortado/st/time_allocation.h>

namespace cortado::st {

struct SpacetimePlannerOptions {
  CorridorBuilderOptions corridor;
  TimeAllocationOptions time_allocation;

  // Forward direction (absolute frame) the behavior layer locked in; biases the
  // goal selection and the GCS search toward route progress.
  Vec2 forward_direction = Vec2::UnitX();
  // Fixed-point refinement passes coupling absolute waypoint positions with the
  // allocated times (the Galilean shift v_ref*dt depends on the times).
  std::size_t retiming_iterations = 2;
  Scalar min_overlap_area = 1.0e-6;
};

// One safe-corridor wall along the planned tube, already inverse-transformed
// into the absolute spacetime frame so the MPC/CBF backend can evaluate it at
// any physical time as a linear constraint.
struct CorridorWall {
  std::size_t node_index = 0;   // Index into `path_nodes`.
  Scalar t_min = 0.0;
  Scalar t_max = 0.0;
  std::vector<SpacetimeHalfSpace> half_spaces;
};

struct SpacetimePlanResult {
  SolveStatus status = SolveStatus::kUnknown;
  RelativeTransform transform;

  // Reference trajectory in the ABSOLUTE frame with physical time stamps, ready
  // for the MPC tracker.
  gcs::Trajectory reference;

  // The ST-GCS node path (indices into the corridor regions).
  std::vector<gcs::NodeId> path_nodes;
  // Per-node corridor walls in absolute spacetime form for the CBF backend.
  std::vector<CorridorWall> walls;

  CorridorResult corridor;
};

// Top-level spatiotemporal relative joint planner. Chains the pipeline:
//   warm start -> relative-frame corridor inflation -> ST-GCS tube search ->
//   flexible time allocation -> absolute-frame physical-time reference +
//   inverse-transformed corridor walls.
class SpacetimePlanner {
 public:
  explicit SpacetimePlanner(SpacetimePlannerOptions options =
                                SpacetimePlannerOptions{});

  void setOptions(const SpacetimePlannerOptions& options);
  const SpacetimePlannerOptions& options() const;

  SpacetimePlanResult plan(const EgoPrediction& ego,
                           const std::vector<DynamicObstacle>& obstacles,
                           const geometry::Polygon& domain) const;

 private:
  SpacetimePlannerOptions options_;
};

}  // namespace cortado::st
