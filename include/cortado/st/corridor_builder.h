#pragma once

#include <vector>

#include <cortado/core/types.h>
#include <cortado/geometry/polygon.h>
#include <cortado/geometry/ray_caster.h>
#include <cortado/st/relative_transform.h>
#include <cortado/st/spacetime_region.h>

namespace cortado::st {

// Ego warm-start prediction: the trajectory the planner expects the ego to
// occupy, used both to anchor the relative frame and to seed the per-slice
// convex inflation. Times are absolute and must be monotonically increasing.
struct EgoPrediction {
  std::vector<Vec2> positions;
  std::vector<Scalar> times;

  bool isValid() const;
  // Linearly interpolate the absolute ego position at time `t`, clamping to the
  // endpoints outside the sampled range.
  Vec2 positionAt(Scalar t) const;
};

// A dynamic obstacle with a constant-velocity prediction. `position`/`velocity`
// are in the absolute frame and anchored at the builder's reference time t0.
struct DynamicObstacle {
  Vec2 position = Vec2::Zero();
  Vec2 velocity = Vec2::Zero();
  Vec2 size = Vec2::Ones();

  // Axis-aligned footprint (optionally inflated by a safety buffer) at time `t`.
  geometry::Polygon footprintAt(Scalar t,
                                Scalar reference_time,
                                const Vec2& inflation = Vec2::Zero()) const;
};

struct CorridorBuilderOptions {
  Scalar horizon = 7.0;        // Long-horizon planning window (seconds).
  Scalar slice_dt = 0.5;       // Spacing between discrete time slices.
  Scalar t0 = 0.0;             // Reference time anchoring the relative frame.
  Vec2 reference_velocity = Vec2::Zero();  // v_ref for the Galilean transform.
  Vec2 obstacle_inflation = Vec2::Zero();  // Uncertainty buffer (half-extent).
  // Margin used when projecting an ego seed that fell inside an obstacle back
  // out into free space (see ResolveSeed). Keeps the seed clear of the wall so
  // the ray-fan inflation does not collapse.
  Scalar seed_clearance = 0.05;
  geometry::InflationOptions inflation =
      geometry::InflationOptions{/*max_iterations=*/32,
                                 /*num_rays=*/36,
                                 /*max_radius=*/50.0,
                                 /*min_area_growth=*/1.0e-4,
                                 /*epsilon=*/kEpsilon};
};

struct CorridorResult {
  SolveStatus status = SolveStatus::kUnknown;
  RelativeTransform transform;
  std::vector<SpacetimeRegion> regions;
  std::vector<Scalar> slice_times;  // Center time of each successful region.
};

// Front end of the spatiotemporal pipeline. For every discrete time slice it
// transforms the dynamic obstacles into the ego-relative frame, inflates a tight
// convex cross-section around the ego seed with the 36-ray caster, and packages
// the result as an upright spacetime prism.
class CorridorBuilder {
 public:
  explicit CorridorBuilder(CorridorBuilderOptions options = CorridorBuilderOptions{});

  void setOptions(const CorridorBuilderOptions& options);
  const CorridorBuilderOptions& options() const;

  // `domain` is the drivable spatial bound in the absolute frame.
  CorridorResult build(const EgoPrediction& ego,
                       const std::vector<DynamicObstacle>& obstacles,
                       const geometry::Polygon& domain) const;

 private:
  CorridorBuilderOptions options_;
};

}  // namespace cortado::st
