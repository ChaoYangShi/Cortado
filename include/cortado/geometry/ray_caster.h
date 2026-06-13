#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <cortado/core/types.h>
#include <cortado/geometry/half_space.h>
#include <cortado/geometry/polygon.h>

namespace cortado::geometry {

struct Ray {
  Vec2 origin = Vec2::Zero();
  Vec2 direction = Vec2::UnitX();
};

struct RayHit {
  bool hit = false;
  Scalar distance = kInfinity;
  Vec2 point = Vec2::Zero();
  Vec2 normal = Vec2::Zero();
  Index obstacle_index = 0;
};

struct SegmentObstacle {
  Vec2 start = Vec2::Zero();
  Vec2 end = Vec2::Zero();
};

struct RayCasterOptions {
  Scalar max_range = kInfinity;
  Scalar epsilon = kEpsilon;
  bool normalize_directions = true;
};

struct InflationOptions {
  // Ray-fan Fast-IRIS: cast `num_rays` rays from the seed; each obstacle hit
  // within `max_radius` becomes one separating half-space. The inflation is a
  // single pass (seed and obstacles are fixed), so `max_iterations` and
  // `min_area_growth` are retained only for API compatibility and are unused.
  std::size_t max_iterations = 32;
  std::size_t num_rays = 36;
  Scalar max_radius = 50.0;
  Scalar min_area_growth = 1.0e-4;
  Scalar epsilon = kEpsilon;
};

struct InflationResult {
  SolveStatus status = SolveStatus::kUnknown;
  Polygon region;
  std::vector<HalfSpace> separating_half_spaces;
  std::size_t iterations = 0;
};

class RayCaster {
 public:
  RayCaster() = default;
  explicit RayCaster(std::vector<Polygon> obstacles,
                     RayCasterOptions options = RayCasterOptions{});

  void setOptions(const RayCasterOptions& options);
  const RayCasterOptions& options() const;

  void setObstacles(std::vector<Polygon> obstacles);
  const std::vector<Polygon>& obstacles() const;

  std::optional<RayHit> cast(const Ray& ray) const;
  std::vector<RayHit> castFan(const Vec2& origin,
                              const std::vector<Vec2>& directions) const;

  InflationResult inflateConvexRegion(
      const Vec2& seed,
      const Polygon& domain,
      const InflationOptions& options = InflationOptions{}) const;

  std::vector<HalfSpace> separatingHalfSpaces(const Vec2& seed,
                                              Scalar max_radius) const;

 private:
  std::vector<Polygon> obstacles_;
  RayCasterOptions options_;
};

}  // namespace cortado::geometry
