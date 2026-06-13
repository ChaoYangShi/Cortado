#include <cortado/st/spacetime_region.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

namespace cortado::st {

SpacetimeRegion::SpacetimeRegion(geometry::Polygon spatial_in,
                                 Scalar t_min_in,
                                 Scalar t_max_in)
    : spatial(std::move(spatial_in)),
      t_min(std::min(t_min_in, t_max_in)),
      t_max(std::max(t_min_in, t_max_in)) {}

SpacetimeRegion::SpacetimeRegion(geometry::Polygon spatial_in,
                                 Scalar t_min_in,
                                 Scalar t_max_in,
                                 const Vec2& seed_in)
    : spatial(std::move(spatial_in)),
      t_min(std::min(t_min_in, t_max_in)),
      t_max(std::max(t_min_in, t_max_in)),
      seed(seed_in),
      has_seed(true) {}

Scalar SpacetimeRegion::duration() const {
  return t_max - t_min;
}

bool SpacetimeRegion::isValid(Scalar eps) const {
  return spatial.isValid(eps) && std::isfinite(t_min) &&
         std::isfinite(t_max) && t_max + eps >= t_min;
}

Scalar SpacetimeRegion::midTime() const {
  return 0.5 * (t_min + t_max);
}

Vec3 SpacetimeRegion::representative() const {
  const Vec2 centroid = spatial.centroid();
  return Vec3(centroid.x(), centroid.y(), midTime());
}

bool SpacetimeRegion::containsTime(Scalar t, Scalar eps) const {
  return t + eps >= t_min && t <= t_max + eps;
}

bool SpacetimeRegion::timeOverlaps(const SpacetimeRegion& other,
                                   Scalar eps) const {
  return t_min <= other.t_max + eps && other.t_min <= t_max + eps;
}

bool SpacetimeRegion::overlaps(const SpacetimeRegion& other,
                               Scalar min_overlap_area,
                               Scalar eps) const {
  if (!isValid(eps) || !other.isValid(eps) || !timeOverlaps(other, eps)) {
    return false;
  }
  const std::optional<geometry::Polygon> overlap =
      spatial.overlapRegion(other.spatial, min_overlap_area);
  return overlap.has_value() && overlap->area() > min_overlap_area;
}

}  // namespace cortado::st
