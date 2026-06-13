#include <cortado/geometry/ray_caster.h>

#include <algorithm>
#include <cmath>

namespace cortado::geometry {
namespace {

Scalar Cross(const Vec2& a, const Vec2& b) {
  return a.x() * b.y() - a.y() * b.x();
}

Vec2 NormalizeOrZero(const Vec2& value, Scalar eps) {
  const Scalar norm = value.norm();
  if (norm <= eps || !value.allFinite()) {
    return Vec2::Zero();
  }
  return value / norm;
}

Vec2 ClosestPointOnSegment(const Vec2& point, const Vec2& start, const Vec2& end) {
  const Vec2 edge = end - start;
  const Scalar length_squared = edge.squaredNorm();
  if (length_squared <= kEpsilon) {
    return start;
  }
  const Scalar t =
      std::clamp((point - start).dot(edge) / length_squared, Scalar{0.0}, Scalar{1.0});
  return start + t * edge;
}

std::optional<RayHit> CastAgainstPolygon(const Ray& ray,
                                         const Polygon& obstacle,
                                         Index obstacle_index,
                                         const RayCasterOptions& options) {
  if (!obstacle.isValid(options.epsilon) || !ray.origin.allFinite() ||
      !ray.direction.allFinite()) {
    return std::nullopt;
  }

  Vec2 direction = ray.direction;
  if (options.normalize_directions) {
    direction = NormalizeOrZero(direction, options.epsilon);
  }
  if (direction.norm() <= options.epsilon) {
    return std::nullopt;
  }

  std::optional<RayHit> best;
  const std::vector<Vec2>& vertices = obstacle.vertices();
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const Vec2& start = vertices[i];
    const Vec2& end = vertices[(i + 1) % vertices.size()];
    const Vec2 edge = end - start;
    const Scalar denominator = Cross(direction, edge);
    if (std::abs(denominator) <= options.epsilon) {
      continue;
    }

    const Vec2 relative = start - ray.origin;
    const Scalar distance = Cross(relative, edge) / denominator;
    const Scalar edge_fraction = Cross(relative, direction) / denominator;
    if (distance < -options.epsilon || edge_fraction < -options.epsilon ||
        edge_fraction > 1.0 + options.epsilon ||
        distance > options.max_range + options.epsilon) {
      continue;
    }

    RayHit hit;
    hit.hit = true;
    hit.distance = std::max<Scalar>(0.0, distance);
    hit.point = ray.origin + hit.distance * direction;
    hit.normal = HalfSpace::FromLineSegment(start, end).normalized().normal;
    hit.obstacle_index = obstacle_index;

    if (!best || hit.distance < best->distance) {
      best = hit;
    }
  }

  return best;
}

std::optional<HalfSpace> SeparatingHalfSpaceForObstacle(const Vec2& seed,
                                                        const Polygon& obstacle,
                                                        Scalar max_radius,
                                                        Scalar eps) {
  if (!seed.allFinite() || !obstacle.isValid(eps)) {
    return std::nullopt;
  }

  Vec2 closest = obstacle.vertices().front();
  Scalar best_distance_squared = kInfinity;
  const std::vector<Vec2>& vertices = obstacle.vertices();
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const Vec2 candidate =
        ClosestPointOnSegment(seed, vertices[i], vertices[(i + 1) % vertices.size()]);
    const Scalar distance_squared = (candidate - seed).squaredNorm();
    if (distance_squared < best_distance_squared) {
      best_distance_squared = distance_squared;
      closest = candidate;
    }
  }

  if (std::sqrt(best_distance_squared) > max_radius) {
    return std::nullopt;
  }

  Vec2 normal = closest - seed;
  if (normal.norm() <= eps) {
    normal = obstacle.centroid() - seed;
  }
  normal = NormalizeOrZero(normal, eps);
  if (normal.norm() <= eps) {
    return std::nullopt;
  }

  const Vec2 boundary_point = seed + 0.5 * (closest - seed);
  return HalfSpace::FromPointNormal(boundary_point, normal);
}

}  // namespace

RayCaster::RayCaster(std::vector<Polygon> obstacles, RayCasterOptions options)
    : obstacles_(std::move(obstacles)), options_(options) {}

void RayCaster::setOptions(const RayCasterOptions& options) {
  options_ = options;
}

const RayCasterOptions& RayCaster::options() const {
  return options_;
}

void RayCaster::setObstacles(std::vector<Polygon> obstacles) {
  obstacles_ = std::move(obstacles);
}

const std::vector<Polygon>& RayCaster::obstacles() const {
  return obstacles_;
}

std::optional<RayHit> RayCaster::cast(const Ray& ray) const {
  std::optional<RayHit> best;
  for (Index i = 0; i < obstacles_.size(); ++i) {
    const std::optional<RayHit> hit =
        CastAgainstPolygon(ray, obstacles_[i], i, options_);
    if (hit && (!best || hit->distance < best->distance)) {
      best = hit;
    }
  }
  return best;
}

std::vector<RayHit> RayCaster::castFan(const Vec2& origin,
                                       const std::vector<Vec2>& directions) const {
  std::vector<RayHit> hits;
  hits.reserve(directions.size());
  for (const Vec2& direction : directions) {
    Ray ray;
    ray.origin = origin;
    ray.direction = direction;
    if (const std::optional<RayHit> hit = cast(ray)) {
      hits.push_back(*hit);
    } else {
      RayHit miss;
      miss.hit = false;
      miss.distance = options_.max_range;
      miss.point = origin + NormalizeOrZero(direction, options_.epsilon) * options_.max_range;
      hits.push_back(miss);
    }
  }
  return hits;
}

InflationResult RayCaster::inflateConvexRegion(const Vec2& seed,
                                               const Polygon& domain,
                                               const InflationOptions& options) const {
  InflationResult result;
  if (!seed.allFinite() || !domain.isValid(options.epsilon) ||
      !domain.contains(seed, options.epsilon)) {
    result.status = SolveStatus::kInvalidInput;
    return result;
  }

  // Fast-IRIS via ray casting. Instead of growing a maximal ellipsoid (the
  // classic IRIS inner loop, which is expensive), fire a uniform fan of rays
  // from the seed. Every ray that strikes an obstacle within max_radius
  // contributes one separating half-space: the plane normal to that ray at the
  // hit point. The ray direction is the outward normal, so the seed always lands
  // strictly on the feasible side (direction.dot(seed) = direction.dot(hit) -
  // distance < offset). Intersecting these planes with the drivable domain
  // yields a convex free-space polygon that can be consumed directly as the
  // half-space description for the downstream Eigen-based solve -- no ellipsoid.
  const std::size_t ray_count = std::max<std::size_t>(1, options.num_rays);
  const Scalar two_pi = 2.0 * std::acos(static_cast<Scalar>(-1.0));
  std::vector<HalfSpace> half_spaces;
  half_spaces.reserve(ray_count);
  for (std::size_t i = 0; i < ray_count; ++i) {
    const Scalar angle = two_pi * static_cast<Scalar>(i) / static_cast<Scalar>(ray_count);
    const Vec2 direction(std::cos(angle), std::sin(angle));

    Ray ray;
    ray.origin = seed;
    ray.direction = direction;
    const std::optional<RayHit> hit = cast(ray);
    if (!hit || !hit->hit || hit->distance > options.max_radius + options.epsilon) {
      continue;
    }
    half_spaces.push_back(HalfSpace::FromPointNormal(hit->point, direction));
  }

  Polygon region = Polygon::FromHalfSpaces(half_spaces, domain);
  if (!region.isValid(options.epsilon) ||
      !region.contains(seed, options.epsilon)) {
    result.status = SolveStatus::kFailure;
    return result;
  }

  result.region = std::move(region);
  result.separating_half_spaces = std::move(half_spaces);
  result.iterations = 1;
  result.status = SolveStatus::kSuccess;
  return result;
}

std::vector<HalfSpace> RayCaster::separatingHalfSpaces(const Vec2& seed,
                                                       Scalar max_radius) const {
  std::vector<HalfSpace> half_spaces;
  half_spaces.reserve(obstacles_.size());
  for (const Polygon& obstacle : obstacles_) {
    const std::optional<HalfSpace> half_space =
        SeparatingHalfSpaceForObstacle(seed, obstacle, max_radius, options_.epsilon);
    if (half_space) {
      half_spaces.push_back(*half_space);
    }
  }
  return half_spaces;
}

}  // namespace cortado::geometry
