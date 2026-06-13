#include <cortado/st/corridor_builder.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

namespace cortado::st {
namespace {

Vec2 ClosestOnSegment(const Vec2& p, const Vec2& a, const Vec2& b) {
  const Vec2 ab = b - a;
  const Scalar len2 = ab.squaredNorm();
  if (len2 <= kEpsilon * kEpsilon) {
    return a;
  }
  const Scalar t = std::clamp((p - a).dot(ab) / len2, Scalar{0.0}, Scalar{1.0});
  return a + t * ab;
}

// Signed distance from `p` to the nearest domain wall (positive inside).
Scalar DomainClearance(const geometry::Polygon& domain, const Vec2& p) {
  Scalar clearance = kInfinity;
  for (const geometry::HalfSpace& hs : domain.halfSpaces()) {
    clearance = std::min(clearance, -hs.signedDistance(p));
  }
  return clearance;
}

// When the ego warm-start seed lands inside an obstacle (e.g. the constant-
// velocity ego prediction rear-ends a slower lead car), the ray-fan inflation
// Is `p` inside the domain and clear of every obstacle?
bool IsFreePoint(const Vec2& p,
                 const std::vector<geometry::Polygon>& obstacles,
                 const geometry::Polygon& domain,
                 Scalar eps) {
  if (!domain.contains(p, eps)) {
    return false;
  }
  for (const geometry::Polygon& ob : obstacles) {
    if (ob.contains(p, eps)) {
      return false;
    }
  }
  return true;
}

// Push the seed along `dir` just far enough to exit every obstacle that
// currently contains it, plus `margin`. Returns the candidate and its travel
// distance, or nullopt if the candidate is not free (e.g. it lands in another
// obstacle or leaves the domain).
std::optional<std::pair<Vec2, Scalar>> ProjectAlong(
    const Vec2& seed,
    const std::vector<geometry::Polygon>& obstacles,
    const geometry::Polygon& domain,
    const Vec2& dir,
    Scalar margin,
    Scalar eps) {
  Scalar exit_distance = 0.0;
  for (const geometry::Polygon& ob : obstacles) {
    if (!ob.contains(seed, eps)) {
      continue;
    }
    for (const Vec2& v : ob.vertices()) {
      exit_distance = std::max(exit_distance, (v - seed).dot(dir));
    }
  }
  const Vec2 candidate = seed + (exit_distance + margin) * dir;
  if (!IsFreePoint(candidate, obstacles, domain, eps)) {
    return std::nullopt;
  }
  return std::make_pair(candidate, (candidate - seed).norm());
}

// Fallback: project the seed past the nearest edge of each blocking obstacle and
// keep the closest free candidate (ties broken by domain clearance).
Vec2 ProjectToNearestEdge(const Vec2& seed,
                          const std::vector<geometry::Polygon>& obstacles,
                          const geometry::Polygon& domain,
                          Scalar margin,
                          Scalar eps) {
  Vec2 best = seed;
  bool found = false;
  Scalar best_dist = kInfinity;
  Scalar best_clear = -kInfinity;
  for (const geometry::Polygon& ob : obstacles) {
    if (!ob.contains(seed, eps)) {
      continue;
    }
    const std::vector<Vec2>& verts = ob.vertices();
    for (std::size_t i = 0; i < verts.size(); ++i) {
      const Vec2& a = verts[i];
      const Vec2& b = verts[(i + 1) % verts.size()];
      const Vec2 foot = ClosestOnSegment(seed, a, b);
      Vec2 dir = foot - seed;
      if (dir.norm() <= eps) {
        const Vec2 edge = b - a;
        dir = Vec2(edge.y(), -edge.x());
      }
      if (dir.norm() <= eps) {
        continue;
      }
      dir /= dir.norm();
      const Vec2 candidate = foot + margin * dir;
      if (!IsFreePoint(candidate, obstacles, domain, eps)) {
        continue;
      }
      const Scalar dist = (candidate - seed).norm();
      const Scalar clearance = DomainClearance(domain, candidate);
      if (!found || dist < best_dist - eps ||
          (std::abs(dist - best_dist) <= eps && clearance > best_clear)) {
        found = true;
        best = candidate;
        best_dist = dist;
        best_clear = clearance;
      }
    }
  }
  return found ? best : seed;
}

// When the ego warm-start seed lands inside an obstacle (e.g. the constant-
// velocity ego prediction rear-ends a slower lead car), the ray-fan inflation
// would collapse to a degenerate sliver. Overtaking is a *lateral* maneuver, so
// project the seed out along the lateral axis (perpendicular to v_ref): probe
// +lateral and -lateral, push just past the blocking footprint, and keep the
// closer free candidate (ties broken by larger domain clearance, which steers
// toward the open lane rather than the shoulder). Projecting laterally -- rather
// than to the geometrically nearest edge -- keeps consecutive slices consistent:
// every blocked slice shifts the same way, so the resulting prisms still overlap
// and the spacetime tube stays connected, instead of one slice darting forward
// past the lead car. Falls back to nearest-edge projection when v_ref has no
// well-defined lateral axis (e.g. a stationary reference).
Vec2 ResolveSeed(const Vec2& seed,
                 const std::vector<geometry::Polygon>& obstacles,
                 const geometry::Polygon& domain,
                 const Vec2& reference_velocity,
                 Scalar margin,
                 Scalar eps) {
  if (IsFreePoint(seed, obstacles, domain, eps)) {
    return seed;
  }

  const Vec2 lateral(-reference_velocity.y(), reference_velocity.x());
  if (lateral.norm() > eps) {
    const Vec2 axis = lateral / lateral.norm();
    std::optional<std::pair<Vec2, Scalar>> best;
    for (const Scalar sign : {Scalar{1.0}, Scalar{-1.0}}) {
      const auto candidate =
          ProjectAlong(seed, obstacles, domain, sign * axis, margin, eps);
      if (!candidate) {
        continue;
      }
      if (!best || candidate->second < best->second - eps ||
          (std::abs(candidate->second - best->second) <= eps &&
           DomainClearance(domain, candidate->first) >
               DomainClearance(domain, best->first))) {
        best = candidate;
      }
    }
    if (best) {
      return best->first;
    }
  }

  return ProjectToNearestEdge(seed, obstacles, domain, margin, eps);
}

}  // namespace


bool EgoPrediction::isValid() const {
  if (positions.empty() || positions.size() != times.size()) {
    return false;
  }
  for (std::size_t i = 0; i < positions.size(); ++i) {
    if (!positions[i].allFinite() || !std::isfinite(times[i])) {
      return false;
    }
    if (i > 0 && times[i] + kEpsilon < times[i - 1]) {
      return false;
    }
  }
  return true;
}

Vec2 EgoPrediction::positionAt(Scalar t) const {
  if (positions.empty()) {
    return Vec2::Zero();
  }
  if (t <= times.front()) {
    return positions.front();
  }
  if (t >= times.back()) {
    return positions.back();
  }
  for (std::size_t i = 1; i < times.size(); ++i) {
    if (t <= times[i]) {
      const Scalar span = std::max(times[i] - times[i - 1], kEpsilon);
      const Scalar ratio = (t - times[i - 1]) / span;
      return positions[i - 1] + ratio * (positions[i] - positions[i - 1]);
    }
  }
  return positions.back();
}

geometry::Polygon DynamicObstacle::footprintAt(Scalar t,
                                               Scalar reference_time,
                                               const Vec2& inflation) const {
  const Vec2 half_size = 0.5 * size + inflation;
  const Vec2 center = position + velocity * (t - reference_time);
  return geometry::Polygon::Box(center - half_size, center + half_size);
}

CorridorBuilder::CorridorBuilder(CorridorBuilderOptions options)
    : options_(std::move(options)) {}

void CorridorBuilder::setOptions(const CorridorBuilderOptions& options) {
  options_ = options;
}

const CorridorBuilderOptions& CorridorBuilder::options() const {
  return options_;
}

CorridorResult CorridorBuilder::build(
    const EgoPrediction& ego,
    const std::vector<DynamicObstacle>& obstacles,
    const geometry::Polygon& domain) const {
  CorridorResult result;
  result.transform = RelativeTransform(ego.positionAt(options_.t0),
                                       options_.reference_velocity,
                                       options_.t0);

  if (!ego.isValid() || !domain.isValid(options_.inflation.epsilon) ||
      options_.slice_dt <= 0.0 || options_.horizon < 0.0) {
    result.status = SolveStatus::kInvalidInput;
    return result;
  }

  const std::size_t slice_count =
      static_cast<std::size_t>(std::floor(options_.horizon / options_.slice_dt)) +
      1;
  result.regions.reserve(slice_count);
  result.slice_times.reserve(slice_count);

  const Scalar half_dt = 0.5 * options_.slice_dt;
  const geometry::RayCaster caster;
  bool all_slices_ok = true;

  for (std::size_t i = 0; i < slice_count; ++i) {
    const Scalar t =
        options_.t0 + std::min(options_.horizon,
                               static_cast<Scalar>(i) * options_.slice_dt);

    // Transform the drivable domain and every obstacle footprint into the
    // ego-relative frame at this slice; in that frame fast obstacles barely
    // move, so the cross-section stays upright and tight.
    const geometry::Polygon relative_domain =
        result.transform.footprintToRelative(domain, t);
    std::vector<geometry::Polygon> relative_obstacles;
    relative_obstacles.reserve(obstacles.size());
    for (const DynamicObstacle& obstacle : obstacles) {
      const geometry::Polygon footprint =
          obstacle.footprintAt(t, options_.t0, options_.obstacle_inflation);
      relative_obstacles.push_back(
          result.transform.footprintToRelative(footprint, t));
    }

    geometry::RayCaster slice_caster(std::move(relative_obstacles));
    const Vec2 raw_seed = result.transform.toRelative(ego.positionAt(t), t);
    // The constant-velocity ego seed can rear-end a slower lead car; project it
    // back into free space so the ray-fan inflation has room to grow.
    const Vec2 ego_seed =
        ResolveSeed(raw_seed, slice_caster.obstacles(), relative_domain,
                    options_.reference_velocity, options_.seed_clearance,
                    options_.inflation.epsilon);

    const geometry::InflationResult inflation =
        slice_caster.inflateConvexRegion(ego_seed, relative_domain,
                                         options_.inflation);
    if (inflation.status != SolveStatus::kSuccess &&
        inflation.status != SolveStatus::kMaxIterations) {
      // This slice's free space collapsed: the tube is broken here.
      all_slices_ok = false;
      continue;
    }

    const Scalar region_t_min = std::max(options_.t0, t - half_dt);
    const Scalar region_t_max =
        std::min(options_.t0 + options_.horizon, t + half_dt);
    result.regions.emplace_back(inflation.region, region_t_min, region_t_max,
                                ego_seed);
    result.slice_times.push_back(t);
  }

  if (result.regions.empty()) {
    result.status = SolveStatus::kInfeasible;
  } else if (all_slices_ok) {
    result.status = SolveStatus::kSuccess;
  } else {
    // Some slices broke but a partial corridor survived; the caller decides
    // whether to plan within it or fall back to the shadow brake trajectory.
    result.status = SolveStatus::kMaxIterations;
  }
  return result;
}

}  // namespace cortado::st
