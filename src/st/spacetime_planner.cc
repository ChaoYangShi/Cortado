#include <cortado/st/spacetime_planner.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

#include <cortado/gcs/graph.h>

namespace cortado::st {
namespace {

// Closest point to `point` on segment [a, b].
Vec2 ClosestPointOnSegment(const Vec2& point, const Vec2& a, const Vec2& b) {
  const Vec2 ab = b - a;
  const Scalar len2 = ab.squaredNorm();
  if (len2 <= kEpsilon * kEpsilon) {
    return a;
  }
  Scalar t = (point - a).dot(ab) / len2;
  t = std::clamp(t, static_cast<Scalar>(0.0), static_cast<Scalar>(1.0));
  return a + t * ab;
}

// Closest point to `point` that lies inside (or on the boundary of) a convex
// polygon. Returns `point` itself when it is already contained.
Vec2 ClosestPointInConvexPolygon(const geometry::Polygon& polygon,
                                 const Vec2& point) {
  if (polygon.contains(point, kEpsilon)) {
    return point;
  }
  const std::vector<Vec2>& verts = polygon.vertices();
  if (verts.empty()) {
    return point;
  }
  Vec2 best = verts.front();
  Scalar best_d2 = (point - best).squaredNorm();
  for (std::size_t i = 0; i < verts.size(); ++i) {
    const Vec2& a = verts[i];
    const Vec2& b = verts[(i + 1) % verts.size()];
    const Vec2 candidate = ClosestPointOnSegment(point, a, b);
    const Scalar d2 = (point - candidate).squaredNorm();
    if (d2 < best_d2) {
      best_d2 = d2;
      best = candidate;
    }
  }
  return best;
}

// Index of the corridor region with the earliest time whose cross-section
// contains the relative origin (the ego's current position). Falls back to the
// region whose centroid is closest to the origin.
std::optional<std::size_t> StartRegion(const CorridorResult& corridor,
                                        Scalar eps) {
  std::optional<std::size_t> best;
  Scalar best_t = kInfinity;
  for (std::size_t i = 0; i < corridor.regions.size(); ++i) {
    if (corridor.regions[i].spatial.contains(Vec2::Zero(), eps) &&
        corridor.regions[i].t_min < best_t) {
      best_t = corridor.regions[i].t_min;
      best = i;
    }
  }
  if (best) {
    return best;
  }

  Scalar best_d2 = kInfinity;
  for (std::size_t i = 0; i < corridor.regions.size(); ++i) {
    const Scalar d2 = corridor.regions[i].spatial.centroid().squaredNorm();
    if (corridor.regions[i].t_min < best_t - eps ||
        (std::abs(corridor.regions[i].t_min - best_t) <= eps && d2 < best_d2)) {
      best_t = std::min(best_t, corridor.regions[i].t_min);
      best_d2 = d2;
      best = i;
    }
  }
  return best;
}

// Index of the region at the latest time, breaking ties by maximum forward
// progress in the relative frame.
std::optional<std::size_t> GoalRegion(const CorridorResult& corridor,
                                       const Vec2& forward_relative,
                                       Scalar eps) {
  std::optional<std::size_t> best;
  Scalar best_t = -kInfinity;
  Scalar best_progress = -kInfinity;
  for (std::size_t i = 0; i < corridor.regions.size(); ++i) {
    const Scalar t = corridor.regions[i].t_max;
    const Scalar progress =
        forward_relative.dot(corridor.regions[i].spatial.centroid());
    if (t > best_t + eps ||
        (std::abs(t - best_t) <= eps && progress > best_progress)) {
      best_t = std::max(best_t, t);
      best_progress = progress;
      best = i;
    }
  }
  return best;
}

}  // namespace

SpacetimePlanner::SpacetimePlanner(SpacetimePlannerOptions options)
    : options_(std::move(options)) {}

void SpacetimePlanner::setOptions(const SpacetimePlannerOptions& options) {
  options_ = options;
}

const SpacetimePlannerOptions& SpacetimePlanner::options() const {
  return options_;
}

SpacetimePlanResult SpacetimePlanner::plan(
    const EgoPrediction& ego,
    const std::vector<DynamicObstacle>& obstacles,
    const geometry::Polygon& domain) const {
  SpacetimePlanResult result;
  const Scalar eps = options_.corridor.inflation.epsilon;

  // 1. Front end: inflate the relative-frame spacetime corridor.
  CorridorBuilder builder(options_.corridor);
  result.corridor = builder.build(ego, obstacles, domain);
  result.transform = result.corridor.transform;
  if (result.corridor.status == SolveStatus::kInvalidInput ||
      result.corridor.regions.size() < 2) {
    result.status = result.corridor.status == SolveStatus::kInvalidInput
                        ? SolveStatus::kInvalidInput
                        : SolveStatus::kInfeasible;
    return result;
  }

  // 2. Build the ST-GCS tube graph from the prism regions. Anchor each node's
  // representative on the ego warm-start seed (clamped into the region), not the
  // bare spatial centroid: a wide corridor's centroid drifts to the geometric
  // middle and discards the upper-layer maneuver intent (e.g. the merge target
  // lane), whereas the seed carries it. Falls back to the centroid pre-seed.
  gcs::Graph graph;
  for (const SpacetimeRegion& region : result.corridor.regions) {
    const gcs::NodeId id = graph.addSpacetimeNode(
        region.spatial, region.t_min, region.t_max, region.spatial.centroid());
    if (region.has_seed) {
      // Set the seed anchor directly: addNode treats a zero-vector
      // representative as "unset" and falls back to the centroid, but the start
      // region's seed IS the relative origin (0,0), so it would wrongly revert.
      graph.node(id).representative =
          ClosestPointInConvexPolygon(region.spatial, region.seed);
    }
  }
  graph.connectSpacetimeRegions(options_.min_overlap_area);

  // 3. Locate the start (ego now) and goal (latest reachable) regions.
  const Vec2 forward_relative = options_.forward_direction;  // shift-invariant.
  const std::optional<std::size_t> start = StartRegion(result.corridor, eps);
  const std::optional<std::size_t> goal =
      GoalRegion(result.corridor, forward_relative, eps);
  if (!start || !goal) {
    result.status = SolveStatus::kInfeasible;
    return result;
  }

  // 4. ST-GCS search: forward in time. Note the route-forward bias lives in the
  // time axis (enforce_time_monotonic), NOT in a relative-frame spatial
  // direction -- in the ego-relative frame the ego barely moves, so a spatial
  // forward_direction constraint would wrongly reject every edge.
  gcs::SearchOptions search_options;
  search_options.algorithm = gcs::SearchAlgorithm::kAStar;
  search_options.enforce_time_monotonic = true;
  const gcs::Solver solver(graph);
  const gcs::PathResult path = solver.search(
      static_cast<gcs::NodeId>(*start), static_cast<gcs::NodeId>(*goal),
      search_options);
  if (path.status != SolveStatus::kSuccess || path.nodes.size() < 2) {
    result.status = SolveStatus::kInfeasible;
    return result;
  }
  result.path_nodes = path.nodes;

  // 5. Flexible time allocation. The relative waypoints are fixed; only the
  // passing times are free. Because the absolute waypoint position carries the
  // Galilean shift v_ref*(t - t0) -- which depends on the times themselves --
  // we couple position and time with a short fixed-point loop.
  //
  // Waypoints are anchored on the transition regions (the "doors" where two
  // consecutive prisms overlap), NOT on the bare region centroids. A large
  // corridor prism inflates backward into free space, so its centroid drifts
  // far behind the actual driving line; threading the path through the doors
  // keeps the relative geometry coherent and forward-progressing, which is what
  // stops the absolute reference from appearing to reverse. This mirrors the
  // GCS solver's BuildControlWaypoints logic, lifted into the relative frame.
  const std::size_t node_count = path.nodes.size();
  std::vector<Vec2> relative_waypoints;
  std::vector<TimeWindow> windows;
  relative_waypoints.reserve(node_count + 1);
  windows.reserve(node_count + 1);

  const gcs::Node& first = graph.node(path.nodes.front());
  relative_waypoints.push_back(first.representative);
  windows.push_back(TimeWindow{first.t_min, first.t_max});

  for (std::size_t k = 0; k + 1 < node_count; ++k) {
    const gcs::Node& src = graph.node(path.nodes[k]);
    const gcs::Node& dst = graph.node(path.nodes[k + 1]);
    const Vec2 next_anchor = dst.representative;

    // Anchor the door waypoint on the next region's seed (the warm-start
    // driving line, which carries the upper-layer maneuver intent), clamped
    // into the transition region so it stays feasible inside both prisms.
    // Projecting the bare door centroid instead would collapse the waypoint to
    // the corridor's geometric middle and discard a lateral maneuver such as a
    // merge -- the seed is strictly more coherent than any centroid here.
    Vec2 waypoint = next_anchor;
    if (k < path.edges.size()) {
      const gcs::Edge& edge = graph.edge(path.edges[k]);
      if (edge.transition_region && edge.transition_region->isValid()) {
        waypoint =
            ClosestPointInConvexPolygon(*edge.transition_region, next_anchor);
      }
    }
    relative_waypoints.push_back(waypoint);
    // The door is feasible only inside the time overlap of the two prisms.
    windows.push_back(TimeWindow{std::max(src.t_min, dst.t_min),
                                 std::min(src.t_max, dst.t_max)});
  }

  const gcs::Node& last = graph.node(path.nodes.back());
  relative_waypoints.push_back(last.representative);
  windows.push_back(TimeWindow{last.t_min, last.t_max});

  const std::size_t count = relative_waypoints.size();
  std::vector<Scalar> times(count);
  for (std::size_t i = 0; i < count; ++i) {
    times[i] = 0.5 * (windows[i].lower + windows[i].upper);
  }


  TimeAllocationResult allocation;
  const std::size_t passes = std::max<std::size_t>(1, options_.retiming_iterations);
  for (std::size_t pass = 0; pass < passes; ++pass) {
    std::vector<Vec2> absolute_waypoints(count);
    for (std::size_t i = 0; i < count; ++i) {
      absolute_waypoints[i] =
          result.transform.toAbsolute(relative_waypoints[i], times[i]);
    }
    allocation =
        AllocateTime(absolute_waypoints, windows, options_.time_allocation);
    if (allocation.status != SolveStatus::kSuccess) {
      break;
    }
    times = allocation.times;
  }
  if (allocation.status != SolveStatus::kSuccess) {
    result.status = allocation.status;
    return result;
  }

  // 6. Emit the absolute-frame, physical-time reference trajectory.
  result.reference.points.resize(count);
  result.reference.time.resize(count);
  for (std::size_t i = 0; i < count; ++i) {
    result.reference.points[i] =
        result.transform.toAbsolute(relative_waypoints[i], times[i]);
    result.reference.time[i] = times[i];
  }

  // 6b. Forward-monotonic clamp along the travel direction. The door waypoints
  // are coherent, but during a "wait" phase (ego nearly stationary in the
  // absolute frame) the relative geometry can wiggle enough to nudge the
  // reference slightly backward along v_ref. Time is already monotonic, so we
  // only need to guarantee the position never regresses in the travel direction:
  // project each point onto v_ref and, if it falls behind its predecessor, slide
  // it forward to match. This is the same min-forward-progress safeguard the GCS
  // trajectory smoother applies, lifted to the spacetime reference.
  const Vec2 travel = result.transform.reference_velocity;
  if (travel.squaredNorm() > kEpsilon * kEpsilon && count > 1) {
    const Vec2 dir = travel / travel.norm();
    for (std::size_t i = 1; i < count; ++i) {
      const Scalar progress =
          dir.dot(result.reference.points[i] - result.reference.points[i - 1]);
      if (progress < 0.0) {
        result.reference.points[i] -= progress * dir;
      }
    }
  }

  // 7. Inverse-transform each region's corridor walls into absolute spacetime
  // half-spaces for the CBF backend. One wall per ST-GCS path node (the
  // reference trajectory threads N+1 door waypoints, but the walls stay tied to
  // the N prisms the path visits).
  result.walls.reserve(node_count);
  for (std::size_t i = 0; i < node_count; ++i) {
    const gcs::Node& node = graph.node(path.nodes[i]);
    CorridorWall wall;
    wall.node_index = i;
    wall.t_min = node.t_min;
    wall.t_max = node.t_max;
    for (const geometry::HalfSpace& hs : node.region.halfSpaces()) {
      wall.half_spaces.push_back(result.transform.inverseTransform(hs));
    }
    result.walls.push_back(std::move(wall));
  }

  result.status = SolveStatus::kSuccess;
  return result;
}

}  // namespace cortado::st
