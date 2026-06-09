#include <cortado/gcs/solver.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

namespace cortado::gcs {
namespace {

struct QueueEntry {
  NodeId node = kInvalidNodeId;
  Scalar priority = kInfinity;

  bool operator>(const QueueEntry& other) const {
    return priority > other.priority;
  }
};

Scalar Heuristic(const Graph& graph, NodeId node, NodeId goal) {
  return (graph.node(goal).representative - graph.node(node).representative).norm();
}

Vec2 CubicBezier(const Vec2& p0,
                 const Vec2& p1,
                 const Vec2& p2,
                 const Vec2& p3,
                 Scalar t) {
  const Scalar u = 1.0 - t;
  return (u * u * u) * p0 + (3.0 * u * u * t) * p1 +
         (3.0 * u * t * t) * p2 + (t * t * t) * p3;
}

std::vector<Vec2> BuildControlWaypoints(const Graph& graph,
                                        const PathResult& path,
                                        const std::optional<Vec2>& start,
                                        const std::optional<Vec2>& goal) {
  std::vector<Vec2> waypoints;
  if (path.nodes.empty()) {
    return waypoints;
  }

  waypoints.push_back(start.value_or(graph.node(path.nodes.front()).representative));
  for (std::size_t i = 0; i < path.edges.size(); ++i) {
    const Edge& edge = graph.edge(path.edges[i]);
    if (edge.transition_region && edge.transition_region->isValid()) {
      waypoints.push_back(edge.transition_region->centroid());
    } else {
      waypoints.push_back(graph.node(edge.target).representative);
    }
  }
  waypoints.push_back(goal.value_or(graph.node(path.nodes.back()).representative));

  std::vector<Vec2> deduped;
  deduped.reserve(waypoints.size());
  for (const Vec2& point : waypoints) {
    if (deduped.empty() || (point - deduped.back()).norm() > kEpsilon) {
      deduped.push_back(point);
    }
  }
  return deduped;
}

Trajectory SmoothBezierTrajectory(const std::vector<Vec2>& waypoints,
                                  const TrajectoryOptions& options) {
  Trajectory trajectory;
  if (waypoints.empty()) {
    return trajectory;
  }
  if (waypoints.size() == 1) {
    trajectory.points.push_back(waypoints.front());
    trajectory.time.push_back(0.0);
    return trajectory;
  }

  const std::size_t samples_per_segment =
      std::max<std::size_t>(4, options.points_per_region * 4);
  trajectory.points.reserve((waypoints.size() - 1) * samples_per_segment + 1);

  for (std::size_t i = 0; i + 1 < waypoints.size(); ++i) {
    const Vec2& p0 = waypoints[i];
    const Vec2& p3 = waypoints[i + 1];
    const Vec2& previous = (i == 0) ? p0 : waypoints[i - 1];
    const Vec2& next = (i + 2 < waypoints.size()) ? waypoints[i + 2] : p3;

    // Catmull-Rom style tangents converted to cubic Bezier controls.
    const Vec2 c1 = p0 + (p3 - previous) / 6.0;
    const Vec2 c2 = p3 - (next - p0) / 6.0;

    for (std::size_t sample = 0; sample < samples_per_segment; ++sample) {
      if (i > 0 && sample == 0) {
        continue;
      }
      const Scalar t =
          static_cast<Scalar>(sample) / static_cast<Scalar>(samples_per_segment);
      trajectory.points.push_back(CubicBezier(p0, c1, c2, p3, t));
    }
  }
  trajectory.points.push_back(waypoints.back());

  trajectory.time.resize(trajectory.points.size());
  Scalar accumulated = 0.0;
  trajectory.time[0] = 0.0;
  for (std::size_t i = 1; i < trajectory.points.size(); ++i) {
    accumulated += (trajectory.points[i] - trajectory.points[i - 1]).norm();
    trajectory.time[i] = accumulated;
  }

  return trajectory;
}

Scalar TrajectoryLength(const Trajectory& trajectory) {
  Scalar length = 0.0;
  for (std::size_t i = 1; i < trajectory.points.size(); ++i) {
    length += (trajectory.points[i] - trajectory.points[i - 1]).norm();
  }
  return length;
}

Scalar SmoothnessCost(const Trajectory& trajectory) {
  Scalar cost = 0.0;
  for (std::size_t i = 2; i < trajectory.points.size(); ++i) {
    const Vec2 first = trajectory.points[i - 1] - trajectory.points[i - 2];
    const Vec2 second = trajectory.points[i] - trajectory.points[i - 1];
    cost += (second - first).squaredNorm();
  }
  return cost;
}

TrajectoryResult BuildTrajectoryResult(const Graph& graph,
                                       const PathResult& path,
                                       const TrajectoryOptions& trajectory_options,
                                       const std::optional<Vec2>& start,
                                       const std::optional<Vec2>& goal) {
  TrajectoryResult result;
  result.path = path;
  result.status = path.status;
  if (path.status != SolveStatus::kSuccess) {
    return result;
  }

  const std::vector<Vec2> waypoints =
      BuildControlWaypoints(graph, path, start, goal);
  result.trajectory = SmoothBezierTrajectory(waypoints, trajectory_options);
  result.objective =
      trajectory_options.length_weight * TrajectoryLength(result.trajectory) +
      trajectory_options.smoothness_weight * SmoothnessCost(result.trajectory);
  return result;
}

}  // namespace

Solver::Solver(const Graph& graph) : graph_(&graph) {}

const Graph& Solver::graph() const {
  if (graph_ == nullptr) {
    throw std::runtime_error("GCS solver has no graph");
  }
  return *graph_;
}

PathResult Solver::search(NodeId start,
                          NodeId goal,
                          const SearchOptions& options) const {
  PathResult result;
  const Graph& g = graph();
  if (!g.hasNode(start) || !g.hasNode(goal)) {
    result.status = SolveStatus::kInvalidInput;
    return result;
  }

  const std::size_t node_count = g.nodes().size();
  std::vector<Scalar> distance(node_count, kInfinity);
  std::vector<NodeId> parent_node(node_count, kInvalidNodeId);
  std::vector<EdgeId> parent_edge(node_count, kInvalidEdgeId);
  std::vector<bool> closed(node_count, false);

  std::priority_queue<QueueEntry,
                      std::vector<QueueEntry>,
                      std::greater<QueueEntry>>
      open;

  distance[start] = 0.0;
  const Scalar initial_heuristic =
      options.algorithm == SearchAlgorithm::kAStar
          ? options.heuristic_weight * Heuristic(g, start, goal)
          : 0.0;
  open.push({start, initial_heuristic});

  while (!open.empty()) {
    const QueueEntry current = open.top();
    open.pop();

    if (closed[current.node]) {
      continue;
    }
    closed[current.node] = true;

    if (current.node == goal) {
      break;
    }

    for (const EdgeId edge_id : g.outgoingEdges(current.node)) {
      const Edge& edge = g.edge(edge_id);
      if (!g.hasNode(edge.target) || closed[edge.target]) {
        continue;
      }

      const Scalar edge_cost = options.edge_cost_weight * edge.cost;
      if (!std::isfinite(edge_cost) || edge_cost < 0.0) {
        continue;
      }

      const Scalar candidate = distance[current.node] + edge_cost;
      if (candidate + kEpsilon >= distance[edge.target]) {
        continue;
      }

      distance[edge.target] = candidate;
      parent_node[edge.target] = current.node;
      parent_edge[edge.target] = edge_id;

      const Scalar heuristic =
          options.algorithm == SearchAlgorithm::kAStar
              ? options.heuristic_weight * Heuristic(g, edge.target, goal)
              : 0.0;
      open.push({edge.target, candidate + heuristic});
    }
  }

  if (!std::isfinite(distance[goal])) {
    result.status = SolveStatus::kInfeasible;
    return result;
  }

  std::vector<NodeId> reversed_nodes;
  std::vector<EdgeId> reversed_edges;
  for (NodeId node = goal; node != kInvalidNodeId; node = parent_node[node]) {
    reversed_nodes.push_back(node);
    if (node == start) {
      break;
    }
    reversed_edges.push_back(parent_edge[node]);
  }

  if (reversed_nodes.empty() || reversed_nodes.back() != start) {
    result.status = SolveStatus::kFailure;
    return result;
  }

  std::reverse(reversed_nodes.begin(), reversed_nodes.end());
  std::reverse(reversed_edges.begin(), reversed_edges.end());

  result.status = SolveStatus::kSuccess;
  result.nodes = std::move(reversed_nodes);
  result.edges = std::move(reversed_edges);
  result.cost = distance[goal];
  return result;
}

PathResult Solver::search(const Vec2& start,
                          const Vec2& goal,
                          const SearchOptions& options) const {
  const Graph& g = graph();
  const std::optional<NodeId> start_node = g.findContainingNode(start);
  const std::optional<NodeId> goal_node = g.findContainingNode(goal);
  if (!start_node || !goal_node) {
    PathResult result;
    result.status = SolveStatus::kInvalidInput;
    return result;
  }
  return search(*start_node, *goal_node, options);
}

TrajectoryResult Solver::solve(NodeId start,
                               NodeId goal,
                               const TrajectoryOptions& trajectory_options,
                               const SearchOptions& search_options) const {
  const PathResult path = search(start, goal, search_options);
  return BuildTrajectoryResult(graph(), path, trajectory_options, std::nullopt,
                               std::nullopt);
}

TrajectoryResult Solver::solve(const Vec2& start,
                               const Vec2& goal,
                               const TrajectoryOptions& trajectory_options,
                               const SearchOptions& search_options) const {
  const PathResult path = search(start, goal, search_options);
  return BuildTrajectoryResult(graph(), path, trajectory_options, start, goal);
}

}  // namespace cortado::gcs
