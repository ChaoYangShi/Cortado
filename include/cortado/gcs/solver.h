#pragma once

#include <functional>
#include <vector>

#include <cortado/core/types.h>
#include <cortado/gcs/graph.h>

namespace cortado::gcs {

enum class SearchAlgorithm {
  kDijkstra,
  kAStar
};

struct SearchOptions {
  SearchAlgorithm algorithm = SearchAlgorithm::kAStar;
  Scalar heuristic_weight = 1.0;
  Scalar edge_cost_weight = 1.0;
  Vec2 forward_direction = Vec2::Zero();
  Scalar min_forward_progress = 0.0;

  // When true, an edge is traversable only if it does not move backward in time
  // (target.midTime() + eps >= source.midTime()). Enforces the DAG structure of
  // a spacetime tube graph even if backward edges exist.
  bool enforce_time_monotonic = false;
};

struct TrajectoryOptions {
  std::size_t points_per_region = 1;
  Scalar length_weight = 1.0;
  Scalar smoothness_weight = 1.0;
  Scalar clearance_weight = 0.0;
  Scalar max_step = kInfinity;
  Vec2 forward_direction = Vec2::Zero();
  Scalar min_forward_progress = 0.0;
  bool enforce_initial_heading = false;
  Scalar initial_heading = 0.0;
  Scalar initial_heading_tangent_length = 0.0;
  bool enforce_final_heading = false;
  Scalar final_heading = 0.0;
  Scalar final_heading_tangent_length = 0.0;
};

struct PathResult {
  SolveStatus status = SolveStatus::kUnknown;
  std::vector<NodeId> nodes;
  std::vector<EdgeId> edges;
  Scalar cost = kInfinity;
};

struct Trajectory {
  std::vector<Vec2> points;
  std::vector<Scalar> time;
};

struct TrajectoryResult {
  SolveStatus status = SolveStatus::kUnknown;
  PathResult path;
  Trajectory trajectory;
  Scalar objective = kInfinity;
};

class Solver {
 public:
  explicit Solver(const Graph& graph);

  const Graph& graph() const;

  PathResult search(NodeId start,
                    NodeId goal,
                    const SearchOptions& options = SearchOptions{}) const;
  PathResult search(const Vec2& start,
                    const Vec2& goal,
                    const SearchOptions& options = SearchOptions{}) const;

  TrajectoryResult solve(NodeId start,
                         NodeId goal,
                         const TrajectoryOptions& trajectory_options =
                             TrajectoryOptions{},
                         const SearchOptions& search_options =
                             SearchOptions{}) const;
  TrajectoryResult solve(const Vec2& start,
                         const Vec2& goal,
                         const TrajectoryOptions& trajectory_options =
                             TrajectoryOptions{},
                         const SearchOptions& search_options =
                             SearchOptions{}) const;

 private:
  const Graph* graph_ = nullptr;
};

}  // namespace cortado::gcs
