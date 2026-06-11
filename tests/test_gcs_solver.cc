#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <cortado/cbf/cbf_filter.h>
#include <cortado/gcs/graph.h>
#include <cortado/gcs/solver.h>
#include <cortado/geometry/polygon.h>
#include <cortado/mpc/ackermann_mpc.h>

namespace {

using cortado::Scalar;
using cortado::SolveStatus;
using cortado::Vec2;

int failures = 0;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    ++failures;
  }
}

cortado::geometry::Polygon Box(Scalar x0, Scalar y0, Scalar x1, Scalar y1) {
  return cortado::geometry::Polygon::Box(Vec2(x0, y0), Vec2(x1, y1));
}

void TestGcsForwardSearch() {
  cortado::gcs::Graph graph;
  const auto start = graph.addNode(Box(-0.5, -0.5, 0.5, 0.5), Vec2(0.0, 0.0));
  const auto back = graph.addNode(Box(-1.5, -0.5, -0.5, 0.5), Vec2(-1.0, 0.0));
  const auto goal = graph.addNode(Box(1.5, -0.5, 2.5, 0.5), Vec2(2.0, 0.0));
  graph.addEdge(start, back, 0.1);
  graph.addEdge(back, goal, 0.1);
  graph.addEdge(start, goal, 10.0);

  cortado::gcs::SearchOptions search_options;
  search_options.forward_direction = Vec2(1.0, 0.0);
  search_options.min_forward_progress = 0.0;

  const cortado::gcs::Solver solver(graph);
  const auto result = solver.search(start, goal, search_options);
  Expect(result.status == SolveStatus::kSuccess, "forward GCS search succeeds");
  Expect(result.nodes.size() == 2 && result.nodes[1] == goal,
         "forward GCS search rejects backward warm-start edge");
}

void TestGcsInitialHeadingAndProgress() {
  cortado::gcs::Graph graph;
  const auto start = graph.addNode(Box(-0.5, -0.5, 0.5, 0.5), Vec2(0.0, 0.0));
  const auto mid = graph.addNode(Box(1.5, 1.5, 2.5, 2.5), Vec2(2.0, 2.0));
  const auto goal = graph.addNode(Box(3.5, -0.5, 4.5, 0.5), Vec2(4.0, 0.0));
  graph.addEdge(start, mid, 1.0);
  graph.addEdge(mid, goal, 1.0);

  cortado::gcs::TrajectoryOptions trajectory_options;
  trajectory_options.points_per_region = 4;
  trajectory_options.forward_direction = Vec2(1.0, 0.0);
  trajectory_options.min_forward_progress = 0.0;
  trajectory_options.enforce_initial_heading = true;
  trajectory_options.initial_heading = 0.0;
  trajectory_options.initial_heading_tangent_length = 1.0;
  trajectory_options.enforce_final_heading = true;
  trajectory_options.final_heading = 0.0;
  trajectory_options.final_heading_tangent_length = 1.0;

  const cortado::gcs::Solver solver(graph);
  const auto result = solver.solve(start, goal, trajectory_options);
  Expect(result.status == SolveStatus::kSuccess, "heading-constrained GCS solve succeeds");
  Expect(result.trajectory.points.size() > 2, "trajectory has samples");

  const Vec2 initial_delta =
      result.trajectory.points[1] - result.trajectory.points[0];
  const Vec2 final_delta =
      result.trajectory.points.back() -
      result.trajectory.points[result.trajectory.points.size() - 2];
  Expect(initial_delta.x() > 0.0, "initial tangent advances along heading");
  Expect(final_delta.x() > 0.0, "final tangent advances along heading");
  Expect(std::abs(result.trajectory.points.back().x() - 4.0) < 1.0e-9,
         "trajectory preserves goal x");
  Expect(std::abs(result.trajectory.points.back().y()) < 1.0e-9,
         "trajectory preserves goal y");
  for (std::size_t i = 1; i < result.trajectory.points.size(); ++i) {
    Expect(result.trajectory.points[i].x() + 1.0e-9 >=
               result.trajectory.points[i - 1].x(),
           "trajectory is monotonic in forward direction");
  }
}

void TestAckermannMpcBounds() {
  cortado::gcs::Trajectory reference;
  for (int i = 0; i <= 20; ++i) {
    reference.points.push_back(Vec2(static_cast<Scalar>(i), 0.0));
    reference.time.push_back(static_cast<Scalar>(i) * 0.1);
  }

  cortado::mpc::AckermannMpcOptions options;
  options.dt = 0.1;
  options.horizon_steps = 12;
  options.max_acceleration = 1.0;
  options.max_deceleration = 2.0;
  options.max_steering_rate = 0.2;
  options.max_steering = 0.3;
  options.max_speed = 3.0;
  options.reference_speed = 2.0;

  cortado::mpc::AckermannMpc mpc(options);
  cortado::mpc::AckermannState initial;
  initial.speed = 0.5;
  const auto result = mpc.solve(initial, reference);
  Expect(result.status == SolveStatus::kSuccess, "Ackermann MPC succeeds");
  Expect(result.trajectory.states.size() == options.horizon_steps + 1,
         "Ackermann MPC emits horizon states");
  for (const auto& control : result.trajectory.controls) {
    Expect(control.acceleration <= options.max_acceleration + 1.0e-9,
           "MPC acceleration respects upper bound");
    Expect(control.acceleration >= -options.max_deceleration - 1.0e-9,
           "MPC acceleration respects lower bound");
    Expect(std::abs(control.steering_rate) <=
               options.max_steering_rate + 1.0e-9,
           "MPC steering rate respects bound");
  }
  for (const auto& state : result.trajectory.states) {
    Expect(state.speed <= options.max_speed + 1.0e-9,
           "MPC speed respects bound");
    Expect(std::abs(state.steering) <= options.max_steering + 1.0e-9,
           "MPC steering respects bound");
  }
}

void TestAckermannCbfPredictAndFilter() {
  cortado::cbf::CbfOptions options;
  options.model = cortado::cbf::DynamicsModel::kAckermannKinematic;
  options.dt = 0.2;
  options.alpha_1 = 4.0;
  options.max_speed = 5.0;
  options.max_acceleration = 3.0;
  options.max_deceleration = 5.0;
  options.max_steering = 0.4;
  options.max_steering_rate = 0.5;

  cortado::cbf::CbfFilter filter(options);
  filter.setObstacles({Box(1.0, -1.0, 2.0, 1.0)});

  cortado::cbf::AckermannRobotState state;
  state.x = 0.0;
  state.y = 0.0;
  state.heading = 0.0;
  state.speed = 4.0;

  cortado::cbf::AckermannControl nominal;
  nominal.acceleration = 3.0;
  nominal.steering_rate = 0.0;
  const auto result = filter.filterAckermann(state, nominal);
  Expect(result.status == SolveStatus::kSuccess,
         "Ackermann CBF returns feasible filtered control");
  Expect(result.control.acceleration < nominal.acceleration,
         "Ackermann CBF reduces acceleration near obstacle");
  Expect(result.control.acceleration >= -options.max_deceleration - 1.0e-9,
         "Ackermann CBF respects deceleration bound");
}

void TestGcsTransitionStaysOnCorridor() {
  // Two regions overlap only in a tall strip far above the start->goal
  // corridor. The overlap centroid sits at y=2.5, but the straight corridor
  // runs along y=0. The trajectory must hug the corridor rather than detour up
  // to the overlap centroid.
  cortado::gcs::Graph graph;
  graph.addNode(Box(-1.0, -1.0, 3.0, 6.0), Vec2(1.0, 2.5), "left");
  graph.addNode(Box(2.0, -1.0, 7.0, 6.0), Vec2(6.0, 2.5), "right");
  graph.connectOverlappingRegions(1.0e-6, true);

  cortado::gcs::TrajectoryOptions trajectory_options;
  trajectory_options.points_per_region = 6;
  trajectory_options.forward_direction = Vec2(1.0, 0.0);

  const cortado::gcs::Solver solver(graph);
  const auto result = solver.solve(Vec2(0.0, 0.0), Vec2(6.0, 0.0),
                                   trajectory_options);
  Expect(result.status == SolveStatus::kSuccess,
         "corridor GCS solve succeeds");

  Scalar max_y = 0.0;
  for (const auto& point : result.trajectory.points) {
    max_y = std::max(max_y, std::abs(point.y()));
  }
  // The bare-centroid waypoint would push the peak to ~2.5; the corridor
  // projection keeps it near the straight line.
  Expect(max_y < 1.0,
         "transition waypoint stays on corridor instead of overlap centroid");
}

}  // namespace

int main() {
  TestGcsForwardSearch();
  TestGcsInitialHeadingAndProgress();
  TestGcsTransitionStaysOnCorridor();
  TestAckermannMpcBounds();
  TestAckermannCbfPredictAndFilter();
  if (failures != 0) {
    std::cerr << failures << " test expectation(s) failed\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
