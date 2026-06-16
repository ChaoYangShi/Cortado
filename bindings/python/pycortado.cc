#include <cortado/cbf/cbf_filter.h>
#include <cortado/gcs/graph.h>
#include <cortado/gcs/solver.h>
#include <cortado/geometry/half_space.h>
#include <cortado/geometry/polygon.h>
#include <cortado/geometry/ray_caster.h>
#include <cortado/mpc/ackermann_mpc.h>
#include <cortado/st/corridor_builder.h>
#include <cortado/st/ego_predictor.h>
#include <cortado/st/relative_transform.h>
#include <cortado/st/spacetime_planner.h>
#include <cortado/st/spacetime_region.h>
#include <cortado/st/time_allocation.h>

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace py = pybind11;

#define CORTADO_RW(cls, member) def_readwrite(#member, &cls::member)
#define CORTADO_RO(cls, member) def_readonly(#member, &cls::member)

namespace cortado {
namespace {

struct DynamicObstacle {
  Vec2 position = Vec2::Zero();
  Vec2 velocity = Vec2::Zero();
  Vec2 size = Vec2::Ones();
  std::string name;
};

struct DynamicObstaclePredictionOptions {
  Scalar horizon = 7.0;
  Scalar sample_dt = 0.1;
  Scalar lookahead = 2.0;
  Vec2 inflation = Vec2::Zero();
};

geometry::Polygon FootprintAt(const DynamicObstacle& obstacle, Scalar time) {
  const Vec2 half_size = 0.5 * obstacle.size;
  const Vec2 center = obstacle.position + obstacle.velocity * time;
  return geometry::Polygon::Box(center - half_size, center + half_size);
}

std::vector<geometry::Polygon> PredictDynamicObstaclePolygons(
    const std::vector<DynamicObstacle>& obstacles,
    const DynamicObstaclePredictionOptions& options) {
  if (options.sample_dt <= 0.0 || options.horizon < 0.0 ||
      options.lookahead < 0.0) {
    return {};
  }

  const Scalar horizon = std::min(options.horizon, options.lookahead);
  const std::size_t sample_count =
      static_cast<std::size_t>(std::floor(horizon / options.sample_dt)) + 1;

  std::vector<geometry::Polygon> polygons;
  polygons.reserve(obstacles.size() * sample_count);
  for (const DynamicObstacle& obstacle : obstacles) {
    for (std::size_t i = 0; i < sample_count; ++i) {
      const Scalar t =
          std::min(horizon, static_cast<Scalar>(i) * options.sample_dt);
      const Vec2 half_size = 0.5 * obstacle.size + options.inflation;
      const Vec2 center = obstacle.position + obstacle.velocity * t;
      polygons.push_back(
          geometry::Polygon::Box(center - half_size, center + half_size));
    }
  }
  return polygons;
}

std::vector<geometry::Polygon> CurrentDynamicObstaclePolygons(
    const std::vector<DynamicObstacle>& obstacles,
    const Vec2& inflation = Vec2::Zero()) {
  std::vector<geometry::Polygon> polygons;
  polygons.reserve(obstacles.size());
  for (const DynamicObstacle& obstacle : obstacles) {
    const Vec2 half_size = 0.5 * obstacle.size + inflation;
    const Vec2 center = obstacle.position;
    polygons.push_back(
        geometry::Polygon::Box(center - half_size, center + half_size));
  }
  return polygons;
}

void BindCore(py::module_& m) {
  py::enum_<SolveStatus>(m, "SolveStatus")
      .value("UNKNOWN", SolveStatus::kUnknown)
      .value("SUCCESS", SolveStatus::kSuccess)
      .value("INFEASIBLE", SolveStatus::kInfeasible)
      .value("UNBOUNDED", SolveStatus::kUnbounded)
      .value("MAX_ITERATIONS", SolveStatus::kMaxIterations)
      .value("INVALID_INPUT", SolveStatus::kInvalidInput)
      .value("FAILURE", SolveStatus::kFailure);

  m.attr("EPSILON") = kEpsilon;
  m.attr("INFINITY") = kInfinity;
}

void BindGeometry(py::module_& m) {
  py::class_<geometry::HalfSpace>(m, "HalfSpace")
      .def(py::init<>())
      .def(py::init<const Vec2&, Scalar>(), py::arg("normal"), py::arg("offset"))
      .def_static("from_point_normal", &geometry::HalfSpace::FromPointNormal,
                  py::arg("point"), py::arg("outward_normal"))
      .def_static("from_line_segment", &geometry::HalfSpace::FromLineSegment,
                  py::arg("start"), py::arg("end"))
      .def_readwrite("normal", &geometry::HalfSpace::normal)
      .def_readwrite("offset", &geometry::HalfSpace::offset)
      .def("signed_distance", &geometry::HalfSpace::signedDistance,
           py::arg("point"))
      .def("contains", &geometry::HalfSpace::contains, py::arg("point"),
           py::arg("eps") = kEpsilon)
      .def("is_valid", &geometry::HalfSpace::isValid,
           py::arg("eps") = kEpsilon)
      .def("normalized", &geometry::HalfSpace::normalized,
           py::arg("eps") = kEpsilon);

  py::class_<geometry::Polygon>(m, "Polygon")
      .def(py::init<>())
      .def(py::init<std::vector<Vec2>>(), py::arg("vertices"))
      .def_static("box", &geometry::Polygon::Box, py::arg("min_corner"),
                  py::arg("max_corner"))
      .def_static("from_half_spaces", &geometry::Polygon::FromHalfSpaces,
                  py::arg("half_spaces"), py::arg("bounding_domain"))
      .def_property_readonly("vertices", &geometry::Polygon::vertices)
      .def_property_readonly("half_spaces", &geometry::Polygon::halfSpaces)
      .def("empty", &geometry::Polygon::empty)
      .def("size", &geometry::Polygon::size)
      .def("area", &geometry::Polygon::area)
      .def("centroid", &geometry::Polygon::centroid)
      .def("contains", &geometry::Polygon::contains, py::arg("point"),
           py::arg("eps") = kEpsilon)
      .def("overlaps", &geometry::Polygon::overlaps, py::arg("other"),
           py::arg("eps") = kEpsilon)
      .def("is_convex", &geometry::Polygon::isConvex,
           py::arg("eps") = kEpsilon)
      .def("is_valid", &geometry::Polygon::isValid,
           py::arg("eps") = kEpsilon)
      .def("intersect_half_space",
           py::overload_cast<const geometry::HalfSpace&, Scalar>(
               &geometry::Polygon::intersect, py::const_),
           py::arg("half_space"), py::arg("eps") = kEpsilon)
      .def("intersect",
           py::overload_cast<const geometry::Polygon&, Scalar>(
               &geometry::Polygon::intersect, py::const_),
           py::arg("other"), py::arg("eps") = kEpsilon)
      .def("overlap_region", &geometry::Polygon::overlapRegion,
           py::arg("other"), py::arg("eps") = kEpsilon)
      .def("set_vertices", &geometry::Polygon::setVertices, py::arg("vertices"))
      .def("ensure_counter_clockwise",
           &geometry::Polygon::ensureCounterClockwise)
      .def("rebuild_half_spaces", &geometry::Polygon::rebuildHalfSpaces);

  py::class_<geometry::Ray>(m, "Ray")
      .def(py::init<>())
      .CORTADO_RW(geometry::Ray, origin)
      .CORTADO_RW(geometry::Ray, direction);

  py::class_<geometry::RayHit>(m, "RayHit")
      .def(py::init<>())
      .CORTADO_RW(geometry::RayHit, hit)
      .CORTADO_RW(geometry::RayHit, distance)
      .CORTADO_RW(geometry::RayHit, point)
      .CORTADO_RW(geometry::RayHit, normal)
      .CORTADO_RW(geometry::RayHit, obstacle_index);

  py::class_<geometry::SegmentObstacle>(m, "SegmentObstacle")
      .def(py::init<>())
      .CORTADO_RW(geometry::SegmentObstacle, start)
      .CORTADO_RW(geometry::SegmentObstacle, end);

  py::class_<geometry::RayCasterOptions>(m, "RayCasterOptions")
      .def(py::init<>())
      .CORTADO_RW(geometry::RayCasterOptions, max_range)
      .CORTADO_RW(geometry::RayCasterOptions, epsilon)
      .CORTADO_RW(geometry::RayCasterOptions, normalize_directions);

  py::class_<geometry::InflationOptions>(m, "InflationOptions")
      .def(py::init<>())
      .CORTADO_RW(geometry::InflationOptions, max_iterations)
      .CORTADO_RW(geometry::InflationOptions, num_rays)
      .CORTADO_RW(geometry::InflationOptions, max_radius)
      .CORTADO_RW(geometry::InflationOptions, min_area_growth)
      .CORTADO_RW(geometry::InflationOptions, epsilon);

  py::class_<geometry::InflationResult>(m, "InflationResult")
      .def(py::init<>())
      .CORTADO_RW(geometry::InflationResult, status)
      .CORTADO_RW(geometry::InflationResult, region)
      .CORTADO_RW(geometry::InflationResult, separating_half_spaces)
      .CORTADO_RW(geometry::InflationResult, iterations);

  py::class_<geometry::RayCaster>(m, "RayCaster")
      .def(py::init<>())
      .def(py::init<std::vector<geometry::Polygon>, geometry::RayCasterOptions>(),
           py::arg("obstacles"),
           py::arg("options") = geometry::RayCasterOptions{})
      .def("set_options", &geometry::RayCaster::setOptions)
      .def_property_readonly("options", &geometry::RayCaster::options)
      .def("set_obstacles", &geometry::RayCaster::setObstacles)
      .def_property_readonly("obstacles", &geometry::RayCaster::obstacles)
      .def("cast", &geometry::RayCaster::cast, py::arg("ray"))
      .def("cast_fan", &geometry::RayCaster::castFan, py::arg("origin"),
           py::arg("directions"))
      .def("inflate_convex_region", &geometry::RayCaster::inflateConvexRegion,
           py::arg("seed"), py::arg("domain"),
           py::arg("options") = geometry::InflationOptions{})
      .def("separating_half_spaces", &geometry::RayCaster::separatingHalfSpaces,
           py::arg("seed"), py::arg("max_radius"));

  py::class_<DynamicObstacle>(m, "DynamicObstacle")
      .def(py::init<>())
      .def_readwrite("position", &DynamicObstacle::position)
      .def_readwrite("velocity", &DynamicObstacle::velocity)
      .def_readwrite("size", &DynamicObstacle::size)
      .def_readwrite("name", &DynamicObstacle::name)
      .def("footprint", &FootprintAt, py::arg("time") = 0.0);

  py::class_<DynamicObstaclePredictionOptions>(
      m, "DynamicObstaclePredictionOptions")
      .def(py::init<>())
      .def_readwrite("horizon", &DynamicObstaclePredictionOptions::horizon)
      .def_readwrite("sample_dt", &DynamicObstaclePredictionOptions::sample_dt)
      .def_readwrite("lookahead", &DynamicObstaclePredictionOptions::lookahead)
      .def_readwrite("inflation", &DynamicObstaclePredictionOptions::inflation);

  m.def("predict_dynamic_obstacle_polygons", &PredictDynamicObstaclePolygons,
        py::arg("obstacles"),
        py::arg("options") = DynamicObstaclePredictionOptions{});
  m.def("current_dynamic_obstacle_polygons", &CurrentDynamicObstaclePolygons,
        py::arg("obstacles"), py::arg("inflation") = Vec2::Zero());
}

void BindGcs(py::module_& m) {
  py::enum_<gcs::SearchAlgorithm>(m, "SearchAlgorithm")
      .value("DIJKSTRA", gcs::SearchAlgorithm::kDijkstra)
      .value("ASTAR", gcs::SearchAlgorithm::kAStar);

  py::class_<gcs::Node>(m, "Node")
      .def_readwrite("id", &gcs::Node::id)
      .def_readwrite("region", &gcs::Node::region)
      .def_readwrite("representative", &gcs::Node::representative)
      .def_readwrite("name", &gcs::Node::name);

  py::class_<gcs::Edge>(m, "Edge")
      .def_readwrite("id", &gcs::Edge::id)
      .def_readwrite("source", &gcs::Edge::source)
      .def_readwrite("target", &gcs::Edge::target)
      .def_readwrite("cost", &gcs::Edge::cost)
      .def_readwrite("transition_region", &gcs::Edge::transition_region)
      .def_readwrite("name", &gcs::Edge::name);

  py::class_<gcs::Graph>(m, "Graph")
      .def(py::init<>())
      .def("add_node", &gcs::Graph::addNode, py::arg("region"),
           py::arg("representative") = Vec2::Zero(), py::arg("name") = "")
      .def("add_edge", &gcs::Graph::addEdge, py::arg("source"),
           py::arg("target"), py::arg("cost") = 1.0, py::arg("name") = "")
      .def("has_node", &gcs::Graph::hasNode)
      .def("has_edge", &gcs::Graph::hasEdge)
      .def("node", py::overload_cast<gcs::NodeId>(&gcs::Graph::node),
           py::return_value_policy::reference_internal)
      .def("edge", py::overload_cast<gcs::EdgeId>(&gcs::Graph::edge),
           py::return_value_policy::reference_internal)
      .def_property_readonly("nodes", &gcs::Graph::nodes)
      .def_property_readonly("edges", &gcs::Graph::edges)
      .def("outgoing_edges", &gcs::Graph::outgoingEdges)
      .def("incoming_edges", &gcs::Graph::incomingEdges)
      .def("neighbors", &gcs::Graph::neighbors)
      .def("find_containing_node", &gcs::Graph::findContainingNode,
           py::arg("point"), py::arg("eps") = kEpsilon)
      .def("connect_overlapping_regions",
           &gcs::Graph::connectOverlappingRegions,
           py::arg("min_overlap_area") = kEpsilon,
           py::arg("bidirectional") = true)
      .def("clear", &gcs::Graph::clear);

  py::class_<gcs::SearchOptions>(m, "SearchOptions")
      .def(py::init<>())
      .def_readwrite("algorithm", &gcs::SearchOptions::algorithm)
      .def_readwrite("heuristic_weight", &gcs::SearchOptions::heuristic_weight)
      .def_readwrite("edge_cost_weight", &gcs::SearchOptions::edge_cost_weight)
      .def_readwrite("forward_direction", &gcs::SearchOptions::forward_direction)
      .def_readwrite("min_forward_progress",
                     &gcs::SearchOptions::min_forward_progress);

  py::class_<gcs::TrajectoryOptions>(m, "TrajectoryOptions")
      .def(py::init<>())
      .def_readwrite("points_per_region",
                     &gcs::TrajectoryOptions::points_per_region)
      .def_readwrite("length_weight", &gcs::TrajectoryOptions::length_weight)
      .def_readwrite("smoothness_weight",
                     &gcs::TrajectoryOptions::smoothness_weight)
      .def_readwrite("clearance_weight",
                     &gcs::TrajectoryOptions::clearance_weight)
      .def_readwrite("max_step", &gcs::TrajectoryOptions::max_step)
      .def_readwrite("forward_direction",
                     &gcs::TrajectoryOptions::forward_direction)
      .def_readwrite("min_forward_progress",
                     &gcs::TrajectoryOptions::min_forward_progress)
      .def_readwrite("enforce_initial_heading",
                     &gcs::TrajectoryOptions::enforce_initial_heading)
      .def_readwrite("initial_heading",
                     &gcs::TrajectoryOptions::initial_heading)
      .def_readwrite("initial_heading_tangent_length",
                     &gcs::TrajectoryOptions::initial_heading_tangent_length)
      .def_readwrite("enforce_final_heading",
                     &gcs::TrajectoryOptions::enforce_final_heading)
      .def_readwrite("final_heading",
                     &gcs::TrajectoryOptions::final_heading)
      .def_readwrite("final_heading_tangent_length",
                     &gcs::TrajectoryOptions::final_heading_tangent_length);

  py::class_<gcs::PathResult>(m, "PathResult")
      .def_readwrite("status", &gcs::PathResult::status)
      .def_readwrite("nodes", &gcs::PathResult::nodes)
      .def_readwrite("edges", &gcs::PathResult::edges)
      .def_readwrite("cost", &gcs::PathResult::cost);

  py::class_<gcs::Trajectory>(m, "Trajectory")
      .def(py::init<>())
      .def_readwrite("points", &gcs::Trajectory::points)
      .def_readwrite("time", &gcs::Trajectory::time);

  py::class_<gcs::TrajectoryResult>(m, "TrajectoryResult")
      .def_readwrite("status", &gcs::TrajectoryResult::status)
      .def_readwrite("path", &gcs::TrajectoryResult::path)
      .def_readwrite("trajectory", &gcs::TrajectoryResult::trajectory)
      .def_readwrite("objective", &gcs::TrajectoryResult::objective);

  py::class_<gcs::Solver>(m, "Solver")
      .def(py::init<const gcs::Graph&>(), py::keep_alive<1, 2>())
      .def("search",
           py::overload_cast<gcs::NodeId, gcs::NodeId,
                             const gcs::SearchOptions&>(&gcs::Solver::search,
                                                        py::const_),
           py::arg("start"), py::arg("goal"),
           py::arg("options") = gcs::SearchOptions{})
      .def("search_points",
           py::overload_cast<const Vec2&, const Vec2&,
                             const gcs::SearchOptions&>(&gcs::Solver::search,
                                                        py::const_),
           py::arg("start"), py::arg("goal"),
           py::arg("options") = gcs::SearchOptions{})
      .def("solve",
           py::overload_cast<gcs::NodeId, gcs::NodeId,
                             const gcs::TrajectoryOptions&,
                             const gcs::SearchOptions&>(&gcs::Solver::solve,
                                                        py::const_),
           py::arg("start"), py::arg("goal"),
           py::arg("trajectory_options") = gcs::TrajectoryOptions{},
           py::arg("search_options") = gcs::SearchOptions{})
      .def("solve_points",
           py::overload_cast<const Vec2&, const Vec2&,
                             const gcs::TrajectoryOptions&,
                             const gcs::SearchOptions&>(&gcs::Solver::solve,
                                                        py::const_),
           py::arg("start"), py::arg("goal"),
           py::arg("trajectory_options") = gcs::TrajectoryOptions{},
           py::arg("search_options") = gcs::SearchOptions{});

  m.attr("GcsSolver") = m.attr("Solver");
}

void BindCbf(py::module_& m) {
  py::enum_<cbf::DynamicsModel>(m, "DynamicsModel")
      .value("SINGLE_INTEGRATOR_2D", cbf::DynamicsModel::kSingleIntegrator2D)
      .value("DOUBLE_INTEGRATOR_2D", cbf::DynamicsModel::kDoubleIntegrator2D)
      .value("ACKERMANN_KINEMATIC", cbf::DynamicsModel::kAckermannKinematic);

  py::class_<cbf::CbfConstraint>(m, "CbfConstraint")
      .def(py::init<>())
      .def_readwrite("a", &cbf::CbfConstraint::a)
      .def_readwrite("b", &cbf::CbfConstraint::b);

  py::class_<cbf::CbfOptions>(m, "CbfOptions")
      .def(py::init<>())
      .def_readwrite("model", &cbf::CbfOptions::model)
      .def_readwrite("dt", &cbf::CbfOptions::dt)
      .def_readwrite("alpha_1", &cbf::CbfOptions::alpha_1)
      .def_readwrite("alpha_2", &cbf::CbfOptions::alpha_2)
      .def_readwrite("position_gain", &cbf::CbfOptions::position_gain)
      .def_readwrite("velocity_gain", &cbf::CbfOptions::velocity_gain)
      .def_readwrite("max_velocity", &cbf::CbfOptions::max_velocity)
      .def_readwrite("max_control", &cbf::CbfOptions::max_control)
      .def_readwrite("wheelbase", &cbf::CbfOptions::wheelbase)
      .def_readwrite("min_speed", &cbf::CbfOptions::min_speed)
      .def_readwrite("max_speed", &cbf::CbfOptions::max_speed)
      .def_readwrite("max_acceleration", &cbf::CbfOptions::max_acceleration)
      .def_readwrite("max_deceleration", &cbf::CbfOptions::max_deceleration)
      .def_readwrite("max_steering", &cbf::CbfOptions::max_steering)
      .def_readwrite("max_steering_rate", &cbf::CbfOptions::max_steering_rate)
      .def_readwrite("ackermann_linearization_epsilon",
                     &cbf::CbfOptions::ackermann_linearization_epsilon)
      .def_readwrite("epsilon", &cbf::CbfOptions::epsilon)
      .def_readwrite("projection_iterations",
                     &cbf::CbfOptions::projection_iterations);

  py::class_<cbf::RobotState>(m, "RobotState")
      .def(py::init<>())
      .def_readwrite("position", &cbf::RobotState::position)
      .def_readwrite("velocity", &cbf::RobotState::velocity);

  py::class_<cbf::AckermannRobotState>(m, "AckermannRobotState")
      .def(py::init<>())
      .def_readwrite("x", &cbf::AckermannRobotState::x)
      .def_readwrite("y", &cbf::AckermannRobotState::y)
      .def_readwrite("heading", &cbf::AckermannRobotState::heading)
      .def_readwrite("speed", &cbf::AckermannRobotState::speed)
      .def_readwrite("steering", &cbf::AckermannRobotState::steering);

  py::class_<cbf::AckermannControl>(m, "AckermannControl")
      .def(py::init<>())
      .def_readwrite("acceleration", &cbf::AckermannControl::acceleration)
      .def_readwrite("steering_rate", &cbf::AckermannControl::steering_rate);

  py::class_<cbf::CbfResult>(m, "CbfResult")
      .def_readwrite("status", &cbf::CbfResult::status)
      .def_readwrite("control", &cbf::CbfResult::control)
      .def_readwrite("active_constraints",
                     &cbf::CbfResult::active_constraints)
      .def_readwrite("min_barrier_value", &cbf::CbfResult::min_barrier_value);

  py::class_<cbf::AckermannCbfResult>(m, "AckermannCbfResult")
      .def_readwrite("status", &cbf::AckermannCbfResult::status)
      .def_readwrite("control", &cbf::AckermannCbfResult::control)
      .def_readwrite("active_constraints",
                     &cbf::AckermannCbfResult::active_constraints)
      .def_readwrite("min_barrier_value",
                     &cbf::AckermannCbfResult::min_barrier_value);

  py::class_<cbf::TrajectoryCommand>(m, "TrajectoryCommand")
      .def_readwrite("status", &cbf::TrajectoryCommand::status)
      .def_readwrite("target_position", &cbf::TrajectoryCommand::target_position)
      .def_readwrite("target_velocity", &cbf::TrajectoryCommand::target_velocity)
      .def_readwrite("nominal_control", &cbf::TrajectoryCommand::nominal_control)
      .def_readwrite("segment_index", &cbf::TrajectoryCommand::segment_index);

  py::class_<cbf::CbfFilter>(m, "CbfFilter")
      .def(py::init<cbf::CbfOptions>(), py::arg("options") = cbf::CbfOptions{})
      .def("set_options", &cbf::CbfFilter::setOptions)
      .def_property_readonly("options", &cbf::CbfFilter::options)
      .def("set_obstacles", &cbf::CbfFilter::setObstacles)
      .def_property_readonly("obstacles", &cbf::CbfFilter::obstacles)
      .def("set_safe_region", &cbf::CbfFilter::setSafeRegion)
      .def("clear_safe_region", &cbf::CbfFilter::clearSafeRegion)
      .def("safe_region", &cbf::CbfFilter::safeRegion)
      .def("set_spacetime_walls", &cbf::CbfFilter::setSpacetimeWalls,
           py::arg("walls"))
      .def("clear_spacetime_walls", &cbf::CbfFilter::clearSpacetimeWalls)
      .def("spacetime_walls", &cbf::CbfFilter::spacetimeWalls)
      .def("filter", &cbf::CbfFilter::filter, py::arg("state"),
           py::arg("nominal_control"))
      .def("filter_at_time", &cbf::CbfFilter::filterAtTime, py::arg("state"),
           py::arg("nominal_control"), py::arg("time"))
      .def("filter_ackermann", &cbf::CbfFilter::filterAckermann,
           py::arg("state"), py::arg("nominal_control"), py::arg("time") = 0.0)
      .def("filter_trajectory", &cbf::CbfFilter::filterTrajectory,
           py::arg("state"), py::arg("trajectory"), py::arg("time"))
      .def("barrier_value", &cbf::CbfFilter::barrierValue, py::arg("state"),
           py::arg("half_space"))
      .def("build_constraints", &cbf::CbfFilter::buildConstraints,
           py::arg("state"))
      .def("build_ackermann_constraints",
           &cbf::CbfFilter::buildAckermannConstraints, py::arg("state"),
           py::arg("linearization_control") = cbf::AckermannControl{},
           py::arg("time") = 0.0)
      .def("nominal_control_from_trajectory",
           &cbf::CbfFilter::nominalControlFromTrajectory, py::arg("state"),
           py::arg("trajectory"), py::arg("time"))
      .def("predict_ackermann", &cbf::CbfFilter::predictAckermann,
           py::arg("state"), py::arg("control"));
}

void BindMpc(py::module_& m) {
  py::class_<mpc::AckermannState>(m, "MpcAckermannState")
      .def(py::init<>())
      .def_readwrite("x", &mpc::AckermannState::x)
      .def_readwrite("y", &mpc::AckermannState::y)
      .def_readwrite("heading", &mpc::AckermannState::heading)
      .def_readwrite("speed", &mpc::AckermannState::speed)
      .def_readwrite("steering", &mpc::AckermannState::steering);

  py::class_<mpc::AckermannControl>(m, "MpcAckermannControl")
      .def(py::init<>())
      .def_readwrite("acceleration", &mpc::AckermannControl::acceleration)
      .def_readwrite("steering_rate", &mpc::AckermannControl::steering_rate);

  py::class_<mpc::AckermannMpcOptions>(m, "AckermannMpcOptions")
      .def(py::init<>())
      .def_readwrite("dt", &mpc::AckermannMpcOptions::dt)
      .def_readwrite("horizon_steps",
                     &mpc::AckermannMpcOptions::horizon_steps)
      .def_readwrite("wheelbase", &mpc::AckermannMpcOptions::wheelbase)
      .def_readwrite("max_speed", &mpc::AckermannMpcOptions::max_speed)
      .def_readwrite("min_speed", &mpc::AckermannMpcOptions::min_speed)
      .def_readwrite("max_acceleration",
                     &mpc::AckermannMpcOptions::max_acceleration)
      .def_readwrite("max_deceleration",
                     &mpc::AckermannMpcOptions::max_deceleration)
      .def_readwrite("max_steering",
                     &mpc::AckermannMpcOptions::max_steering)
      .def_readwrite("max_steering_rate",
                     &mpc::AckermannMpcOptions::max_steering_rate)
      .def_readwrite("max_yaw_rate",
                     &mpc::AckermannMpcOptions::max_yaw_rate)
      .def_readwrite("position_gain",
                     &mpc::AckermannMpcOptions::position_gain)
      .def_readwrite("heading_gain",
                     &mpc::AckermannMpcOptions::heading_gain)
      .def_readwrite("speed_gain", &mpc::AckermannMpcOptions::speed_gain)
      .def_readwrite("lookahead_time",
                     &mpc::AckermannMpcOptions::lookahead_time)
      .def_readwrite("reference_speed",
                     &mpc::AckermannMpcOptions::reference_speed)
      .def_readwrite("progress_direction_weight",
                     &mpc::AckermannMpcOptions::progress_direction_weight)
      .def_readwrite("forward_direction",
                     &mpc::AckermannMpcOptions::forward_direction);

  py::class_<mpc::AckermannTrajectory>(m, "AckermannTrajectory")
      .def_readwrite("states", &mpc::AckermannTrajectory::states)
      .def_readwrite("controls", &mpc::AckermannTrajectory::controls)
      .def_readwrite("time", &mpc::AckermannTrajectory::time);

  py::class_<mpc::AckermannMpcResult>(m, "AckermannMpcResult")
      .def_readwrite("status", &mpc::AckermannMpcResult::status)
      .def_readwrite("trajectory", &mpc::AckermannMpcResult::trajectory)
      .def_readwrite("tracking_error", &mpc::AckermannMpcResult::tracking_error);

  py::class_<mpc::AckermannMpc>(m, "AckermannMpc")
      .def(py::init<mpc::AckermannMpcOptions>(),
           py::arg("options") = mpc::AckermannMpcOptions{})
      .def("set_options", &mpc::AckermannMpc::setOptions)
      .def_property_readonly("options", &mpc::AckermannMpc::options)
      .def("solve", &mpc::AckermannMpc::solve, py::arg("initial_state"),
           py::arg("reference"))
      .def("step", &mpc::AckermannMpc::step, py::arg("state"),
           py::arg("control"));

  m.def("normalize_angle", &mpc::normalizeAngle, py::arg("angle"));
  m.def("ackermann_position", &mpc::position, py::arg("state"));
}

void BindSt(py::module_& m) {
  py::class_<st::SpacetimeHalfSpace>(m, "SpacetimeHalfSpace")
      .def(py::init<>())
      .CORTADO_RW(st::SpacetimeHalfSpace, normal_xy)
      .CORTADO_RW(st::SpacetimeHalfSpace, normal_t)
      .CORTADO_RW(st::SpacetimeHalfSpace, offset)
      .def("evaluate_at", &st::SpacetimeHalfSpace::evaluateAt, py::arg("t"))
      .def("is_valid", &st::SpacetimeHalfSpace::isValid,
           py::arg("eps") = kEpsilon);

  py::class_<st::RelativeTransform>(m, "RelativeTransform")
      .def(py::init<>())
      .def(py::init<const Vec2&, const Vec2&, Scalar>(), py::arg("origin"),
           py::arg("reference_velocity"), py::arg("t0") = 0.0)
      .CORTADO_RW(st::RelativeTransform, origin)
      .CORTADO_RW(st::RelativeTransform, reference_velocity)
      .CORTADO_RW(st::RelativeTransform, t0)
      .def("to_relative", &st::RelativeTransform::toRelative,
           py::arg("absolute_position"), py::arg("t"))
      .def("to_absolute", &st::RelativeTransform::toAbsolute,
           py::arg("relative_position"), py::arg("t"))
      .def("footprint_to_relative", &st::RelativeTransform::footprintToRelative,
           py::arg("absolute"), py::arg("t"))
      .def("inverse_transform", &st::RelativeTransform::inverseTransform,
           py::arg("relative"));

  py::class_<st::SpacetimeRegion>(m, "SpacetimeRegion")
      .def(py::init<>())
      .def(py::init<geometry::Polygon, Scalar, Scalar>(), py::arg("spatial"),
           py::arg("t_min"), py::arg("t_max"))
      .CORTADO_RW(st::SpacetimeRegion, spatial)
      .CORTADO_RW(st::SpacetimeRegion, t_min)
      .CORTADO_RW(st::SpacetimeRegion, t_max)
      .CORTADO_RW(st::SpacetimeRegion, seed)
      .CORTADO_RW(st::SpacetimeRegion, has_seed)
      .def("duration", &st::SpacetimeRegion::duration)
      .def("mid_time", &st::SpacetimeRegion::midTime)
      .def("representative", &st::SpacetimeRegion::representative)
      .def("overlaps", &st::SpacetimeRegion::overlaps, py::arg("other"),
           py::arg("min_overlap_area") = kEpsilon, py::arg("eps") = kEpsilon);

  py::class_<st::EgoPrediction>(m, "EgoPrediction")
      .def(py::init<>())
      .CORTADO_RW(st::EgoPrediction, positions)
      .CORTADO_RW(st::EgoPrediction, times)
      .def("position_at", &st::EgoPrediction::positionAt, py::arg("t"))
      .def("is_valid", &st::EgoPrediction::isValid);

  py::class_<st::ManeuverCommand>(m, "ManeuverCommand")
      .def(py::init<>())
      .CORTADO_RW(st::ManeuverCommand, target_lateral)
      .CORTADO_RW(st::ManeuverCommand, lateral_transition_time);

  py::class_<st::EgoPredictionOptions>(m, "EgoPredictionOptions")
      .def(py::init<>())
      .CORTADO_RW(st::EgoPredictionOptions, start_position)
      .CORTADO_RW(st::EgoPredictionOptions, travel_direction)
      .CORTADO_RW(st::EgoPredictionOptions, initial_speed)
      .CORTADO_RW(st::EgoPredictionOptions, longitudinal_acceleration)
      .CORTADO_RW(st::EgoPredictionOptions, t0)
      .CORTADO_RW(st::EgoPredictionOptions, horizon)
      .CORTADO_RW(st::EgoPredictionOptions, dt)
      .CORTADO_RW(st::EgoPredictionOptions, command);

  m.def("predict_ego_kinematic", &st::PredictEgoKinematic, py::arg("options"));

  m.def("warm_start_from_trajectory", &st::WarmStartFromTrajectory,
        py::arg("previous"), py::arg("t0"), py::arg("horizon"), py::arg("dt"));

  py::class_<st::WarmStartOptions>(m, "WarmStartOptions")
      .def(py::init<>())
      .CORTADO_RW(st::WarmStartOptions, ego_position)
      .CORTADO_RW(st::WarmStartOptions, travel_direction)
      .CORTADO_RW(st::WarmStartOptions, roll_dt)
      .CORTADO_RW(st::WarmStartOptions, horizon)
      .CORTADO_RW(st::WarmStartOptions, dt)
      .CORTADO_RW(st::WarmStartOptions, command);

  m.def("warm_start_seed", &st::WarmStartSeed, py::arg("previous"),
        py::arg("options"));

  py::class_<st::ShadowBrakeOptions>(m, "ShadowBrakeOptions")
      .def(py::init<>())
      .CORTADO_RW(st::ShadowBrakeOptions, ego_position)
      .CORTADO_RW(st::ShadowBrakeOptions, travel_direction)
      .CORTADO_RW(st::ShadowBrakeOptions, initial_speed)
      .CORTADO_RW(st::ShadowBrakeOptions, lane_center_lateral)
      .CORTADO_RW(st::ShadowBrakeOptions, deceleration)
      .CORTADO_RW(st::ShadowBrakeOptions, lateral_settle_time)
      .CORTADO_RW(st::ShadowBrakeOptions, t0)
      .CORTADO_RW(st::ShadowBrakeOptions, horizon)
      .CORTADO_RW(st::ShadowBrakeOptions, dt);

  m.def("shadow_brake_trajectory", &st::ShadowBrakeTrajectory,
        py::arg("options"));

  py::class_<st::DynamicObstacle>(m, "StDynamicObstacle")
      .def(py::init<>())
      .CORTADO_RW(st::DynamicObstacle, position)
      .CORTADO_RW(st::DynamicObstacle, velocity)
      .CORTADO_RW(st::DynamicObstacle, size)
      .def("footprint_at", &st::DynamicObstacle::footprintAt, py::arg("t"),
           py::arg("reference_time"), py::arg("inflation") = Vec2::Zero());

  py::class_<st::CorridorBuilderOptions>(m, "CorridorBuilderOptions")
      .def(py::init<>())
      .CORTADO_RW(st::CorridorBuilderOptions, horizon)
      .CORTADO_RW(st::CorridorBuilderOptions, slice_dt)
      .CORTADO_RW(st::CorridorBuilderOptions, t0)
      .CORTADO_RW(st::CorridorBuilderOptions, reference_velocity)
      .CORTADO_RW(st::CorridorBuilderOptions, obstacle_inflation)
      .CORTADO_RW(st::CorridorBuilderOptions, inflation);

  py::class_<st::CorridorResult>(m, "CorridorResult")
      .CORTADO_RO(st::CorridorResult, status)
      .CORTADO_RO(st::CorridorResult, transform)
      .CORTADO_RO(st::CorridorResult, regions)
      .CORTADO_RO(st::CorridorResult, slice_times);

  py::class_<st::CorridorBuilder>(m, "CorridorBuilder")
      .def(py::init<st::CorridorBuilderOptions>(),
           py::arg("options") = st::CorridorBuilderOptions{})
      .def("set_options", &st::CorridorBuilder::setOptions)
      .def_property_readonly("options", &st::CorridorBuilder::options)
      .def("build", &st::CorridorBuilder::build, py::arg("ego"),
           py::arg("obstacles"), py::arg("domain"));

  py::class_<st::TimeWindow>(m, "TimeWindow")
      .def(py::init<>())
      .CORTADO_RW(st::TimeWindow, lower)
      .CORTADO_RW(st::TimeWindow, upper);

  py::class_<st::TimeAllocationOptions>(m, "TimeAllocationOptions")
      .def(py::init<>())
      .CORTADO_RW(st::TimeAllocationOptions, min_speed)
      .CORTADO_RW(st::TimeAllocationOptions, max_speed)
      .CORTADO_RW(st::TimeAllocationOptions, reference_speed)
      .CORTADO_RW(st::TimeAllocationOptions, smoothing_weight)
      .CORTADO_RW(st::TimeAllocationOptions, max_iterations)
      .CORTADO_RW(st::TimeAllocationOptions, tolerance)
      .CORTADO_RW(st::TimeAllocationOptions, epsilon);

  py::class_<st::TimeAllocationResult>(m, "TimeAllocationResult")
      .CORTADO_RO(st::TimeAllocationResult, status)
      .CORTADO_RO(st::TimeAllocationResult, times)
      .CORTADO_RO(st::TimeAllocationResult, speeds)
      .CORTADO_RO(st::TimeAllocationResult, iterations);

  m.def("allocate_time", &st::AllocateTime, py::arg("waypoints"),
        py::arg("windows"),
        py::arg("options") = st::TimeAllocationOptions{});

  py::class_<st::SpacetimePlannerOptions>(m, "SpacetimePlannerOptions")
      .def(py::init<>())
      .CORTADO_RW(st::SpacetimePlannerOptions, corridor)
      .CORTADO_RW(st::SpacetimePlannerOptions, time_allocation)
      .CORTADO_RW(st::SpacetimePlannerOptions, forward_direction)
      .CORTADO_RW(st::SpacetimePlannerOptions, retiming_iterations)
      .CORTADO_RW(st::SpacetimePlannerOptions, min_overlap_area);

  py::class_<st::CorridorWall>(m, "CorridorWall")
      .CORTADO_RO(st::CorridorWall, node_index)
      .CORTADO_RO(st::CorridorWall, t_min)
      .CORTADO_RO(st::CorridorWall, t_max)
      .CORTADO_RO(st::CorridorWall, half_spaces);

  py::class_<st::SpacetimePlanResult>(m, "SpacetimePlanResult")
      .CORTADO_RO(st::SpacetimePlanResult, status)
      .CORTADO_RO(st::SpacetimePlanResult, transform)
      .CORTADO_RO(st::SpacetimePlanResult, reference)
      .CORTADO_RO(st::SpacetimePlanResult, path_nodes)
      .CORTADO_RO(st::SpacetimePlanResult, walls)
      .CORTADO_RO(st::SpacetimePlanResult, corridor);

  py::class_<st::SpacetimePlanner>(m, "SpacetimePlanner")
      .def(py::init<st::SpacetimePlannerOptions>(),
           py::arg("options") = st::SpacetimePlannerOptions{})
      .def("set_options", &st::SpacetimePlanner::setOptions)
      .def_property_readonly("options", &st::SpacetimePlanner::options)
      .def("plan", &st::SpacetimePlanner::plan, py::arg("ego"),
           py::arg("obstacles"), py::arg("domain"));
}

}  // namespace
}  // namespace cortado

PYBIND11_MODULE(pycortado, m) {
  m.doc() = "Python bindings for Cortado planning primitives";

  cortado::BindCore(m);
  cortado::BindGeometry(m);
  cortado::BindGcs(m);
  cortado::BindCbf(m);
  cortado::BindMpc(m);
  cortado::BindSt(m);
}

#undef CORTADO_RW
#undef CORTADO_RO
