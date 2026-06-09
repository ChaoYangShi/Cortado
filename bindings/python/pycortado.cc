#include <cortado/cbf/cbf_filter.h>
#include <cortado/gcs/graph.h>
#include <cortado/gcs/solver.h>
#include <cortado/geometry/half_space.h>
#include <cortado/geometry/polygon.h>
#include <cortado/geometry/ray_caster.h>

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

#define CORTADO_RW(cls, member) def_readwrite(#member, &cls::member)
#define CORTADO_RO(cls, member) def_readonly(#member, &cls::member)

namespace cortado {
namespace {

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
      .def_readwrite("edge_cost_weight", &gcs::SearchOptions::edge_cost_weight);

  py::class_<gcs::TrajectoryOptions>(m, "TrajectoryOptions")
      .def(py::init<>())
      .def_readwrite("points_per_region",
                     &gcs::TrajectoryOptions::points_per_region)
      .def_readwrite("length_weight", &gcs::TrajectoryOptions::length_weight)
      .def_readwrite("smoothness_weight",
                     &gcs::TrajectoryOptions::smoothness_weight)
      .def_readwrite("clearance_weight",
                     &gcs::TrajectoryOptions::clearance_weight)
      .def_readwrite("max_step", &gcs::TrajectoryOptions::max_step);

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
      .value("DOUBLE_INTEGRATOR_2D", cbf::DynamicsModel::kDoubleIntegrator2D);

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
      .def_readwrite("epsilon", &cbf::CbfOptions::epsilon)
      .def_readwrite("projection_iterations",
                     &cbf::CbfOptions::projection_iterations);

  py::class_<cbf::RobotState>(m, "RobotState")
      .def(py::init<>())
      .def_readwrite("position", &cbf::RobotState::position)
      .def_readwrite("velocity", &cbf::RobotState::velocity);

  py::class_<cbf::CbfResult>(m, "CbfResult")
      .def_readwrite("status", &cbf::CbfResult::status)
      .def_readwrite("control", &cbf::CbfResult::control)
      .def_readwrite("active_constraints",
                     &cbf::CbfResult::active_constraints)
      .def_readwrite("min_barrier_value", &cbf::CbfResult::min_barrier_value);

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
      .def("filter", &cbf::CbfFilter::filter, py::arg("state"),
           py::arg("nominal_control"))
      .def("filter_trajectory", &cbf::CbfFilter::filterTrajectory,
           py::arg("state"), py::arg("trajectory"), py::arg("time"))
      .def("barrier_value", &cbf::CbfFilter::barrierValue, py::arg("state"),
           py::arg("half_space"))
      .def("build_constraints", &cbf::CbfFilter::buildConstraints,
           py::arg("state"))
      .def("nominal_control_from_trajectory",
           &cbf::CbfFilter::nominalControlFromTrajectory, py::arg("state"),
           py::arg("trajectory"), py::arg("time"));
}

}  // namespace
}  // namespace cortado

PYBIND11_MODULE(pycortado, m) {
  m.doc() = "Python bindings for Cortado planning primitives";

  cortado::BindCore(m);
  cortado::BindGeometry(m);
  cortado::BindGcs(m);
  cortado::BindCbf(m);
}

#undef CORTADO_RW
#undef CORTADO_RO
