#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <cortado/geometry/polygon.h>
#include <cortado/cbf/cbf_filter.h>
#include <cortado/st/corridor_builder.h>
#include <cortado/st/ego_predictor.h>
#include <cortado/st/relative_transform.h>
#include <cortado/st/spacetime_planner.h>
#include <cortado/st/spacetime_region.h>
#include <cortado/st/time_allocation.h>

namespace {

using cortado::Scalar;
using cortado::SolveStatus;
using cortado::Vec2;
using cortado::Vec3;

int failures = 0;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    ++failures;
  }
}

bool Near(Scalar a, Scalar b, Scalar tol = 1.0e-6) {
  return std::abs(a - b) <= tol;
}

cortado::geometry::Polygon Box(Scalar x0, Scalar y0, Scalar x1, Scalar y1) {
  return cortado::geometry::Polygon::Box(Vec2(x0, y0), Vec2(x1, y1));
}

// The inverse transform must reproduce the relative half-space at every time
// slice, accounting for the Galilean shift of the ego frame.
void TestInverseTransformRoundTrip() {
  cortado::st::RelativeTransform xf(Vec2(3.0, 1.0), Vec2(2.0, 0.5), 0.0);

  // Relative-frame wall: x_rel <= 1  (normal (1,0), offset 1).
  cortado::geometry::HalfSpace rel(Vec2(1.0, 0.0), 1.0);
  const cortado::st::SpacetimeHalfSpace st = xf.inverseTransform(rel);

  for (Scalar t : {0.0, 0.7, 2.5}) {
    // A point exactly on the relative boundary maps to the absolute boundary.
    const Vec2 rel_boundary(1.0, 0.4);
    const Vec2 abs_point = xf.toAbsolute(rel_boundary, t);
    const cortado::geometry::HalfSpace sliced = st.evaluateAt(t);
    Expect(Near(sliced.signedDistance(abs_point), 0.0, 1.0e-6),
           "inverse-transformed wall is exact at the relative boundary");

    // Interior relative point stays interior in absolute spacetime.
    const Vec2 rel_inside(0.2, 0.4);
    Expect(sliced.contains(xf.toAbsolute(rel_inside, t), 1.0e-9),
           "inverse-transformed wall keeps relative interior feasible");
  }
}

// In the relative frame a constant-velocity obstacle should barely move, i.e.
// its footprint stays nearly fixed across time slices (the upright prism).
void TestRelativeFrameUprightPrism() {
  // Ego and obstacle share the same velocity -> zero relative motion.
  cortado::st::RelativeTransform xf(Vec2(0.0, 0.0), Vec2(5.0, 0.0), 0.0);
  cortado::st::DynamicObstacle obstacle;
  obstacle.position = Vec2(10.0, 0.0);
  obstacle.velocity = Vec2(5.0, 0.0);
  obstacle.size = Vec2(2.0, 1.0);

  const cortado::geometry::Polygon f0 =
      xf.footprintToRelative(obstacle.footprintAt(0.0, 0.0), 0.0);
  const cortado::geometry::Polygon f3 =
      xf.footprintToRelative(obstacle.footprintAt(3.0, 0.0), 3.0);
  Expect((f0.centroid() - f3.centroid()).norm() < 1.0e-6,
         "matched-velocity obstacle is stationary in the relative frame");

  // A slightly faster obstacle drifts only by the small relative velocity.
  obstacle.velocity = Vec2(6.0, 0.0);
  const cortado::geometry::Polygon g0 =
      xf.footprintToRelative(obstacle.footprintAt(0.0, 0.0), 0.0);
  const cortado::geometry::Polygon g3 =
      xf.footprintToRelative(obstacle.footprintAt(3.0, 0.0), 3.0);
  Expect(Near((g3.centroid() - g0.centroid()).x(), 3.0, 1.0e-6),
         "relative drift equals relative velocity times elapsed time");
}

// Time allocation should respect windows and speed bounds, and produce a
// monotonic, feasible time stamping. A tight late window on a waypoint forces a
// slow-down (decelerate-and-wait) rather than violating the window.
void TestTimeAllocationWaitBehavior() {
  std::vector<Vec2> waypoints = {Vec2(0.0, 0.0), Vec2(5.0, 0.0),
                                 Vec2(10.0, 0.0)};
  std::vector<cortado::st::TimeWindow> windows = {
      {0.0, 0.0},     // start fixed at t=0
      {0.0, cortado::kInfinity},
      {4.0, 6.0}};    // must arrive between 4 and 6 seconds

  cortado::st::TimeAllocationOptions options;
  options.min_speed = 0.0;
  options.max_speed = 10.0;
  options.reference_speed = 8.0;

  const cortado::st::TimeAllocationResult result =
      cortado::st::AllocateTime(waypoints, windows, options);
  Expect(result.status == SolveStatus::kSuccess,
         "time allocation succeeds under a late arrival window");
  Expect(result.times.size() == 3, "allocation returns a time per waypoint");
  Expect(result.times[0] <= result.times[1] + 1.0e-9 &&
             result.times[1] <= result.times[2] + 1.0e-9,
         "allocated times are monotonic");
  Expect(result.times[2] >= 4.0 - 1.0e-6 && result.times[2] <= 6.0 + 1.0e-6,
         "final arrival respects the [4,6] window (forced slow-down)");

  // The cruise guess (8 m/s) would arrive at t=1.25s; the window forces a
  // genuinely slower average speed on the last segment.
  Expect(result.speeds.back() <= options.max_speed + 1.0e-6,
         "segment speed stays within the speed bound");
}

// End-to-end: a static obstacle ahead should yield a corridor, an ST-GCS path,
// and an absolute physical-time reference trajectory.
void TestSpacetimePlannerEndToEnd() {
  cortado::st::EgoPrediction ego;
  for (int i = 0; i <= 7; ++i) {
    const Scalar t = static_cast<Scalar>(i);
    ego.times.push_back(t);
    ego.positions.push_back(Vec2(2.0 * t, 0.0));  // cruise at 2 m/s along +x
  }

  cortado::st::DynamicObstacle obstacle;
  obstacle.position = Vec2(20.0, 0.4);
  obstacle.velocity = Vec2(0.0, 0.0);
  obstacle.size = Vec2(2.0, 1.0);

  const cortado::geometry::Polygon domain = Box(-5.0, -4.0, 40.0, 4.0);

  cortado::st::SpacetimePlannerOptions options;
  options.corridor.horizon = 7.0;
  options.corridor.slice_dt = 0.5;
  options.corridor.reference_velocity = Vec2(2.0, 0.0);
  options.forward_direction = Vec2(1.0, 0.0);
  options.time_allocation.max_speed = 8.0;
  options.time_allocation.reference_speed = 2.0;

  cortado::st::SpacetimePlanner planner(options);
  const cortado::st::SpacetimePlanResult result =
      planner.plan(ego, {obstacle}, domain);

  Expect(result.status == SolveStatus::kSuccess,
         "spacetime planner produces a plan");
  Expect(result.reference.points.size() == result.reference.time.size() &&
             result.reference.points.size() >= 2,
         "reference trajectory has matching points and times");

  bool times_monotonic = true;
  for (std::size_t i = 1; i < result.reference.time.size(); ++i) {
    if (result.reference.time[i] + 1.0e-9 < result.reference.time[i - 1]) {
      times_monotonic = false;
    }
  }
  Expect(times_monotonic, "reference times are physical and monotonic");
  Expect(!result.walls.empty(),
         "planner emits inverse-transformed corridor walls");
}

// The CBF backend must track a moving corridor: a wall whose offset slides with
// time should bind at one instant and relax at another for the same state.
void TestCbfSpacetimeWallSlides() {
  // Relative wall x_rel <= 0 under an ego moving at +1 m/s in x. Inverse
  // transform gives the absolute wall x_abs <= origin_x + t  (offset slides).
  cortado::st::RelativeTransform xf(Vec2(0.0, 0.0), Vec2(1.0, 0.0), 0.0);
  cortado::geometry::HalfSpace rel(Vec2(1.0, 0.0), 0.0);
  const cortado::st::SpacetimeHalfSpace wall = xf.inverseTransform(rel);

  cortado::cbf::CbfOptions options;
  options.model = cortado::cbf::DynamicsModel::kSingleIntegrator2D;
  cortado::cbf::CbfFilter filter(options);
  filter.setSpacetimeWalls({wall});

  cortado::cbf::RobotState state;
  state.position = Vec2(1.5, 0.0);
  state.velocity = Vec2::Zero();

  // At t=1 the wall sits at x<=1, so the state at x=1.5 is outside: pushing +x
  // must be blocked (corrected toward -x).
  const cortado::cbf::CbfResult early =
      filter.filterAtTime(state, Vec2(1.0, 0.0), 1.0);
  Expect(early.status == SolveStatus::kSuccess, "CBF filter solves at t=1");
  Expect(early.control.x() <= 1.0e-6,
         "moving wall blocks outward control while the state is outside it");

  // At t=3 the wall has slid to x<=3, so the state at x=1.5 is well inside and
  // the nominal +x control passes through nearly unchanged.
  const cortado::cbf::CbfResult late =
      filter.filterAtTime(state, Vec2(1.0, 0.0), 3.0);
  Expect(late.status == SolveStatus::kSuccess, "CBF filter solves at t=3");
  Expect(late.control.x() > 0.5,
         "once the wall slides past, the same control is admitted");
}

// The kinematic warm-start must realize the upper-layer command: integrate the
// longitudinal profile while transitioning laterally toward the commanded
// target lane, so the seed lands in the commanded homotopy class.
void TestKinematicWarmStartFollowsCommand() {
  cortado::st::EgoPredictionOptions opts;
  opts.start_position = Vec2(1.0, 1.8);   // Low lane.
  opts.travel_direction = Vec2(1.0, 0.0);
  opts.initial_speed = 2.4;
  opts.horizon = 7.0;
  opts.dt = 0.25;
  opts.command.target_lateral = 5.4;      // Upper layer: pass via high lane.
  opts.command.lateral_transition_time = 2.0;

  const cortado::st::EgoPrediction pred = cortado::st::PredictEgoKinematic(opts);
  Expect(pred.isValid(), "kinematic warm-start is valid");

  // Starts in the low lane, ends committed to the commanded high lane.
  Expect(Near(pred.positions.front().y(), 1.8, 1.0e-9),
         "warm-start begins in the start lane");
  Expect(Near(pred.positions.back().y(), 5.4, 1.0e-6),
         "warm-start commits to the commanded target lane");

  // Lateral transition is monotonic (smoothstep never overshoots/reverses).
  bool lateral_monotonic = true;
  for (std::size_t i = 1; i < pred.positions.size(); ++i) {
    if (pred.positions[i].y() + 1.0e-9 < pred.positions[i - 1].y()) {
      lateral_monotonic = false;
    }
  }
  Expect(lateral_monotonic, "lateral lane transition is monotonic");

  // Longitudinal motion advances at constant speed (no accel command).
  const Scalar last_dx =
      pred.positions.back().x() -
      pred.positions[pred.positions.size() - 2].x();
  Expect(Near(last_dx / opts.dt, 2.4, 1.0e-6),
         "longitudinal speed holds at the cruise speed");

  // A uniform deceleration must not creep backward along the lane.
  cortado::st::EgoPredictionOptions decel = opts;
  decel.longitudinal_acceleration = -2.0;
  const cortado::st::EgoPrediction braked =
      cortado::st::PredictEgoKinematic(decel);
  bool forward = true;
  for (std::size_t i = 1; i < braked.positions.size(); ++i) {
    if (braked.positions[i].x() + 1.0e-9 < braked.positions[i - 1].x()) {
      forward = false;
    }
  }
  Expect(forward, "decelerating warm-start never reverses along the lane");
}

// Rolling warm-start must reproduce the previous plan at the overlapping sample
// points without drift, and extend the tail kinematically as the window rolls.
void TestRollingWarmStartNoDrift() {
  // Previous frame plan: constant 2 m/s along x at y=1, stamped every 0.5 s.
  cortado::gcs::Trajectory prev;
  for (int k = 0; k <= 6; ++k) {
    const Scalar t = 0.5 * k;
    prev.points.push_back(Vec2(2.0 * t, 1.0));
    prev.time.push_back(t);
  }

  // Roll forward by 0.5 s; resample at the same 0.5 s cadence.
  const cortado::st::EgoPrediction ws =
      cortado::st::WarmStartFromTrajectory(prev, 0.5, 3.0, 0.5);
  Expect(ws.isValid(), "warm-start prediction is valid");

  // Inside the overlap (t in [0.5, 3.0]) the warm-start reproduces the previous
  // trajectory exactly -- no interpolation drift.
  bool exact = true;
  for (std::size_t i = 0; i < ws.times.size(); ++i) {
    const Scalar t = ws.times[i];
    if (t <= 3.0 + 1.0e-9) {
      if (!Near(ws.positions[i].x(), 2.0 * t, 1.0e-9) ||
          !Near(ws.positions[i].y(), 1.0, 1.0e-9)) {
        exact = false;
      }
    }
  }
  Expect(exact, "warm-start reproduces the previous plan without drift");

  // The tail beyond the previous horizon (t=3.5) extends at the terminal 2 m/s.
  const Scalar t_end = ws.times.back();
  Expect(t_end > 3.0 + 1.0e-9, "warm-start window rolls past the old horizon");
  Expect(Near(ws.positions.back().x(), 2.0 * t_end, 1.0e-6),
         "warm-start tail extends at the terminal velocity");

  // A degenerate single-point history cannot define a velocity: signal cold
  // start by returning an invalid prediction.
  cortado::gcs::Trajectory tiny;
  tiny.points.push_back(Vec2(0.0, 0.0));
  tiny.time.push_back(0.0);
  Expect(!cortado::st::WarmStartFromTrajectory(tiny, 0.0, 3.0, 0.5).isValid(),
         "single-point history yields an invalid (cold-start) prediction");
}

}  // namespace

int main() {
  TestInverseTransformRoundTrip();
  TestRelativeFrameUprightPrism();
  TestTimeAllocationWaitBehavior();
  TestSpacetimePlannerEndToEnd();
  TestCbfSpacetimeWallSlides();
  TestKinematicWarmStartFollowsCommand();
  TestRollingWarmStartNoDrift();
  if (failures != 0) {
    std::cerr << failures << " test expectation(s) failed\n";
    return EXIT_FAILURE;
  }
  std::cout << "all spacetime tests passed\n";
  return EXIT_SUCCESS;
}
