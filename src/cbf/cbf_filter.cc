#include <cortado/cbf/cbf_filter.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace cortado::cbf {
namespace {

VecX AsVecX(const Vec2& value) {
  VecX result(2);
  result << value.x(), value.y();
  return result;
}

Vec2 AsVec2(const VecX& value) {
  return Vec2(value.x(), value.y());
}

Vec2 PositionOf(const AckermannRobotState& state) {
  return Vec2(state.x, state.y);
}

Vec2 AsVec2(const AckermannControl& control) {
  return Vec2(control.acceleration, control.steering_rate);
}

AckermannControl AsAckermannControl(const Vec2& value) {
  AckermannControl control;
  control.acceleration = value.x();
  control.steering_rate = value.y();
  return control;
}

Scalar ClampScalar(Scalar value, Scalar lower, Scalar upper) {
  return std::min(std::max(value, lower), upper);
}

Scalar ClampSymmetric(Scalar value, Scalar limit) {
  if (!std::isfinite(limit) || limit < 0.0) {
    return value;
  }
  return ClampScalar(value, -limit, limit);
}

Scalar NormalizeAngle(Scalar angle) {
  while (angle > kPi) {
    angle -= 2.0 * kPi;
  }
  while (angle < -kPi) {
    angle += 2.0 * kPi;
  }
  return angle;
}

bool IsFinite(const AckermannRobotState& state) {
  return std::isfinite(state.x) && std::isfinite(state.y) &&
         std::isfinite(state.heading) && std::isfinite(state.speed) &&
         std::isfinite(state.steering);
}

bool IsFinite(const AckermannControl& control) {
  return std::isfinite(control.acceleration) &&
         std::isfinite(control.steering_rate);
}

AckermannControl ClampAckermannControl(const AckermannControl& control,
                                       const CbfOptions& options) {
  AckermannControl clamped;
  clamped.acceleration =
      ClampScalar(control.acceleration, -options.max_deceleration,
                  options.max_acceleration);
  clamped.steering_rate =
      ClampSymmetric(control.steering_rate, options.max_steering_rate);
  return clamped;
}

Scalar SafeRegionBarrier(const RobotState& state,
                         const geometry::HalfSpace& half_space) {
  const geometry::HalfSpace normalized = half_space.normalized();
  return normalized.offset - normalized.normal.dot(state.position);
}

Scalar SafeRegionBarrier(const AckermannRobotState& state,
                         const geometry::HalfSpace& half_space) {
  const geometry::HalfSpace normalized = half_space.normalized();
  return normalized.offset - normalized.normal.dot(PositionOf(state));
}

CbfConstraint SafeRegionConstraint(const RobotState& state,
                                   const geometry::HalfSpace& half_space,
                                   const CbfOptions& options) {
  const geometry::HalfSpace normalized = half_space.normalized();
  const Scalar h = normalized.offset - normalized.normal.dot(state.position);
  const Scalar normal_velocity = normalized.normal.dot(state.velocity);

  CbfConstraint constraint;
  constraint.a = AsVecX(normalized.normal);
  if (options.model == DynamicsModel::kSingleIntegrator2D) {
    constraint.b = options.alpha_1 * h;
  } else {
    constraint.b = options.alpha_1 * h - options.alpha_2 * normal_velocity;
  }
  return constraint;
}

Scalar ObstacleBarrier(const RobotState& state,
                       const geometry::HalfSpace& half_space) {
  const geometry::HalfSpace normalized = half_space.normalized();
  return normalized.normal.dot(state.position) - normalized.offset;
}

Scalar ObstacleBarrier(const AckermannRobotState& state,
                       const geometry::HalfSpace& half_space) {
  const geometry::HalfSpace normalized = half_space.normalized();
  return normalized.normal.dot(PositionOf(state)) - normalized.offset;
}

CbfConstraint ObstacleConstraint(const RobotState& state,
                                 const geometry::HalfSpace& half_space,
                                 const CbfOptions& options) {
  const geometry::HalfSpace normalized = half_space.normalized();
  const Scalar h = normalized.normal.dot(state.position) - normalized.offset;
  const Scalar normal_velocity = normalized.normal.dot(state.velocity);

  CbfConstraint constraint;
  constraint.a = AsVecX(-normalized.normal);
  if (options.model == DynamicsModel::kSingleIntegrator2D) {
    constraint.b = options.alpha_1 * h;
  } else {
    constraint.b = options.alpha_1 * h + options.alpha_2 * normal_velocity;
  }
  return constraint;
}

std::optional<geometry::HalfSpace> ActiveObstacleFace(
    const RobotState& state,
    const geometry::Polygon& obstacle) {
  if (obstacle.halfSpaces().empty()) {
    return std::nullopt;
  }

  const geometry::HalfSpace* active = nullptr;
  Scalar best_barrier = -kInfinity;
  for (const geometry::HalfSpace& half_space : obstacle.halfSpaces()) {
    const Scalar barrier = ObstacleBarrier(state, half_space);
    if (barrier > best_barrier) {
      best_barrier = barrier;
      active = &half_space;
    }
  }

  if (active == nullptr) {
    return std::nullopt;
  }
  return *active;
}

std::optional<geometry::HalfSpace> ActiveObstacleFace(
    const AckermannRobotState& state,
    const geometry::Polygon& obstacle) {
  if (obstacle.halfSpaces().empty()) {
    return std::nullopt;
  }

  const geometry::HalfSpace* active = nullptr;
  Scalar best_barrier = -kInfinity;
  for (const geometry::HalfSpace& half_space : obstacle.halfSpaces()) {
    const Scalar barrier = ObstacleBarrier(state, half_space);
    if (barrier > best_barrier) {
      best_barrier = barrier;
      active = &half_space;
    }
  }

  if (active == nullptr) {
    return std::nullopt;
  }
  return *active;
}

Vec2 ClampNorm(const Vec2& value, Scalar max_norm) {
  if (!std::isfinite(max_norm) || max_norm <= 0.0) {
    return value;
  }

  const Scalar norm = value.norm();
  if (norm <= max_norm) {
    return value;
  }
  return value * (max_norm / norm);
}

bool SatisfiesConstraints(const Vec2& control,
                          const std::vector<CbfConstraint>& constraints,
                          Scalar eps) {
  const VecX u = AsVecX(control);
  for (const CbfConstraint& constraint : constraints) {
    if (constraint.a.size() != 2 || !constraint.a.allFinite() ||
        !std::isfinite(constraint.b)) {
      return false;
    }
    if (constraint.a.dot(u) > constraint.b + eps) {
      return false;
    }
  }
  return true;
}

Vec2 ProjectOntoConstraints(const Vec2& nominal,
                            const std::vector<CbfConstraint>& constraints,
                            const CbfOptions& options) {
  VecX projected = AsVecX(ClampNorm(nominal, options.max_control));

  for (std::size_t iteration = 0; iteration < options.projection_iterations;
       ++iteration) {
    bool changed = false;
    for (const CbfConstraint& constraint : constraints) {
      if (constraint.a.size() != 2 || !constraint.a.allFinite() ||
          !std::isfinite(constraint.b)) {
        continue;
      }

      const Scalar norm_squared = constraint.a.squaredNorm();
      if (norm_squared <= options.epsilon) {
        continue;
      }

      const Scalar violation = constraint.a.dot(projected) - constraint.b;
      if (violation > options.epsilon) {
        projected -= (violation / norm_squared) * constraint.a;
        changed = true;
      }
    }

    projected = AsVecX(ClampNorm(AsVec2(projected), options.max_control));
    if (!changed) {
      break;
    }
  }

  return AsVec2(projected);
}

Vec2 ProjectAckermannOntoConstraints(
    const AckermannControl& nominal,
    const std::vector<CbfConstraint>& constraints,
    const CbfOptions& options) {
  VecX projected = AsVecX(AsVec2(ClampAckermannControl(nominal, options)));

  for (std::size_t iteration = 0; iteration < options.projection_iterations;
       ++iteration) {
    bool changed = false;
    for (const CbfConstraint& constraint : constraints) {
      if (constraint.a.size() != 2 || !constraint.a.allFinite() ||
          !std::isfinite(constraint.b)) {
        continue;
      }

      const Scalar norm_squared = constraint.a.squaredNorm();
      if (norm_squared <= options.epsilon) {
        continue;
      }

      const Scalar violation = constraint.a.dot(projected) - constraint.b;
      if (violation > options.epsilon) {
        projected -= (violation / norm_squared) * constraint.a;
        changed = true;
      }
    }

    projected =
        AsVecX(AsVec2(ClampAckermannControl(AsAckermannControl(AsVec2(projected)),
                                            options)));
    if (!changed) {
      break;
    }
  }

  return AsVec2(projected);
}

using BarrierFunction =
    Scalar (*)(const AckermannRobotState&, const geometry::HalfSpace&);

Vec2 AckermannBarrierGradient(
    const CbfFilter& filter,
    const AckermannRobotState& state,
    const AckermannControl& linearization_control,
    const geometry::HalfSpace& half_space,
    BarrierFunction barrier,
    const CbfOptions& options) {
  const Scalar eps =
      std::max(options.ackermann_linearization_epsilon, options.epsilon);
  Vec2 gradient = Vec2::Zero();

  for (int i = 0; i < 2; ++i) {
    AckermannControl plus = linearization_control;
    AckermannControl minus = linearization_control;
    if (i == 0) {
      plus.acceleration += eps;
      minus.acceleration -= eps;
    } else {
      plus.steering_rate += eps;
      minus.steering_rate -= eps;
    }

    const AckermannRobotState plus_state = filter.predictAckermann(state, plus);
    const AckermannRobotState minus_state = filter.predictAckermann(state, minus);
    gradient[i] =
        (barrier(plus_state, half_space) - barrier(minus_state, half_space)) /
        (2.0 * eps);
  }
  return gradient;
}

CbfConstraint LinearizedDiscreteConstraint(
    Scalar current_barrier,
    Scalar predicted_barrier,
    const Vec2& gradient,
    const AckermannControl& linearization_control,
    const CbfOptions& options) {
  const Scalar required_barrier =
      std::max<Scalar>(0.0, 1.0 - options.alpha_1 * options.dt) *
      current_barrier;
  const Vec2 linearization = AsVec2(linearization_control);

  CbfConstraint constraint;
  constraint.a = AsVecX(-gradient);
  constraint.b =
      predicted_barrier - required_barrier - gradient.dot(linearization);
  return constraint;
}

std::size_t FindTrajectorySegment(const gcs::Trajectory& trajectory,
                                  Scalar time) {
  if (trajectory.points.size() < 2) {
    return 0;
  }

  if (trajectory.time.size() != trajectory.points.size()) {
    const Scalar scaled = std::max<Scalar>(0.0, time);
    return std::min<std::size_t>(
        static_cast<std::size_t>(std::floor(scaled)),
        trajectory.points.size() - 2);
  }

  if (time <= trajectory.time.front()) {
    return 0;
  }
  for (std::size_t i = 0; i + 1 < trajectory.time.size(); ++i) {
    if (time <= trajectory.time[i + 1]) {
      return i;
    }
  }
  return trajectory.points.size() - 2;
}

}  // namespace

CbfFilter::CbfFilter(CbfOptions options) : options_(options) {}

void CbfFilter::setOptions(const CbfOptions& options) {
  options_ = options;
}

const CbfOptions& CbfFilter::options() const {
  return options_;
}

void CbfFilter::setObstacles(std::vector<geometry::Polygon> obstacles) {
  obstacles_ = std::move(obstacles);
}

const std::vector<geometry::Polygon>& CbfFilter::obstacles() const {
  return obstacles_;
}

void CbfFilter::setSafeRegion(const geometry::Polygon& region) {
  safe_region_ = region;
}

void CbfFilter::clearSafeRegion() {
  safe_region_.reset();
}

const std::optional<geometry::Polygon>& CbfFilter::safeRegion() const {
  return safe_region_;
}

void CbfFilter::setSpacetimeWalls(std::vector<st::SpacetimeHalfSpace> walls) {
  spacetime_walls_ = std::move(walls);
}

void CbfFilter::clearSpacetimeWalls() {
  spacetime_walls_.clear();
}

const std::vector<st::SpacetimeHalfSpace>& CbfFilter::spacetimeWalls() const {
  return spacetime_walls_;
}

CbfResult CbfFilter::filterAtTime(const RobotState& state,
                                  const Vec2& nominal_control,
                                  Scalar time) const {
  CbfResult result;
  if (!state.position.allFinite() || !state.velocity.allFinite() ||
      !nominal_control.allFinite() || !std::isfinite(time)) {
    result.status = SolveStatus::kInvalidInput;
    return result;
  }

  result.active_constraints = buildConstraints(state);
  result.min_barrier_value = kInfinity;

  if (safe_region_) {
    for (const geometry::HalfSpace& half_space : safe_region_->halfSpaces()) {
      result.min_barrier_value =
          std::min(result.min_barrier_value, barrierValue(state, half_space));
    }
  }

  // Slice every spacetime corridor wall at the current absolute time, turning it
  // into an ordinary safe-region half-space the existing projection QP consumes.
  for (const st::SpacetimeHalfSpace& wall : spacetime_walls_) {
    if (!wall.isValid(options_.epsilon)) {
      continue;
    }
    const geometry::HalfSpace sliced = wall.evaluateAt(time);
    result.active_constraints.push_back(
        SafeRegionConstraint(state, sliced, options_));
    result.min_barrier_value =
        std::min(result.min_barrier_value, barrierValue(state, sliced));
  }

  for (const geometry::Polygon& obstacle : obstacles_) {
    if (const auto active_face = ActiveObstacleFace(state, obstacle)) {
      result.min_barrier_value =
          std::min(result.min_barrier_value,
                   ObstacleBarrier(state, *active_face));
    }
  }

  result.control =
      ProjectOntoConstraints(nominal_control, result.active_constraints, options_);
  result.status = SatisfiesConstraints(result.control, result.active_constraints,
                                       options_.epsilon * 10.0)
                      ? SolveStatus::kSuccess
                      : SolveStatus::kInfeasible;
  return result;
}

CbfResult CbfFilter::filter(const RobotState& state,
                            const Vec2& nominal_control) const {
  CbfResult result;
  if (!state.position.allFinite() || !state.velocity.allFinite() ||
      !nominal_control.allFinite()) {
    result.status = SolveStatus::kInvalidInput;
    return result;
  }

  result.active_constraints = buildConstraints(state);
  result.min_barrier_value = kInfinity;

  if (safe_region_) {
    for (const geometry::HalfSpace& half_space : safe_region_->halfSpaces()) {
      result.min_barrier_value =
          std::min(result.min_barrier_value, barrierValue(state, half_space));
    }
  }
  for (const geometry::Polygon& obstacle : obstacles_) {
    if (const auto active_face = ActiveObstacleFace(state, obstacle)) {
      result.min_barrier_value =
          std::min(result.min_barrier_value,
                   ObstacleBarrier(state, *active_face));
    }
  }

  result.control =
      ProjectOntoConstraints(nominal_control, result.active_constraints, options_);
  result.status = SatisfiesConstraints(result.control, result.active_constraints,
                                       options_.epsilon * 10.0)
                      ? SolveStatus::kSuccess
                      : SolveStatus::kInfeasible;
  return result;
}

AckermannCbfResult CbfFilter::filterAckermann(
    const AckermannRobotState& state,
    const AckermannControl& nominal_control,
    Scalar time) const {
  AckermannCbfResult result;
  if (!IsFinite(state) || !IsFinite(nominal_control) || options_.dt <= 0.0 ||
      options_.wheelbase <= kEpsilon || options_.max_acceleration < 0.0 ||
      options_.max_deceleration < 0.0 || options_.max_steering < 0.0 ||
      options_.max_steering_rate < 0.0 || !std::isfinite(time)) {
    result.status = SolveStatus::kInvalidInput;
    return result;
  }

  const AckermannControl linearization_control =
      ClampAckermannControl(nominal_control, options_);
  result.active_constraints =
      buildAckermannConstraints(state, linearization_control, time);
  result.min_barrier_value = kInfinity;

  if (safe_region_) {
    for (const geometry::HalfSpace& half_space : safe_region_->halfSpaces()) {
      result.min_barrier_value =
          std::min(result.min_barrier_value,
                   SafeRegionBarrier(state, half_space));
    }
  }
  // Time-varying corridor walls sliced at the current absolute time -- the same
  // moving safe-corridor the double-integrator filterAtTime tracks, now folded
  // into the Ackermann barrier accounting (架构 §4: 凸多面体边界 -> 控制域 CBF).
  for (const st::SpacetimeHalfSpace& wall : spacetime_walls_) {
    if (!wall.isValid(options_.epsilon)) {
      continue;
    }
    const geometry::HalfSpace sliced = wall.evaluateAt(time);
    if (!sliced.isValid(options_.epsilon)) {
      continue;
    }
    result.min_barrier_value =
        std::min(result.min_barrier_value, SafeRegionBarrier(state, sliced));
  }
  for (const geometry::Polygon& obstacle : obstacles_) {
    if (const auto active_face = ActiveObstacleFace(state, obstacle)) {
      result.min_barrier_value =
          std::min(result.min_barrier_value,
                   ObstacleBarrier(state, *active_face));
    }
  }

  const Vec2 projected =
      ProjectAckermannOntoConstraints(nominal_control,
                                      result.active_constraints, options_);
  result.control = AsAckermannControl(projected);
  result.status = SatisfiesConstraints(projected, result.active_constraints,
                                       options_.epsilon * 10.0)
                      ? SolveStatus::kSuccess
                      : SolveStatus::kInfeasible;
  return result;
}

CbfResult CbfFilter::filterTrajectory(const RobotState& state,
                                      const gcs::Trajectory& trajectory,
                                      Scalar time) const {
  const TrajectoryCommand command =
      nominalControlFromTrajectory(state, trajectory, time);
  if (command.status != SolveStatus::kSuccess) {
    CbfResult result;
    result.status = command.status;
    return result;
  }
  return filter(state, command.nominal_control);
}

Scalar CbfFilter::barrierValue(
    const RobotState& state,
    const geometry::HalfSpace& half_space) const {
  return SafeRegionBarrier(state, half_space);
}

std::vector<CbfConstraint> CbfFilter::buildConstraints(
    const RobotState& state) const {
  std::vector<CbfConstraint> constraints;

  if (safe_region_) {
    constraints.reserve(safe_region_->halfSpaces().size() + obstacles_.size());
    for (const geometry::HalfSpace& half_space : safe_region_->halfSpaces()) {
      if (half_space.isValid(options_.epsilon)) {
        constraints.push_back(
            SafeRegionConstraint(state, half_space, options_));
      }
    }
  }

  for (const geometry::Polygon& obstacle : obstacles_) {
    if (const auto active_face = ActiveObstacleFace(state, obstacle)) {
      constraints.push_back(ObstacleConstraint(state, *active_face, options_));
    }
  }

  return constraints;
}

std::vector<CbfConstraint> CbfFilter::buildAckermannConstraints(
    const AckermannRobotState& state,
    const AckermannControl& linearization_control,
    Scalar time) const {
  std::vector<CbfConstraint> constraints;
  if (!IsFinite(state) || !IsFinite(linearization_control) || options_.dt <= 0.0 ||
      options_.wheelbase <= kEpsilon || !std::isfinite(time)) {
    return constraints;
  }

  const AckermannControl clamped_control =
      ClampAckermannControl(linearization_control, options_);

  if (safe_region_) {
    constraints.reserve(safe_region_->halfSpaces().size() + obstacles_.size());
    for (const geometry::HalfSpace& half_space : safe_region_->halfSpaces()) {
      if (!half_space.isValid(options_.epsilon)) {
        continue;
      }
      const Scalar current_barrier = SafeRegionBarrier(state, half_space);
      const Scalar predicted_barrier =
          SafeRegionBarrier(predictAckermann(state, clamped_control), half_space);
      const Vec2 gradient =
          AckermannBarrierGradient(*this, state, clamped_control, half_space,
                                   SafeRegionBarrier, options_);
      constraints.push_back(LinearizedDiscreteConstraint(
          current_barrier, predicted_barrier, gradient, clamped_control,
          options_));
    }
  }

  // Time-varying corridor walls: slice each at `time` into an ordinary
  // half-space, then build the same linearized discrete Ackermann constraint as
  // a safe-region face. Lets the Ackermann CBF track the moving ST corridor.
  for (const st::SpacetimeHalfSpace& wall : spacetime_walls_) {
    if (!wall.isValid(options_.epsilon)) {
      continue;
    }
    const geometry::HalfSpace sliced = wall.evaluateAt(time);
    if (!sliced.isValid(options_.epsilon)) {
      continue;
    }
    const Scalar current_barrier = SafeRegionBarrier(state, sliced);
    const Scalar predicted_barrier =
        SafeRegionBarrier(predictAckermann(state, clamped_control), sliced);
    const Vec2 gradient =
        AckermannBarrierGradient(*this, state, clamped_control, sliced,
                                 SafeRegionBarrier, options_);
    constraints.push_back(LinearizedDiscreteConstraint(
        current_barrier, predicted_barrier, gradient, clamped_control,
        options_));
  }

  for (const geometry::Polygon& obstacle : obstacles_) {
    if (const auto active_face = ActiveObstacleFace(state, obstacle)) {
      const Scalar current_barrier = ObstacleBarrier(state, *active_face);
      const Scalar predicted_barrier =
          ObstacleBarrier(predictAckermann(state, clamped_control), *active_face);
      const Vec2 gradient =
          AckermannBarrierGradient(*this, state, clamped_control, *active_face,
                                   ObstacleBarrier, options_);
      constraints.push_back(LinearizedDiscreteConstraint(
          current_barrier, predicted_barrier, gradient, clamped_control,
          options_));
    }
  }

  return constraints;
}

TrajectoryCommand CbfFilter::nominalControlFromTrajectory(
    const RobotState& state,
    const gcs::Trajectory& trajectory,
    Scalar time) const {
  TrajectoryCommand command;
  if (trajectory.points.empty() || !state.position.allFinite() ||
      !state.velocity.allFinite() || !std::isfinite(time)) {
    command.status = SolveStatus::kInvalidInput;
    return command;
  }

  if (trajectory.points.size() == 1) {
    command.status = SolveStatus::kSuccess;
    command.target_position = trajectory.points.front();
    command.target_velocity = Vec2::Zero();
  } else {
    const std::size_t segment = FindTrajectorySegment(trajectory, time);
    command.segment_index = segment;

    const Vec2& start = trajectory.points[segment];
    const Vec2& end = trajectory.points[segment + 1];

    Scalar ratio = 0.0;
    Scalar dt = options_.dt;
    if (trajectory.time.size() == trajectory.points.size()) {
      const Scalar t0 = trajectory.time[segment];
      const Scalar t1 = trajectory.time[segment + 1];
      dt = std::max(t1 - t0, options_.epsilon);
      ratio = std::clamp((time - t0) / dt, Scalar{0.0}, Scalar{1.0});
    } else {
      dt = std::max(options_.dt, options_.epsilon);
      ratio = std::clamp(time - std::floor(time), Scalar{0.0}, Scalar{1.0});
    }

    command.status = SolveStatus::kSuccess;
    command.target_position = start + ratio * (end - start);
    command.target_velocity = (end - start) / dt;
    command.target_velocity =
        ClampNorm(command.target_velocity, options_.max_velocity);
  }

  const Vec2 position_error = command.target_position - state.position;
  if (options_.model == DynamicsModel::kSingleIntegrator2D) {
    command.nominal_control =
        command.target_velocity + options_.position_gain * position_error;
  } else {
    const Vec2 velocity_error = command.target_velocity - state.velocity;
    command.nominal_control = options_.position_gain * position_error +
                              options_.velocity_gain * velocity_error;
  }
  command.nominal_control =
      ClampNorm(command.nominal_control, options_.max_control);
  return command;
}

AckermannRobotState CbfFilter::predictAckermann(
    const AckermannRobotState& state,
    const AckermannControl& control) const {
  AckermannRobotState next = state;
  if (!IsFinite(state) || !IsFinite(control) || options_.dt <= 0.0 ||
      options_.wheelbase <= kEpsilon) {
    return next;
  }

  const AckermannControl clamped = ClampAckermannControl(control, options_);
  const Scalar max_speed =
      std::isfinite(options_.max_speed) ? options_.max_speed : options_.max_velocity;
  next.speed = ClampScalar(state.speed + clamped.acceleration * options_.dt,
                           options_.min_speed, max_speed);
  next.steering = ClampSymmetric(
      state.steering + clamped.steering_rate * options_.dt,
      options_.max_steering);
  const Scalar yaw_rate =
      next.speed * std::tan(next.steering) / options_.wheelbase;
  next.heading = NormalizeAngle(state.heading + yaw_rate * options_.dt);
  next.x = state.x + next.speed * std::cos(next.heading) * options_.dt;
  next.y = state.y + next.speed * std::sin(next.heading) * options_.dt;
  return next;
}

}  // namespace cortado::cbf
