#include <cortado/cbf/cbf_filter.h>

#include <algorithm>
#include <cmath>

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

Scalar SafeRegionBarrier(const RobotState& state,
                         const geometry::HalfSpace& half_space) {
  const geometry::HalfSpace normalized = half_space.normalized();
  return normalized.offset - normalized.normal.dot(state.position);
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

}  // namespace cortado::cbf
