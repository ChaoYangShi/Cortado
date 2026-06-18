#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup_logger  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

log = setup_logger("visualize_dynamic_overtake_return")


LANE_LOW_Y = 1.8
LANE_HIGH_Y = 5.4
LANE_PASSING_REF_Y = 4.6
LANE_CENTER_Y = 3.6
ROAD_X_MIN = 0.0
ROAD_X_MAX = 22.0
ROAD_Y_MIN = 0.35
ROAD_Y_MAX = 6.85
EGO_Y_MIN = ROAD_Y_MIN + 0.25
EGO_Y_MAX = ROAD_Y_MAX - 0.35

# Cap how high convex regions may inflate. Without this the free space above the
# passing lane lets regions grow to the road ceiling (6.85), so the overlap
# "doorway" between two regions ends up as a sliver pinned to the top and the
# GCS skeleton is dragged up there. Keeping the inflation ceiling just above the
# passing-lane reference keeps every doorway down in the usable corridor.
INFLATION_Y_MAX = 5.0

EGO_SIZE = np.array([1.0, 0.55])
EGO_START = np.array([1.0, LANE_LOW_Y])
EGO_GOAL = np.array([20.5, LANE_LOW_Y])

PREDICTION_HORIZON = 7.0
PREDICTION_DT = 0.1
PLANNING_LOOKAHEAD = 4.0

# Desired cruising speed for path tracking. The tracking law is a velocity
# controller: it drives the ego toward `CRUISE_SPEED` along the look-ahead
# direction rather than coasting to a halt at the look-ahead point. Kept just
# under CbfOptions.max_velocity (2.8) so the CBF and turns retain some margin.
CRUISE_SPEED = 2.4


def _load_pycortado():
    repo = Path(__file__).resolve().parents[1]
    candidates = [
        Path(os.environ.get("CORTADO_PYTHON_MODULE_DIR", "")),
        repo / "build" / "bindings" / "python",
        Path("/tmp/cortado-build") / "bindings" / "python",
    ]
    for candidate in reversed(candidates):
        if candidate and candidate.exists():
            sys.path.insert(0, str(candidate))
    import pycortado as cortado

    return cortado


@dataclass
class PlannerSnapshot:
    trajectory: object | None = None
    regions: list[object] | None = None
    obstacles_for_planning: list[object] | None = None
    status: str = "initializing"


def _poly_points(poly) -> np.ndarray:
    return np.asarray(poly.vertices, dtype=float)


def _draw_poly(ax, poly, *, facecolor, edgecolor="none", alpha=1.0, linewidth=1.0, zorder=1):
    patch = MplPolygon(
        _poly_points(poly),
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        alpha=alpha,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _make_dynamic_obstacle(c, name: str, position, velocity, size):
    obstacle = c.DynamicObstacle()
    obstacle.name = name
    obstacle.position = np.asarray(position, dtype=float)
    obstacle.velocity = np.asarray(velocity, dtype=float)
    obstacle.size = np.asarray(size, dtype=float)
    return obstacle


def _dynamic_obstacles_at(c, t: float):
    # The slow lead vehicle blocks the original lane. A vehicle in the passing
    # lane moves ahead, creating enough space for ego to overtake and return.
    specs = [
        ("slow_lead", [6.2, LANE_LOW_Y], [0.45, 0.0], [1.35, 0.75]),
        ("passing_lane_car", [11.2, LANE_HIGH_Y], [0.95, 0.0], [1.35, 0.75]),
    ]
    obstacles = []
    for name, position, velocity, size in specs:
        pos = np.asarray(position, dtype=float) + np.asarray(velocity, dtype=float) * t
        obstacles.append(_make_dynamic_obstacle(c, name, pos, velocity, size))
    return obstacles


def _prediction_options(c):
    options = c.DynamicObstaclePredictionOptions()
    options.horizon = PREDICTION_HORIZON
    options.sample_dt = PREDICTION_DT
    options.lookahead = PLANNING_LOOKAHEAD
    options.inflation = np.array([0.15, 0.10])
    return options


def _planning_target(position: np.ndarray) -> np.ndarray:
    x = float(position[0])
    if x < 4.6:
        return np.array([min(8.6, x + 7.5), LANE_PASSING_REF_Y])
    if x < 13.4:
        return np.array([min(16.2, x + 7.5), LANE_PASSING_REF_Y])
    if x < 18.6:
        t = min(1.0, max(0.0, (x - 13.4) / 5.2))
        blend = t * t * (3.0 - 2.0 * t)
        lane_y = (1.0 - blend) * LANE_PASSING_REF_Y + blend * LANE_LOW_Y
        return np.array([min(EGO_GOAL[0], max(19.0, x + 6.0)), lane_y])
    return EGO_GOAL.copy()


def _seed_grid(start: np.ndarray, target: np.ndarray) -> list[np.ndarray]:
    xs = np.linspace(max(0.8, start[0] - 0.2), min(ROAD_X_MAX - 0.6, target[0] + 1.8), 8)
    seeds: list[np.ndarray] = [start, target, EGO_GOAL.copy()]
    for x in xs:
        seeds.append(np.array([x, LANE_LOW_Y]))
        seeds.append(np.array([x, LANE_PASSING_REF_Y]))
        seeds.append(np.array([x, LANE_CENTER_Y]))
    return seeds


def _inflate_regions(c, domain, obstacles, seeds):
    caster_options = c.RayCasterOptions()
    caster_options.max_range = 35.0
    ray_caster = c.RayCaster(obstacles, caster_options)

    inflation_options = c.InflationOptions()
    inflation_options.max_radius = 35.0
    inflation_options.max_iterations = 9
    inflation_options.min_area_growth = 1e-6

    regions = []
    for seed in seeds:
        if seed[0] < ROAD_X_MIN or seed[0] > ROAD_X_MAX:
            continue
        if seed[1] < ROAD_Y_MIN or seed[1] > ROAD_Y_MAX:
            continue
        if any(obstacle.contains(seed, 1e-5) for obstacle in obstacles):
            continue
        result = ray_caster.inflate_convex_region(seed, domain, inflation_options)
        if result.status != c.SolveStatus.SUCCESS or not result.region.is_valid():
            continue
        duplicate = any(
            result.region.overlaps(region, 1e-4)
            and abs(result.region.area() - region.area()) < 1e-4
            for region in regions
        )
        if not duplicate:
            regions.append(result.region)
    return regions


def _plan(c, domain, start: np.ndarray, target: np.ndarray, planning_obstacles, start_heading: float):
    regions = _inflate_regions(c, domain, planning_obstacles, _seed_grid(start, target))
    if not regions:
        return PlannerSnapshot(None, regions, planning_obstacles, "no regions")

    graph = c.Graph()
    for i, region in enumerate(regions):
        graph.add_node(region, region.centroid(), f"region_{i}")
    graph.connect_overlapping_regions(1e-6, True)

    trajectory_options = c.TrajectoryOptions()
    trajectory_options.points_per_region = 8
    trajectory_options.max_step = 0.75
    trajectory_options.smoothness_weight = 1.3
    trajectory_options.forward_direction = np.array([1.0, 0.0])
    trajectory_options.min_forward_progress = 0.0
    trajectory_options.enforce_initial_heading = True
    trajectory_options.initial_heading = float(start_heading)
    trajectory_options.initial_heading_tangent_length = 2.0
    trajectory_options.enforce_final_heading = True
    trajectory_options.final_heading = 0.0
    trajectory_options.final_heading_tangent_length = 2.5

    result = c.Solver(graph).solve_points(start, target, trajectory_options)
    if result.status != c.SolveStatus.SUCCESS:
        return PlannerSnapshot(None, regions, planning_obstacles, f"GCS {result.status}")
    return PlannerSnapshot(result.trajectory, regions, planning_obstacles, "tracking")


def _lookahead_target(trajectory, position: np.ndarray, distance: float = 1.6) -> np.ndarray:
    points = np.asarray(trajectory.points, dtype=float)
    if len(points) == 0:
        return position
    closest = int(np.argmin(np.linalg.norm(points - position, axis=1)))
    min_x = position[0] + distance
    for i in range(closest, len(points)):
        if points[i, 0] >= min_x:
            return np.asarray(points[i], dtype=float)
    return np.asarray(points[-1], dtype=float)


class DynamicOvertakeSimulation:
    def __init__(self, c, *, dt: float, replan_every: int):
        self.c = c
        self.dt = dt
        self.replan_every = replan_every
        self.domain = c.Polygon.box(np.array([ROAD_X_MIN, ROAD_Y_MIN]), np.array([ROAD_X_MAX, INFLATION_Y_MAX]))
        self.control_domain = c.Polygon.box(np.array([ROAD_X_MIN, EGO_Y_MIN]), np.array([ROAD_X_MAX, EGO_Y_MAX]))
        self.prediction_options = _prediction_options(c)

        options = c.CbfOptions()
        options.dt = dt
        options.max_velocity = 2.8
        options.max_control = 5.2
        options.position_gain = 2.4
        options.velocity_gain = 3.0
        options.alpha_1 = 2.5
        options.alpha_2 = 2.5
        self.cbf = c.CbfFilter(options)
        self.cbf.set_safe_region(self.control_domain)

        self.state = c.RobotState()
        self.state.position = EGO_START.copy()
        self.state.velocity = np.zeros(2)
        self.history = [np.array(EGO_START, dtype=float)]
        self.snapshot = PlannerSnapshot()
        self.mode = "change-left"
        self.frame = 0

    def _current_obstacle_polygons(self, t: float):
        return self.c.current_dynamic_obstacle_polygons(_dynamic_obstacles_at(self.c, t), np.array([0.08, 0.06]))

    def _planning_obstacle_polygons(self, t: float):
        return self.c.predict_dynamic_obstacle_polygons(_dynamic_obstacles_at(self.c, t), self.prediction_options)

    def step(self, frame: int) -> None:
        self.frame = frame
        t = frame * self.dt
        position = np.asarray(self.state.position, dtype=float)
        target = _planning_target(position)
        if target[1] > LANE_CENTER_Y:
            self.mode = "change-left" if position[1] < LANE_CENTER_Y else "overtake"
        elif target[0] < EGO_GOAL[0] - 0.2:
            self.mode = "return-right"
        else:
            self.mode = "finish"

        if frame % self.replan_every == 0 or self.snapshot.trajectory is None:
            planning_obstacles = self._planning_obstacle_polygons(t)
            velocity = np.asarray(self.state.velocity, dtype=float)
            start_heading = float(np.arctan2(velocity[1], velocity[0])) if np.linalg.norm(velocity) > 0.15 else 0.0
            next_snapshot = _plan(self.c, self.domain, position, target, planning_obstacles, start_heading)
            if next_snapshot.trajectory is not None or self.snapshot.trajectory is None:
                self.snapshot = next_snapshot
            else:
                self.snapshot.regions = next_snapshot.regions
                self.snapshot.obstacles_for_planning = next_snapshot.obstacles_for_planning
                self.snapshot.status = f"{next_snapshot.status}, keeping last plan"

        current_obstacles = self._current_obstacle_polygons(t)
        self.cbf.set_obstacles(current_obstacles)

        if self.snapshot.trajectory is None:
            lane_target = np.array([min(EGO_GOAL[0], position[0] + 1.0), LANE_PASSING_REF_Y if position[0] < 13.0 else LANE_LOW_Y])
            nominal_control = 1.8 * (lane_target - position) - 2.4 * np.asarray(self.state.velocity, dtype=float)
        else:
            local_target = _lookahead_target(self.snapshot.trajectory, position)
            # Velocity-cruise tracking: steer toward the look-ahead point while
            # holding CRUISE_SPEED along that direction. Tracking a non-zero
            # desired velocity lets the ego actually reach max_velocity instead
            # of stalling at the ~1.3 m/s steady state of a coast-to-point PD law.
            offset = local_target - position
            distance = float(np.linalg.norm(offset))
            direction = offset / distance if distance > 1e-6 else np.zeros(2)
            # Taper the cruise speed down as the goal nears so the ego brakes to
            # a stop at the goal instead of overshooting past it at full speed.
            goal_distance = float(np.linalg.norm(EGO_GOAL - position))
            cruise_speed = min(CRUISE_SPEED, 2.0 * goal_distance)
            desired_velocity = direction * cruise_speed
            nominal_control = 2.5 * offset - 3.0 * (
                np.asarray(self.state.velocity, dtype=float) - desired_velocity
            )

        filtered = self.cbf.filter(self.state, nominal_control)
        if filtered.status == self.c.SolveStatus.SUCCESS:
            control = np.asarray(filtered.control, dtype=float)
            if self.snapshot.trajectory is not None:
                self.snapshot.status = f"{self.mode}, active={len(filtered.active_constraints)}"
        else:
            control = -1.8 * np.asarray(self.state.velocity, dtype=float)
            self.snapshot.status = f"CBF {filtered.status}"

        velocity = np.asarray(self.state.velocity, dtype=float).copy() + control * self.dt
        velocity[0] = max(0.0, velocity[0])
        self.state.velocity = velocity
        speed = float(np.linalg.norm(velocity))
        max_velocity = self.cbf.options.max_velocity
        if speed > max_velocity:
            self.state.velocity = velocity * (max_velocity / speed)
        next_position = np.asarray(self.state.position, dtype=float) + self.state.velocity * self.dt
        next_position[0] = max(next_position[0], position[0])
        next_position[0] = min(max(next_position[0], ROAD_X_MIN + 0.1), ROAD_X_MAX - 0.1)
        next_position[1] = min(max(next_position[1], EGO_Y_MIN), EGO_Y_MAX)
        self.state.position = next_position
        self.history.append(np.asarray(self.state.position, dtype=float).copy())

    def done(self) -> bool:
        return np.linalg.norm(np.asarray(self.state.position, dtype=float) - EGO_GOAL) < 0.18


def _draw_road(ax):
    ax.add_patch(Rectangle((ROAD_X_MIN, 0.0), ROAD_X_MAX, 7.2, facecolor="#ECE7DA", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((ROAD_X_MIN, ROAD_Y_MIN), ROAD_X_MAX, ROAD_Y_MAX - ROAD_Y_MIN, facecolor="#3B3E42", edgecolor="none", zorder=0))
    for y in (ROAD_Y_MIN, ROAD_Y_MAX):
        ax.plot([ROAD_X_MIN, ROAD_X_MAX], [y, y], color="#F6F0D8", linewidth=2.0, zorder=2)
    ax.plot([ROAD_X_MIN, ROAD_X_MAX], [LANE_CENTER_Y, LANE_CENTER_Y], color="#F6F0D8", linewidth=1.6, linestyle=(0, (10, 8)), zorder=2)
    ax.text(0.5, LANE_LOW_Y, "original lane", color="#D8D3C0", fontsize=10, va="center")
    ax.text(0.5, LANE_HIGH_Y, "passing lane", color="#D8D3C0", fontsize=10, va="center")


def _draw_ego(ax, position: np.ndarray, velocity: np.ndarray):
    angle = 0.0
    if np.linalg.norm(velocity) > 0.15:
        angle = float(np.degrees(np.arctan2(velocity[1], velocity[0])))
    x, y = position - 0.5 * EGO_SIZE
    patch = Rectangle(
        (x, y),
        EGO_SIZE[0],
        EGO_SIZE[1],
        angle=angle,
        rotation_point="center",
        facecolor="#2FA36B",
        edgecolor="#0B3D2B",
        linewidth=1.4,
        zorder=12,
    )
    ax.add_patch(patch)
    ax.arrow(position[0], position[1], 0.45, 0.0, color="#0B3D2B", width=0.012, head_width=0.12, zorder=13)


def _draw_frame(ax, sim: DynamicOvertakeSimulation, frame: int):
    c = sim.c
    t = frame * sim.dt
    ax.clear()
    _draw_road(ax)

    regions = sim.snapshot.regions or []
    for region in regions:
        _draw_poly(ax, region, facecolor="#8CC1E3", edgecolor="#2F6F9F", alpha=0.18, linewidth=0.75, zorder=1)

    planning_obstacles = sim.snapshot.obstacles_for_planning or []
    for obstacle in planning_obstacles[::3]:
        _draw_poly(ax, obstacle, facecolor="#D95F59", edgecolor="none", alpha=0.055, zorder=3)

    for obstacle in sim._current_obstacle_polygons(t):
        _draw_poly(ax, obstacle, facecolor="#D95F59", edgecolor="#5A211E", alpha=0.86, linewidth=0.9, zorder=6)

    for dyn in _dynamic_obstacles_at(c, t):
        center = np.asarray(dyn.position, dtype=float)
        velocity = np.asarray(dyn.velocity, dtype=float)
        ax.arrow(
            center[0],
            center[1],
            velocity[0] * 0.7,
            velocity[1] * 0.7,
            color="#5A211E",
            width=0.014,
            head_width=0.14,
            length_includes_head=True,
            zorder=7,
        )

    if sim.snapshot.trajectory is not None:
        planned = np.asarray(sim.snapshot.trajectory.points, dtype=float)
        ax.plot(planned[:, 0], planned[:, 1], color="#111111", linewidth=2.0, label="current GCS plan", zorder=8)

    history = np.asarray(sim.history, dtype=float)
    ax.plot(history[:, 0], history[:, 1], color="#2FA36B", linewidth=2.2, label="ego trace", zorder=9)
    _draw_ego(ax, np.asarray(sim.state.position, dtype=float), np.asarray(sim.state.velocity, dtype=float))

    ax.scatter([EGO_START[0]], [EGO_START[1]], c="#111111", s=42, label="start", zorder=10)
    ax.scatter([EGO_GOAL[0]], [EGO_GOAL[1]], c="#2FA36B", marker="*", s=70, label="goal", zorder=10)
    ax.set_title(
        f"Dynamic Overtake And Return  t={t:4.1f}s  "
        f"prediction={PLANNING_LOOKAHEAD:.1f}s/{PREDICTION_DT:.1f}s  {sim.snapshot.status}"
    )
    ax.set_xlim(-0.4, ROAD_X_MAX + 0.4)
    ax.set_ylim(-0.15, 7.35)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.18)
    ax.legend(loc="upper right", framealpha=0.92)


def _save_animation(c, args):
    sim = DynamicOvertakeSimulation(c, dt=args.dt, replan_every=args.replan_every)
    fig, ax = plt.subplots(figsize=(12, 5))

    def update(frame):
        sim.step(frame)
        _draw_frame(ax, sim, frame)
        return []

    animation = FuncAnimation(fig, update, frames=args.frames, interval=args.dt * 1000, blit=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tqdm(total=args.frames, desc="渲染动画", dynamic_ncols=True) as bar:
        animation.save(args.out, writer="pillow", fps=max(1, round(1.0 / args.dt)),
                       progress_callback=lambda i, total: bar.update(1))
    log.success(f"wrote {args.out}")
    log.info(f"final_position={np.asarray(sim.state.position, dtype=float).round(3).tolist()}")
    log.info(f"goal_distance={float(np.linalg.norm(np.asarray(sim.state.position, dtype=float) - EGO_GOAL)):.3f}")


def _save_snapshot(c, args):
    sim = DynamicOvertakeSimulation(c, dt=args.dt, replan_every=args.replan_every)
    for frame in tqdm(range(args.frames), desc="推进仿真", dynamic_ncols=True):
        sim.step(frame)
        if sim.done():
            break
    fig, ax = plt.subplots(figsize=(12, 5))
    _draw_frame(ax, sim, min(args.frames - 1, sim.frame))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=170)
    log.success(f"wrote {args.out}")
    log.info(f"final_position={np.asarray(sim.state.position, dtype=float).round(3).tolist()}")
    log.info(f"goal_distance={float(np.linalg.norm(np.asarray(sim.state.position, dtype=float) - EGO_GOAL)):.3f}")


def _show(c, args):
    sim = DynamicOvertakeSimulation(c, dt=args.dt, replan_every=args.replan_every)
    fig, ax = plt.subplots(figsize=(12, 5))
    for frame in range(args.frames):
        sim.step(frame)
        _draw_frame(ax, sim, frame)
        fig.tight_layout()
        plt.pause(args.dt)
        if sim.done():
            break
    plt.show()


def _parse_args():
    parser = argparse.ArgumentParser(description="Dynamic obstacle overtake-and-return visualization")
    parser.add_argument("--frames", type=int, default=260)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--replan-every", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("/tmp/cortado_dynamic_overtake_return.gif"))
    parser.add_argument("--snapshot", action="store_true", help="Save a png snapshot instead of an animation")
    parser.add_argument("--show", action="store_true", help="Show an interactive matplotlib window")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    c = _load_pycortado()
    if args.show:
        _show(c, args)
    elif args.snapshot:
        _save_snapshot(c, args)
    else:
        _save_animation(c, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
