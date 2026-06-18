#!/usr/bin/env python3
"""Construction-zone S-detour: ego threads scattered static obstacles.

A 3-lane road has static construction props scattered along x. They alternate
between blocking the lower half and the upper half of the road, so the only
free corridor snakes in an S shape. The ego must weave through using the same
GCS + CBF + velocity-cruise tracking stack as the overtake demo.

Fixed (non-random) obstacle layout for now; randomization can be layered on once
the scenario is stable.
"""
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

log = setup_logger("visualize_construction_detour")


# --- Road / 3-lane geometry ---
ROAD_X_MIN = 0.0
ROAD_X_MAX = 36.0
ROAD_Y_MIN = 0.35
ROAD_Y_MAX = 6.85
N_LANES = 3
LANE_EDGES = np.linspace(ROAD_Y_MIN, ROAD_Y_MAX, N_LANES + 1)        # 4 edges
LANE_CENTERS = 0.5 * (LANE_EDGES[:-1] + LANE_EDGES[1:])              # ~[1.43, 3.6, 5.77]
LANE_BOTTOM, LANE_MIDDLE, LANE_TOP = LANE_CENTERS

EGO_Y_MIN = ROAD_Y_MIN + 0.25
EGO_Y_MAX = ROAD_Y_MAX - 0.25

EGO_SIZE = np.array([1.0, 0.55])
EGO_START = np.array([1.5, LANE_BOTTOM])
EGO_GOAL = np.array([33.0, LANE_TOP])

# Regions may inflate up to the full road height: the S corridor visits both the
# bottom (lane0) and the top (lane2), so we must not cap the ceiling here.
INFLATION_Y_MAX = ROAD_Y_MAX

PLANNING_LOOKAHEAD = 6.0
CRUISE_SPEED = 2.4

# --- Static construction obstacles (fixed, scattered layout) ---
# Three bends. Each bend is a *field* of many small props (cones/barriers)
# scattered on a staggered grid, not a solid wall -- gaps between props are
# wider than the ego, so the ego is not squeezing through. Each field is biased
# to one half of the road (lower / upper / lower); the free half forms the
# corridor, so the route snakes: bottom -> top -> bottom -> top.
PROP_SIZE = 0.55  # small construction prop (square), << lane width

# Bend field: (x_min, x_max, y_min, y_max, n_cols, n_rows)
#   bend 1: lower half  -> corridor at top
#   bend 2: upper half  -> corridor at bottom
#   bend 3: lower half  -> corridor at top
# Wide spacing: ~1.75 m column pitch, ~1.5 m row pitch, so the clear gap between
# props (~1.2 m) is larger than the ego width -- the field is a scatter, not a
# wall; the S route comes from the corridor reference, not from being boxed in.
OBSTACLE_FIELDS = [
    (6.0, 13.0, 0.55, 3.85, 5, 3),
    (14.5, 21.5, 3.15, 6.45, 5, 3),
    (23.0, 30.0, 0.55, 3.85, 5, 3),
]


def _scatter_field(x_min, x_max, y_min, y_max, n_cols, n_rows):
    """Deterministic grid of small props inside the given box.

    Slight column stagger + jitter keeps it from looking mechanical, but the
    pitch is wide (>~1.6 m), so the clear gap between props stays larger than
    the ego width."""
    xs = np.linspace(x_min, x_max, n_cols)
    ys = np.linspace(y_min, y_max, n_rows)
    dy = (ys[1] - ys[0]) if n_rows > 1 else 0.0
    props = []
    for i, x in enumerate(xs):
        # Gentle stagger so the grid is not perfectly mechanical, but small
        # enough that it does not pull diagonal neighbours closer than the pitch.
        y_shift = 0.2 * dy if (i % 2 == 1) else 0.0
        for y in ys:
            yy = y + y_shift
            if yy > y_max + 1e-9:
                continue
            xx = x + 0.12 * np.sin(1.7 * y + 0.6 * i)  # mild deterministic jitter
            props.append((float(xx), float(yy), PROP_SIZE, PROP_SIZE))
    return props


STATIC_OBSTACLES = [
    prop for field in OBSTACLE_FIELDS for prop in _scatter_field(*field)
]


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


def _static_obstacle_polygons(c):
    polys = []
    for cx, cy, w, h in STATIC_OBSTACLES:
        lo = np.array([cx - w / 2, cy - h / 2])
        hi = np.array([cx + w / 2, cy + h / 2])
        polys.append(c.Polygon.box(lo, hi))
    return polys


# --- S corridor reference (drives planning targets) ---
# Piecewise reference the ego should weave through: bottom -> top -> bottom -> top.
_CORRIDOR_KNOTS = np.array([
    [ROAD_X_MIN, LANE_BOTTOM],
    [4.0, LANE_BOTTOM],
    [6.5, LANE_TOP],
    [12.5, LANE_TOP],
    [14.5, LANE_BOTTOM],
    [21.0, LANE_BOTTOM],
    [23.0, LANE_TOP],
    [30.0, LANE_TOP],
    [EGO_GOAL[0], LANE_TOP],
])


def _corridor_y(x: float) -> float:
    xs = _CORRIDOR_KNOTS[:, 0]
    ys = _CORRIDOR_KNOTS[:, 1]
    return float(np.interp(x, xs, ys))


def _planning_target(position: np.ndarray) -> np.ndarray:
    x = float(position[0])
    if x >= EGO_GOAL[0] - 0.3:
        return EGO_GOAL.copy()
    tx = min(EGO_GOAL[0], x + PLANNING_LOOKAHEAD)
    return np.array([tx, _corridor_y(tx)])


def _seed_grid(start: np.ndarray, target: np.ndarray) -> list[np.ndarray]:
    xs = np.linspace(max(0.8, start[0] - 0.2), min(ROAD_X_MAX - 0.6, target[0] + 2.0), 12)
    seeds: list[np.ndarray] = [start, target, EGO_GOAL.copy()]
    for x in xs:
        # Seed all three lanes plus the S-corridor reference at this x.
        seeds.append(np.array([x, LANE_BOTTOM]))
        seeds.append(np.array([x, LANE_MIDDLE]))
        seeds.append(np.array([x, LANE_TOP]))
        seeds.append(np.array([x, _corridor_y(x)]))
    return seeds


def _inflate_regions(c, domain, obstacles, seeds):
    caster_options = c.RayCasterOptions()
    caster_options.max_range = 40.0
    ray_caster = c.RayCaster(obstacles, caster_options)

    inflation_options = c.InflationOptions()
    inflation_options.max_radius = 40.0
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


def _plan(c, domain, start: np.ndarray, target: np.ndarray, obstacles, start_heading: float):
    regions = _inflate_regions(c, domain, obstacles, _seed_grid(start, target))
    if not regions:
        return PlannerSnapshot(None, regions, "no regions")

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
    trajectory_options.enforce_final_heading = False

    result = c.Solver(graph).solve_points(start, target, trajectory_options)
    if result.status != c.SolveStatus.SUCCESS:
        return PlannerSnapshot(None, regions, f"GCS {result.status}")
    return PlannerSnapshot(result.trajectory, regions, "tracking")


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


class ConstructionDetourSimulation:
    def __init__(self, c, *, dt: float, replan_every: int):
        self.c = c
        self.dt = dt
        self.replan_every = replan_every
        self.domain = c.Polygon.box(np.array([ROAD_X_MIN, ROAD_Y_MIN]), np.array([ROAD_X_MAX, INFLATION_Y_MAX]))
        self.control_domain = c.Polygon.box(np.array([ROAD_X_MIN, EGO_Y_MIN]), np.array([ROAD_X_MAX, EGO_Y_MAX]))
        self.static_obstacles = _static_obstacle_polygons(c)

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
        self.cbf.set_obstacles(self.static_obstacles)

        self.state = c.RobotState()
        self.state.position = EGO_START.copy()
        self.state.velocity = np.zeros(2)
        self.history = [np.array(EGO_START, dtype=float)]
        self.snapshot = PlannerSnapshot()
        self.frame = 0

    def step(self, frame: int) -> None:
        self.frame = frame
        t = frame * self.dt
        position = np.asarray(self.state.position, dtype=float)
        target = _planning_target(position)

        if frame % self.replan_every == 0 or self.snapshot.trajectory is None:
            velocity = np.asarray(self.state.velocity, dtype=float)
            start_heading = float(np.arctan2(velocity[1], velocity[0])) if np.linalg.norm(velocity) > 0.15 else 0.0
            next_snapshot = _plan(self.c, self.domain, position, target, self.static_obstacles, start_heading)
            if next_snapshot.trajectory is not None or self.snapshot.trajectory is None:
                self.snapshot = next_snapshot
            else:
                self.snapshot.regions = next_snapshot.regions
                self.snapshot.status = f"{next_snapshot.status}, keeping last plan"

        if self.snapshot.trajectory is None:
            lane_target = np.array([min(EGO_GOAL[0], position[0] + 1.0), _corridor_y(position[0] + 1.0)])
            nominal_control = 1.8 * (lane_target - position) - 2.4 * np.asarray(self.state.velocity, dtype=float)
        else:
            local_target = _lookahead_target(self.snapshot.trajectory, position)
            offset = local_target - position
            distance = float(np.linalg.norm(offset))
            direction = offset / distance if distance > 1e-6 else np.zeros(2)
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
                self.snapshot.status = f"detour, active={len(filtered.active_constraints)}"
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
        return np.linalg.norm(np.asarray(self.state.position, dtype=float) - EGO_GOAL) < 0.2


def _draw_road(ax):
    ax.add_patch(Rectangle((ROAD_X_MIN, 0.0), ROAD_X_MAX, ROAD_Y_MAX + 0.35, facecolor="#ECE7DA", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((ROAD_X_MIN, ROAD_Y_MIN), ROAD_X_MAX, ROAD_Y_MAX - ROAD_Y_MIN, facecolor="#3B3E42", edgecolor="none", zorder=0))
    for y in (ROAD_Y_MIN, ROAD_Y_MAX):
        ax.plot([ROAD_X_MIN, ROAD_X_MAX], [y, y], color="#F6F0D8", linewidth=2.0, zorder=2)
    for y in LANE_EDGES[1:-1]:
        ax.plot([ROAD_X_MIN, ROAD_X_MAX], [y, y], color="#F6F0D8", linewidth=1.4, linestyle=(0, (10, 8)), zorder=2)
    for k, yc in enumerate(LANE_CENTERS):
        ax.text(0.4, yc, f"lane{k}", color="#D8D3C0", fontsize=9, va="center")


def _draw_ego(ax, position: np.ndarray, velocity: np.ndarray):
    angle = 0.0
    if np.linalg.norm(velocity) > 0.15:
        angle = float(np.degrees(np.arctan2(velocity[1], velocity[0])))
    x, y = position - 0.5 * EGO_SIZE
    patch = Rectangle((x, y), EGO_SIZE[0], EGO_SIZE[1], angle=angle, rotation_point="center",
                      facecolor="#2FA36B", edgecolor="#0B3D2B", linewidth=1.4, zorder=12)
    ax.add_patch(patch)
    ax.arrow(position[0], position[1], 0.45, 0.0, color="#0B3D2B", width=0.012, head_width=0.12, zorder=13)


def _draw_frame(ax, sim: ConstructionDetourSimulation, frame: int):
    t = frame * sim.dt
    ax.clear()
    _draw_road(ax)

    for region in (sim.snapshot.regions or []):
        _draw_poly(ax, region, facecolor="#8CC1E3", edgecolor="#2F6F9F", alpha=0.16, linewidth=0.75, zorder=1)

    for obstacle in sim.static_obstacles:
        _draw_poly(ax, obstacle, facecolor="#ff8c1a", edgecolor="#5a2d00", alpha=0.92, linewidth=1.0, zorder=6)

    if sim.snapshot.trajectory is not None:
        planned = np.asarray(sim.snapshot.trajectory.points, dtype=float)
        ax.plot(planned[:, 0], planned[:, 1], color="#111111", linewidth=2.0, label="current GCS plan", zorder=8)

    history = np.asarray(sim.history, dtype=float)
    ax.plot(history[:, 0], history[:, 1], color="#2FA36B", linewidth=2.2, label="ego trace", zorder=9)
    _draw_ego(ax, np.asarray(sim.state.position, dtype=float), np.asarray(sim.state.velocity, dtype=float))

    ax.scatter([EGO_START[0]], [EGO_START[1]], c="#111111", s=42, label="start", zorder=10)
    ax.scatter([EGO_GOAL[0]], [EGO_GOAL[1]], c="#2FA36B", marker="*", s=90, label="goal", zorder=10)
    ax.set_title(f"Construction-zone S-detour  t={t:4.1f}s  {sim.snapshot.status}")
    ax.set_xlim(-0.4, ROAD_X_MAX + 0.4)
    ax.set_ylim(-0.15, ROAD_Y_MAX + 0.7)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.18)
    ax.legend(loc="upper right", framealpha=0.92)


def _save_animation(c, args):
    sim = ConstructionDetourSimulation(c, dt=args.dt, replan_every=args.replan_every)
    fig, ax = plt.subplots(figsize=(15, 4.4))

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
    sim = ConstructionDetourSimulation(c, dt=args.dt, replan_every=args.replan_every)
    for frame in tqdm(range(args.frames), desc="推进仿真", dynamic_ncols=True):
        sim.step(frame)
        if sim.done():
            break
    fig, ax = plt.subplots(figsize=(15, 4.4))
    _draw_frame(ax, sim, min(args.frames - 1, sim.frame))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=170)
    log.success(f"wrote {args.out}")
    log.info(f"final_position={np.asarray(sim.state.position, dtype=float).round(3).tolist()}")
    log.info(f"goal_distance={float(np.linalg.norm(np.asarray(sim.state.position, dtype=float) - EGO_GOAL)):.3f}")


def _parse_args():
    parser = argparse.ArgumentParser(description="Construction-zone S-detour visualization")
    parser.add_argument("--frames", type=int, default=320)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--replan-every", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("/tmp/cortado_construction_detour.gif"))
    parser.add_argument("--snapshot", action="store_true", help="Save a png snapshot instead of an animation")
    parser.add_argument("--show", action="store_true", help="Show an interactive matplotlib window")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    c = _load_pycortado()
    if args.snapshot:
        _save_snapshot(c, args)
    else:
        _save_animation(c, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
