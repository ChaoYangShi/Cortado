#!/usr/bin/env python3

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup_logger  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

log = setup_logger("visualize_lane_change")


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


def _poly_xy(poly):
    vertices = np.asarray(poly.vertices, dtype=float)
    closed = np.vstack([vertices, vertices[0]])
    return closed[:, 0], closed[:, 1]


def _raycaster_regions(c, domain, obstacles):
    caster_options = c.RayCasterOptions()
    caster_options.max_range = 20.0
    ray_caster = c.RayCaster(obstacles, caster_options)

    inflation_options = c.InflationOptions()
    inflation_options.max_radius = 20.0
    inflation_options.max_iterations = 8
    inflation_options.min_area_growth = 1e-6

    seeds = [
        np.array([0.5, 1.0]),
        np.array([2.0, 1.0]),
        np.array([3.0, 1.9]),
        np.array([4.6, 2.1]),
        np.array([6.0, 2.2]),
        np.array([7.6, 2.2]),
        np.array([8.5, 2.2]),
        np.array([3.0, 0.35]),
        np.array([4.6, 0.35]),
    ]

    regions = []
    for seed in seeds:
        result = ray_caster.inflate_convex_region(seed, domain, inflation_options)
        if result.status != c.SolveStatus.SUCCESS or not result.region.is_valid():
            raise RuntimeError(f"RayCaster inflation failed at seed {seed}: {result.status}")
        if not any(result.region.overlaps(region, 1e-4) and abs(result.region.area() - region.area()) < 1e-4 for region in regions):
            regions.append(result.region)
    return regions


def main() -> int:
    c = _load_pycortado()

    safe_region = c.Polygon.box(np.array([0.0, 0.0]), np.array([9.0, 3.0]))
    obstacle = c.Polygon.box(np.array([3.2, 0.75]), np.array([4.1, 1.55]))
    regions = _raycaster_regions(c, safe_region, [obstacle])

    graph = c.Graph()
    for i, region in enumerate(regions):
        graph.add_node(region, region.centroid(), f"region_{i}")
    graph.connect_overlapping_regions(1e-6, True)

    solver = c.Solver(graph)
    trajectory_options = c.TrajectoryOptions()
    trajectory_options.points_per_region = 8
    result = solver.solve_points(
        np.array([0.5, 1.0]), np.array([8.5, 2.2]), trajectory_options
    )
    if result.status != c.SolveStatus.SUCCESS:
        raise RuntimeError(f"GCS solve failed: {result.status}")

    cbf_options = c.CbfOptions()
    cbf_options.dt = 0.05
    cbf_options.max_control = 6.0
    cbf_options.max_velocity = 3.0
    cbf_options.position_gain = 4.0
    cbf_options.velocity_gain = 2.0
    cbf_filter = c.CbfFilter(cbf_options)
    cbf_filter.set_safe_region(safe_region)
    cbf_filter.set_obstacles([obstacle])

    state = c.RobotState()
    state.position = np.array([0.5, 1.0])
    state.velocity = np.array([0.0, 0.0])

    simulated = [np.array(state.position, dtype=float)]
    dt = cbf_options.dt
    steps = 180
    for k in tqdm(range(steps), desc="CBF 跟踪仿真", dynamic_ncols=True):
        t = min(k * dt, result.trajectory.time[-1])
        filtered = cbf_filter.filter_trajectory(state, result.trajectory, t)
        if filtered.status != c.SolveStatus.SUCCESS:
            raise RuntimeError(f"CBF filter failed at step {k}: {filtered.status}")
        state.velocity = state.velocity + np.asarray(filtered.control) * dt
        speed = np.linalg.norm(state.velocity)
        if speed > cbf_options.max_velocity:
            state.velocity = state.velocity * (cbf_options.max_velocity / speed)
        state.position = state.position + state.velocity * dt
        simulated.append(np.array(state.position, dtype=float))
        if np.linalg.norm(state.position - np.array([8.5, 2.2])) < 0.08:
            break

    planned = np.asarray(result.trajectory.points, dtype=float)
    simulated = np.asarray(simulated, dtype=float)

    fig, ax = plt.subplots(figsize=(10, 4))
    for region in regions:
        x, y = _poly_xy(region)
        ax.fill(x, y, color="#B7D7F0", alpha=0.35, linewidth=0)
        ax.plot(x, y, color="#2F6F9F", linewidth=1.0)

    ox, oy = _poly_xy(obstacle)
    ax.fill(ox, oy, color="#D95F59", alpha=0.75, label="obstacle")

    ax.plot(planned[:, 0], planned[:, 1], color="#2B2B2B", linewidth=2.0, label="Bezier GCS")
    ax.plot(simulated[:, 0], simulated[:, 1], color="#2FA36B", linewidth=2.2, label="CBF tracked")
    ax.scatter([planned[0, 0], planned[-1, 0]], [planned[0, 1], planned[-1, 1]], c=["#111111", "#2FA36B"], s=45)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.2, 9.2)
    ax.set_ylim(-0.2, 3.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)

    out = Path(os.environ.get("CORTADO_VIS_OUT", "/tmp/cortado_lane_change.png"))
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    log.success(f"wrote {out}")
    log.info(f"path_nodes={result.path.nodes}")
    log.info(f"planned_points={len(planned)} simulated_points={len(simulated)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
