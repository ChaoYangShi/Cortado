#!/usr/bin/env python3
"""相对系时空走廊的 GIF 动画（只画相对系 v_ref=ego）。

逐时间切片推进：高亮当前切片膨胀出的走廊截面 + 当前时刻障碍 footprint + ego seed，
历史切片留淡影。相对系里障碍近静止、走廊直立连通，动画中可见截面平稳叠合推进。

用法: .venv-drake/bin/python scripts/animate_relative_frame_corridor.py [场景名子串]
默认 USA_US101-8_5。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import commonroad_adapter as A
import ablation_commonroad as AC
from visualize_relative_frame_corridor import slice_regions, find_scene

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup_logger  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

log = setup_logger("animate_relative_frame_corridor")

c = A.c


def reference_rel(scene):
    """跑完整 SpacetimePlanner，返回规划 reference(避障轨迹) 在相对系的 [(t, xy)]。
    区别于 warm-start 种子：reference 经图搜索+时间分配，是避开障碍的最终轨迹。"""
    opts = c.SpacetimePlannerOptions()
    opts.corridor.horizon = AC.HORIZON
    opts.corridor.slice_dt = AC.SLICE_DT
    opts.corridor.t0 = 0.0
    opts.corridor.reference_velocity = np.array([scene.ego_speed, 0.0])
    opts.corridor.obstacle_inflation = np.array(AC.OBSTACLE_INFLATION)
    opts.forward_direction = np.array([1.0, 0.0])
    opts.retiming_iterations = 2
    opts.time_allocation.max_speed = AC.max_speed_for(scene)
    opts.time_allocation.reference_speed = max(scene.ego_speed, 1.0)
    eo = c.EgoPredictionOptions()
    eo.start_position = np.asarray(scene.ego_pos, dtype=float)
    eo.travel_direction = np.array([1.0, 0.0])
    eo.initial_speed = scene.ego_speed
    eo.t0 = 0.0
    eo.horizon = AC.HORIZON
    eo.dt = AC.SLICE_DT
    eo.command.target_lateral = float(scene.ego_pos[1])
    eo.command.lateral_transition_time = 2.5
    ego = c.predict_ego_kinematic(eo)
    res = c.SpacetimePlanner(opts).plan(ego, scene.obstacles, scene.domain)
    if res.status != c.SolveStatus.SUCCESS:
        return None
    tf = c.RelativeTransform(np.asarray(scene.ego_pos, dtype=float),
                             np.array([scene.ego_speed, 0.0]), 0.0)
    pts = np.array(res.reference.points)
    tms = np.array(res.reference.time)
    return [(float(t), tf.to_relative(p, t)) for p, t in zip(pts, tms)]


def main():
    name_sub = sys.argv[1] if len(sys.argv) > 1 else "US101-8_5"
    scene = find_scene(name_sub)
    if scene is None:
        log.error(f"未找到含 '{name_sub}' 的直线高速场景")
        return

    data = slice_regions(scene, scene.ego_speed)   # 只要相对系
    n = len(data)
    ref = reference_rel(scene)   # 规划器最终避障轨迹（相对系）；None=规划失败

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from matplotlib.patches import Polygon as MplPoly
    from matplotlib.animation import FuncAnimation, PillowWriter

    cmap = cm.get_cmap("viridis")

    # 统一坐标范围（用所有切片的截面 + 障碍包络）。
    allx, ally = [], []
    for t, reg, rel_obs, seed in data:
        if reg is not None:
            v = np.array(reg.vertices); allx += list(v[:, 0]); ally += list(v[:, 1])
        allx.append(seed[0]); ally.append(seed[1])
    pad = 5.0
    xlim = (min(allx) - pad, max(allx) + pad)
    ylim = (min(ally) - pad, max(ally) + pad)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.patch.set_facecolor("white")
    egox, egoy, egov = scene.ego_pos[0], scene.ego_pos[1], scene.ego_speed

    def to_rel(line, t):
        return np.asarray(line) - np.array([egox + egov * t, egoy])

    def render(k):
        ax.clear()
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
        ax.set_facecolor("#eef1f4")
        ax.set_xlabel("x_rel (m)"); ax.set_ylabel("y_rel (m)")
        t, reg, rel_obs, seed = data[k]

        # 路面：车道边界线随 t 后退流动（ego 跟随 v_ref，路面向 -x 流过）。
        for line in scene.lane_lines:
            rl = to_rel(line, t)
            ax.plot(rl[:, 0], rl[:, 1], color="#9aa6b2", lw=1.0, alpha=0.7, zorder=1)

        # 历史切片走廊（淡填，看直立叠合）
        for i in range(k):
            r = data[i][1]
            if r is not None:
                v = np.array(r.vertices)
                ax.add_patch(MplPoly(v, closed=True, facecolor=cmap(i / max(n - 1, 1)),
                                     edgecolor="none", alpha=0.06, zorder=2))
        # 当前切片走廊（青色高亮描边 + 淡填）
        if reg is not None:
            v = np.array(reg.vertices)
            ax.add_patch(MplPoly(v, closed=True, facecolor="#1bb6c1",
                                 edgecolor="#0d7c85", alpha=0.30, lw=2.2, zorder=3))
        # 当前时刻障碍（画成车：蓝灰填充 + 深边）
        for poly in rel_obs:
            v = np.array(poly.vertices)
            ax.add_patch(MplPoly(v, closed=True, facecolor="#4a6fa5",
                                 edgecolor="#22324d", alpha=0.85, lw=0.8, zorder=4))
        # 规划器最终避障轨迹（reference，经图搜索+时间分配；非裸 warm-start 种子）
        if ref is not None:
            past = [xy for (tr, xy) in ref if tr <= t + 1e-9]
            if len(past) >= 2:
                pa = np.array(past)
                ax.plot(pa[:, 0], pa[:, 1], "-", color="crimson", lw=2.2, zorder=5)
            if past:
                p = past[-1]
                # ego 画成红色小车（矩形，朝 +x）
                ax.add_patch(MplPoly(
                    [[p[0] - 2.4, p[1] - 1.0], [p[0] + 2.4, p[1] - 1.0],
                     [p[0] + 2.4, p[1] + 1.0], [p[0] - 2.4, p[1] + 1.0]],
                    closed=True, facecolor="crimson", edgecolor="darkred",
                    lw=1.0, zorder=6))
        else:
            ax.text(0.5, 0.5, "plan FAILED", transform=ax.transAxes,
                    color="red", ha="center", fontsize=14)

        # 时间进度条（底部）
        frac = (k + 1) / n
        ax.barh(ylim[0] + 0.6, frac * (xlim[1] - xlim[0]), left=xlim[0],
                height=0.5, color="#0d7c85", alpha=0.6, zorder=7)
        ax.set_title(f"{scene.name}   Relative frame (v_ref = ego = "
                     f"{scene.ego_speed:.1f} m/s)    t = {t:.2f} s   "
                     f"[{k+1}/{n}]", fontsize=11)
        ax.grid(alpha=0.15)
        return ax.patches

    anim = FuncAnimation(fig, render, frames=n, interval=180, blit=False)
    out = Path(__file__).resolve().parents[1] / "benchmark" / "commonroad"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"anim_{scene.name}.gif"
    # tqdm 跟踪逐帧渲染进度（PillowWriter 每帧回调 progress_callback）。
    with tqdm(total=n, desc=f"渲染 {scene.name}", dynamic_ncols=True) as bar:
        anim.save(p, writer=PillowWriter(fps=6),
                  progress_callback=lambda i, total: bar.update(1))
    log.success(f"GIF 已保存: {p}")
    log.info(f"场景 {scene.name}: ego={scene.ego_speed:.1f} m/s, "
             f"{scene.n_obstacles} 障碍, {n} 帧")


if __name__ == "__main__":
    main()
