#!/usr/bin/env python3
"""可视化单个 CommonRoad 场景的「绝对系 vs 相对系」时空走廊对比。

两栏俯视图(各自相对参考系的 x-y 平面)，叠加所有时间切片膨胀出的走廊截面多边形
(按时间渐变着色) + 障碍 footprint。相邻切片不重叠(断裂)处标红虚线提示。
直观展示：绝对系障碍跨切片移动→截面错位/断裂；相对系障碍近静止→截面直立连通。

用法: .venv-drake/bin/python scripts/visualize_relative_frame_corridor.py [场景名子串]
默认 USA_US101-8_5（绝对系断裂、规划失败；相对系连通、成功）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import commonroad_adapter as A
import ablation_commonroad as AC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup_logger  # noqa: E402

log = setup_logger("visualize_relative_frame_corridor")

c = A.c


def slice_regions(scene, v_ref):
    """返回 [(t, region 或 None, [障碍相对多边形], ego_seed_rel)]。"""
    origin = np.asarray(scene.ego_pos, dtype=float)
    tf = c.RelativeTransform(origin, np.array([v_ref, 0.0]), 0.0)
    times = np.arange(0.0, AC.HORIZON + 1e-9, AC.SLICE_DT)
    out = []
    for t in times:
        rel_obs = [tf.footprint_to_relative(AC.obstacle_box_at(o, t), t)
                   for o in scene.obstacles]
        rel_dom = tf.footprint_to_relative(scene.domain, t)
        seed = tf.to_relative(AC.ego_pred_pos(scene, t), t)
        r = c.RayCaster(rel_obs, c.RayCasterOptions()).inflate_convex_region(
            seed, rel_dom, c.InflationOptions())
        ok = r.status in (c.SolveStatus.SUCCESS, c.SolveStatus.MAX_ITERATIONS)
        out.append((t, r.region if ok else None, rel_obs, seed))
    return out


def draw_panel(ax, scene, v_ref, title, plt):
    import matplotlib.cm as cm
    from matplotlib.patches import Polygon as MplPoly

    data = slice_regions(scene, v_ref)
    n = len(data)
    cmap = cm.get_cmap("viridis")

    regs = [d[1] for d in data]
    for i, (t, reg, rel_obs, seed) in enumerate(data):
        col = cmap(i / max(n - 1, 1))
        # 走廊截面
        if reg is not None:
            v = np.array(reg.vertices)
            ax.add_patch(MplPoly(v, closed=True, facecolor=col, edgecolor=col,
                                 alpha=0.18, lw=0.8))
        # ego seed 轨迹点
        ax.plot(seed[0], seed[1], ".", color=col, ms=4)

    # 障碍 footprint：只画首/中/末三个时刻，避免糊成一片
    from matplotlib.patches import Polygon as MplPoly2
    for idx in (0, n // 2, n - 1):
        for poly in data[idx][2]:
            v = np.array(poly.vertices)
            ax.add_patch(MplPoly2(v, closed=True, facecolor="0.55",
                                  edgecolor="0.3", alpha=0.35, lw=0.5))

    # 标红：相邻切片断裂处（取两切片 ego seed 中点画红叉）
    broken = 0
    for i in range(n - 1):
        a, b = regs[i], regs[i + 1]
        ov = (a.overlap_region(b, 1e-9) if (a is not None and b is not None)
              else None)
        if ov is None or ov.area() < 1e-6:
            broken += 1
            mid = 0.5 * (data[i][3] + data[i + 1][3])
            ax.plot(mid[0], mid[1], "x", color="red", ms=11, mew=2.5)

    ax.set_title(f"{title}  (broken={broken})")
    ax.set_aspect("equal")
    ax.set_xlabel("x_rel (m)"); ax.set_ylabel("y_rel (m)")
    ax.grid(alpha=0.3)


def find_scene(name_sub):
    for s in A.iter_us101_scenes():
        if name_sub in s.name:
            return s
    return None


def main():
    name_sub = sys.argv[1] if len(sys.argv) > 1 else "US101-8_5"
    scene = find_scene(name_sub)
    if scene is None:
        log.error(f"未找到含 '{name_sub}' 的直线高速场景")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    draw_panel(ax[0], scene, 0.0, "Absolute frame (v_ref=0)", plt)
    draw_panel(ax[1], scene, scene.ego_speed,
               f"Relative frame (v_ref=ego={scene.ego_speed:.1f})", plt)
    fig.suptitle(f"{scene.name}  |  ego={scene.ego_speed:.1f} m/s, "
                 f"{scene.n_obstacles} obstacles  |  red x = corridor break",
                 fontsize=12)
    fig.tight_layout()

    out = Path(__file__).resolve().parents[1] / "benchmark" / "commonroad"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"viz_{scene.name}.png"
    fig.savefig(p, dpi=130)
    log.success(f"图已保存: {p}")
    log.info(f"场景 {scene.name}: ego={scene.ego_speed:.1f} m/s, {scene.n_obstacles} 障碍")


if __name__ == "__main__":
    main()
