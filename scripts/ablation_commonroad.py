#!/usr/bin/env python3
"""CommonRoad (NGSIM US-101 真实高速) 上的相对系消融 —— C1 的真实数据证据。

与 ablation_relative_frame.py(合成场景) 同款指标，但场景来自真实车流：
  绝对系 v_ref=0  vs  相对系 v_ref=ego_speed·(+x)
  指标：走廊跨切片断裂数 + 端到端规划成功率。
聚合 N 个 US-101 场景，并按场景平均车速分桶画核心图（成功率 vs 车速，绝对 vs 相对）。

必须用 venv 跑：.venv-drake/bin/python scripts/ablation_commonroad.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import commonroad_adapter as A

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_jobs_arg, parallel_map, setup_logger  # noqa: E402

log = setup_logger("ablation_commonroad")

c = A.c   # 复用 adapter 已加载的 pycortado

HORIZON = 7.0
SLICE_DT = 0.25
# Cortado 把 ego 当质点规划，靠给障碍加 inflation 代替 ego 车身尺寸(Minkowski sum)。
# 因此 inflation 必须 ≥ ego 半车身，否则质点 reference 避开的是膨胀后障碍，但 ego 真
# 车身(半长2.4/半宽1.0)仍会撞进去。这里 = 标准车(4.8x2.0)半身 + 安全余量。
EGO_HALF = (2.4, 1.0)
OBSTACLE_INFLATION = (EGO_HALF[0] + 0.3, EGO_HALF[1] + 0.2)   # = (2.7, 1.2)


def max_speed_for(scene):
    """时间分配速度上限：给巡航留裕度，避免门时间窗塌缩把相对系误判 INFEASIBLE
    （见合成脚本与记忆 relative-frame-ablation-findings 的 max_speed 陷阱）。"""
    return max(scene.ego_speed, scene.mean_traffic_speed, 1.0) * 1.75 + 5.0


def ego_pred_pos(scene, t):
    """真实场景 ego 沿 +x 匀速直行（保持当前车道，意图未知不强制变道）。"""
    return np.array([scene.ego_pos[0] + scene.ego_speed * t, scene.ego_pos[1]])


def obstacle_box_at(o, t):
    center = np.asarray(o.position) + np.asarray(o.velocity) * t
    half = 0.5 * np.asarray(o.size) + np.asarray(OBSTACLE_INFLATION)
    return c.Polygon.box(center - half, center + half)


def corridor_connectivity(scene, v_ref):
    """Layer1：相邻切片凸集连通性（Prop 1 的正确指标，纯几何、不含图搜索）。

    返回 (断裂切片数, 最小相邻重叠面积)。同向高速相对速度小，断裂(硬指标)区分度
    低，但最小重叠(连续裕度)能在未断裂时也分出相对系的优势 —— 这是主指标。
    """
    origin = np.asarray(scene.ego_pos, dtype=float)
    tf = c.RelativeTransform(origin, np.array([v_ref, 0.0]), 0.0)
    times = np.arange(0.0, HORIZON + 1e-9, SLICE_DT)
    regions = []
    for t in times:
        rel_obs = [tf.footprint_to_relative(obstacle_box_at(o, t), t)
                   for o in scene.obstacles]
        rel_dom = tf.footprint_to_relative(scene.domain, t)
        seed = tf.to_relative(ego_pred_pos(scene, t), t)
        caster = c.RayCaster(rel_obs, c.RayCasterOptions())
        r = caster.inflate_convex_region(seed, rel_dom, c.InflationOptions())
        ok = r.status in (c.SolveStatus.SUCCESS, c.SolveStatus.MAX_ITERATIONS)
        regions.append(r.region if ok else None)
    overlaps = []
    for i in range(len(regions) - 1):
        a, b = regions[i], regions[i + 1]
        if a is None or b is None:
            overlaps.append(0.0)
            continue
        ov = a.overlap_region(b, 1e-9)
        overlaps.append(ov.area() if ov is not None else 0.0)
    overlaps = np.array(overlaps)
    broken = int((overlaps < 1e-6).sum())
    min_ov = float(overlaps.min()) if len(overlaps) else 0.0
    return broken, min_ov


def plan_endtoend(scene, v_ref):
    """Layer2：端到端 SpacetimePlanner，返回是否 SUCCESS。"""
    opts = c.SpacetimePlannerOptions()
    opts.corridor.horizon = HORIZON
    opts.corridor.slice_dt = SLICE_DT
    opts.corridor.t0 = 0.0
    opts.corridor.reference_velocity = np.array([v_ref, 0.0])
    opts.corridor.obstacle_inflation = np.array(OBSTACLE_INFLATION)
    opts.forward_direction = np.array([1.0, 0.0])
    opts.retiming_iterations = 2
    opts.time_allocation.max_speed = max_speed_for(scene)
    opts.time_allocation.reference_speed = max(scene.ego_speed, 1.0)

    eo = c.EgoPredictionOptions()
    eo.start_position = np.asarray(scene.ego_pos, dtype=float)
    eo.travel_direction = np.array([1.0, 0.0])
    eo.initial_speed = scene.ego_speed
    eo.t0 = 0.0
    eo.horizon = HORIZON
    eo.dt = SLICE_DT
    eo.command.target_lateral = float(scene.ego_pos[1])
    eo.command.lateral_transition_time = 2.5
    ego = c.predict_ego_kinematic(eo)

    res = c.SpacetimePlanner(opts).plan(ego, scene.obstacles, scene.domain)
    return 1.0 if res.status == c.SolveStatus.SUCCESS else 0.0


# ============================================================================
# 主实验：遍历 US-101 场景，每个跑 绝对系 vs 相对系
# ============================================================================
def _scene_row(xml_path):
    """并行 worker：从 XML 就地载入场景 → (name, mean_speed, abs_brk, rel_brk,
    abs_minov, rel_minov, abs_succ, rel_succ) 或 None（非直线/解析失败）。"""
    try:
        s = A.load_scene(xml_path)
    except Exception:  # noqa: BLE001
        return None
    if s is None:
        return None
    ab, aov = corridor_connectivity(s, 0.0)
    rb, rov = corridor_connectivity(s, s.ego_speed)
    return (s.name, s.mean_traffic_speed, ab, rb, aov, rov,
            plan_endtoend(s, 0.0), plan_endtoend(s, s.ego_speed))


def run(limit=None, jobs=None):
    # 行: (name, mean_speed, abs_broken, rel_broken, abs_minov, rel_minov,
    #      abs_succ, rel_succ)
    import glob
    import os
    files = sorted(glob.glob(os.path.join(A.US101_DIR, "*.xml")))
    if limit:
        files = files[:limit]
    results = parallel_map(_scene_row, files, jobs=jobs,
                           desc="US-101 场景", log=log)
    rows = [r for r in results if r is not None]
    for r in rows:
        log.info(f"  {r[0]:22s} 均速={r[1]:4.1f}  断裂 abs/rel={r[2]}/{r[3]}  "
                 f"最小重叠 abs/rel={r[4]:6.1f}/{r[5]:6.1f}  "
                 f"成功 abs/rel={r[6]:.0f}/{r[7]:.0f}")
    return rows


def make_plots(outdir, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib 不可用，跳过画图")
        return
    arr = np.array([(r[1], r[2], r[3], r[4], r[5]) for r in rows])
    # 列: 0 mean_speed, 1 abs_broken, 2 rel_broken, 3 abs_minov, 4 rel_minov
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))

    # 左（核心图）：最小相邻重叠裕度 绝对系 vs 相对系，对角线上方=相对系更宽裕。
    m = max(arr[:, 3].max(), arr[:, 4].max()) * 1.05 + 1
    ax[0].plot([0, m], [0, m], "k--", lw=1, alpha=0.5)
    sc = ax[0].scatter(arr[:, 3], arr[:, 4], c=arr[:, 0], cmap="viridis", s=24)
    ax[0].set(title="Min adjacent overlap: relative vs absolute (US-101, KEY)",
              xlabel="absolute v_ref=0  (min overlap, m^2)",
              ylabel="relative v_ref=ego  (min overlap, m^2)",
              xlim=(0, m), ylim=(0, m))
    fig.colorbar(sc, ax=ax[0], label="scene mean speed (m/s)")
    above = np.mean(arr[:, 4] > arr[:, 3] + 1e-6)
    ax[0].text(0.05 * m, 0.92 * m, f"relative wider: {above:.0%}", fontsize=11)
    ax[0].grid(alpha=0.3)

    # 右：断裂场景率 vs 车速分桶。
    edges = [0, 5, 8, 11, 14, 100]
    xs, ab, rb = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = arr[(arr[:, 0] >= lo) & (arr[:, 0] < hi)]
        if not len(sub):
            continue
        xs.append((lo + min(hi, lo + 4)) / 2)
        ab.append(np.mean(sub[:, 1] > 0))
        rb.append(np.mean(sub[:, 2] > 0))
    ax[1].plot(xs, ab, "s-", label="absolute (v_ref=0)")
    ax[1].plot(xs, rb, "o-", label="relative (v_ref=ego)")
    ax[1].set(title="Fraction of scenes with broken corridor vs speed",
              xlabel="scene mean speed (m/s)", ylabel="fraction broken",
              ylim=(-0.05, 1.05))
    ax[1].legend(); ax[1].grid(alpha=0.3)

    fig.tight_layout()
    p = outdir / "ablation_commonroad_us101.png"
    fig.savefig(p, dpi=130)
    log.success(f"图已保存: {p}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("limit", type=int, nargs="?", default=None,
                        help="只跑前 N 个场景（调试用）")
    add_jobs_arg(parser)
    args = parser.parse_args()
    limit = args.limit
    outdir = Path(__file__).resolve().parents[1] / "benchmark" / "commonroad"
    outdir.mkdir(parents=True, exist_ok=True)

    log.info(f"遍历 US-101 直线高速场景 (limit={limit}) ...")
    rows = run(limit=limit, jobs=args.jobs)
    if not rows:
        log.error("没有读到场景，检查 data/commonroad/.../US101 是否存在")
        return

    with open(outdir / "us101_per_scene.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "mean_speed", "abs_broken", "rel_broken",
                    "abs_min_overlap", "rel_min_overlap",
                    "abs_success", "rel_success"])
        w.writerows(rows)
    make_plots(outdir, rows)

    n = len(rows)
    abs_s = np.mean([r[6] for r in rows]); rel_s = np.mean([r[7] for r in rows])
    abs_brk = sum(r[2] > 0 for r in rows); rel_brk = sum(r[3] > 0 for r in rows)
    abs_ov = np.mean([r[4] for r in rows]); rel_ov = np.mean([r[5] for r in rows])
    wider = np.mean([r[5] > r[4] + 1e-6 for r in rows])
    log.info("=== 聚合 (N=%d 场景) ===" % n)
    log.info(f"最小重叠裕度(主指标): 绝对系={abs_ov:.1f}  相对系={rel_ov:.1f}  "
             f"相对系更宽裕场景占比={wider:.0%}")
    log.info(f"有走廊断裂的场景数:   绝对系={abs_brk}  相对系={rel_brk}")
    log.info(f"端到端成功率:         绝对系={abs_s:.2f}  相对系={rel_s:.2f}  "
             f"(同向车流相对速度小，成功率区分度低，看裕度/断裂)")
    if wider > 0.6 and rel_brk <= abs_brk:
        log.success(">> C1 在真实 US-101 数据上成立: 相对系走廊裕度更大、断裂更少")
    else:
        log.warning(">> 注意: 真实数据未复现 C1 趋势，需复查")


if __name__ == "__main__":
    main()
