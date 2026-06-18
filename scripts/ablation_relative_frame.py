#!/usr/bin/env python3
"""相对伽利略时空系消融实验（验证主贡献 C1：相对系消畸变）。

回答一个问题：相对参考系到底有没有用？用数据证两件事——
  Prop 1（畸变界）：prism 截面保守度 ∝ ‖v_obs − v_ref‖。v_ref 从 0 升到巡航速度，
                    同向高速车流的走廊截面应单调变大、变直。
  C1→成功率     ：畸变消除最终转化为规划成功率提升，高相对速度时优势拉开。

核心杠杆：opts.corridor.reference_velocity = v_ref。
  v_ref=0  ⟹ 伽利略平移退化为纯平移，障碍在"相对"系里仍全速移动 ⟹ prism 倾斜
            ⟹ 几何上等价于绝对系（纯平移不改变截面形状/面积）。这是干净的绝对系基线。
  v_ref=cruise ⟹ 全相对系。

两层实验隔离混淆变量（reference_velocity 同时控制伽利略平移与 ResolveSeed 投影轴）：
  Layer 1（纯几何）：绕过 planner，直接 RayCaster 膨胀，唯一变量=是否减 v_ref·t，
                    量截面面积 —— 最干净地证 Prop 1。
  Layer 2（端到端）：走完整 SpacetimePlanner.plan，量走廊体积+成功率 —— 证转化为成功率。

不改任何 C++；只用 numpy + matplotlib。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_jobs_arg, parallel_map, setup_logger  # noqa: E402

log = setup_logger("ablation_relative_frame")


def load_pycortado():
    """定位并导入编译好的 pycortado 扩展（沿用 scripts/ 下既有逻辑）。"""
    repo = Path(__file__).resolve().parents[1]
    candidates = [
        os.environ.get("CORTADO_PYTHON_MODULE_DIR", ""),
        str(repo / "build" / "bindings" / "python"),
        str(Path("/tmp/cortado-build") / "bindings" / "python"),
    ]
    for cand in reversed(candidates):
        if cand and Path(cand).exists():
            sys.path.insert(0, cand)
    import pycortado as cortado

    return cortado


c = load_pycortado()

# --- 全局场景常量（高速三车道，参数贴 README highway demo） -------------------
CRUISE_SPEED = 20.0           # 自车巡航速度 m/s（也是相对系 v_ref 的上限）
# 时间分配速度上限。必须 > 巡航速度并留裕度：门的时间窗因 prism 时间区间首尾
# 相接而塌缩成单点 → 通过时间被锁成等差，而绝对位移含 ego 前进(cruise·dt)+变道
# 横向分量，合速度略超巡航。max_speed 卡在巡航(默认 20)会把相对系也误判 INFEASIBLE，
# 给裕度后相对系 SUCCESS / 绝对系仍因走廊断裂失败 —— 这才是干净的 C1 对照。
MAX_SPEED = CRUISE_SPEED * 1.75
HORIZON = 7.0                 # 规划时域 s
SLICE_DT = 0.25               # 时间切片步长 s
LANE_YS = (0.0, 4.0, 8.0)     # 车道中心横坐标
ROAD_X = (-20.0, 240.0)       # 规划域纵向范围 m
ROAD_Y = (-2.0, 10.0)         # 规划域横向范围 m
OBSTACLE_INFLATION = (1.0, 0.5)   # 障碍膨胀半长(纵,横) m


@dataclass
class Scenario:
    """一个高速场景：自车起点 + 目标车道 + 若干常速障碍。

    obstacle_speed 是参数化的自变量（扫相对速度时用）；障碍按各自 (dx, dy_lane)
    相对自车起点布置，speed 统一缩放，从而保持几何布局、只变相对速度。
    """

    name: str
    ego_start: tuple[float, float]
    target_lane: float
    # 每个障碍: (相对自车的纵向偏移 dx, 车道 y, 相对障碍速度系数 k)；
    # 实际障碍速度 = k * obstacle_speed，方向沿 +x（同向车流）。
    obstacles_spec: list[tuple[float, float, float]] = field(default_factory=list)
    obstacle_speed: float = 10.0


def make_obstacle(c_mod, ego_x, dx, lane_y, vx):
    o = c_mod.StDynamicObstacle()
    o.position = np.array([ego_x + dx, lane_y], dtype=float)
    o.velocity = np.array([vx, 0.0], dtype=float)
    o.size = np.array([5.0, 2.0], dtype=float)
    return o


def build_obstacles(scn: Scenario):
    ex = scn.ego_start[0]
    return [
        make_obstacle(c, ex, dx, lane_y, k * scn.obstacle_speed)
        for (dx, lane_y, k) in scn.obstacles_spec
    ]


def default_scenarios() -> list[Scenario]:
    """三个代表性高速场景（复用 overtake / 跟车 / 并道 的布局直觉）。"""
    return [
        Scenario(
            name="overtake_slow_lead",
            ego_start=(0.0, LANE_YS[0]),
            target_lane=LANE_YS[1],
            # 前方慢车挡道(k=0.4)，旁车道一辆车(k=0.9)让出空隙
            obstacles_spec=[(30.0, LANE_YS[0], 0.4), (55.0, LANE_YS[1], 0.9)],
        ),
        Scenario(
            name="dense_follow",
            ego_start=(0.0, LANE_YS[1]),
            target_lane=LANE_YS[1],
            obstacles_spec=[(35.0, LANE_YS[1], 0.6), (70.0, LANE_YS[1], 0.7)],
        ),
        Scenario(
            name="merge_gap",
            ego_start=(0.0, LANE_YS[0]),
            target_lane=LANE_YS[1],
            obstacles_spec=[
                (25.0, LANE_YS[1], 0.85),   # 旁道前车
                (-5.0, LANE_YS[1], 0.85),   # 旁道后车，须钻其间空隙
                (40.0, LANE_YS[0], 0.3),    # 本道慢车
            ],
        ),
    ]


def domain_polygon():
    return c.Polygon.box(
        np.array([ROAD_X[0], ROAD_Y[0]]), np.array([ROAD_X[1], ROAD_Y[1]])
    )


# ============================================================================
# Layer 1：纯几何膨胀。绕过 planner / seed 解析 / 图搜索，唯一变量 = 是否减
# v_ref·t。对每个时间切片量膨胀出的凸截面面积，最干净地证 Prop 1。
# ============================================================================
def obstacle_box_at(o, t):
    """障碍在绝对系 t 时刻的 (膨胀后) AABB footprint。"""
    center = np.asarray(o.position) + np.asarray(o.velocity) * t
    half = 0.5 * np.asarray(o.size) + np.asarray(OBSTACLE_INFLATION)
    return c.Polygon.box(center - half, center + half)


def ego_pred_at(ego_start, target_lane, t):
    """自车巡航预测点（绝对系）：纵向匀速，横向朝目标车道线性过渡(2.5s)。"""
    x = ego_start[0] + CRUISE_SPEED * t
    trans = min(1.0, t / 2.5)
    y = ego_start[1] + (target_lane - ego_start[1]) * trans
    return np.array([x, y], dtype=float)


def geometric_section_areas(scn: Scenario, v_ref: float):
    """[反面教训，保留备查，不再用作主指标] 逐切片膨胀截面面积。

    曾误用作 Prop 1 指标，实测对 v_ref 完全平移不变：伽利略平移对 seed 和障碍施加
    同样平移，单个固定切片内二者相对几何不变 → 截面面积恒等。结论：相对系的好处
    不在「单切片截面大小」，而在「跨切片」连通性（见 corridor_connectivity）。
    """
    obstacles = build_obstacles(scn)
    domain = domain_polygon()
    origin = np.array(scn.ego_start, dtype=float)
    tf = c.RelativeTransform(origin, np.array([v_ref, 0.0]), 0.0)
    times = np.arange(0.0, HORIZON + 1e-9, SLICE_DT)
    areas = []
    for t in times:
        rel_obs = [tf.footprint_to_relative(obstacle_box_at(o, t), t) for o in obstacles]
        rel_domain = tf.footprint_to_relative(domain, t)
        seed = tf.to_relative(ego_pred_at(scn.ego_start, scn.target_lane, t), t)
        caster = c.RayCaster(rel_obs, c.RayCasterOptions())
        res = caster.inflate_convex_region(seed, rel_domain, c.InflationOptions())
        ok = res.status in (c.SolveStatus.SUCCESS, c.SolveStatus.MAX_ITERATIONS)
        areas.append(res.region.area() if ok else 0.0)
    return np.array(areas)


def corridor_connectivity(scn: Scenario, v_ref: float):
    """Layer1 主指标：相邻切片凸集的重叠面积链 + 断裂数。

    这才是 Prop 1 的正确度量——伽利略平移对单切片截面是平移不变的（看不出差异），
    它真正改变的是「跨切片」几何：绝对系里障碍跨切片移动 → 相邻凸集错位 → 重叠塌缩
    甚至断裂（图连不通）；相对系里障碍近静止 → prism 直立 → 处处重叠。
    返回 (相邻重叠均值, 相邻重叠最小值, 断裂切片数, 相邻对总数)。
    """
    obstacles = build_obstacles(scn)
    domain = domain_polygon()
    origin = np.array(scn.ego_start, dtype=float)
    tf = c.RelativeTransform(origin, np.array([v_ref, 0.0]), 0.0)
    times = np.arange(0.0, HORIZON + 1e-9, SLICE_DT)

    regions = []
    for t in times:
        rel_obs = [tf.footprint_to_relative(obstacle_box_at(o, t), t) for o in obstacles]
        rel_domain = tf.footprint_to_relative(domain, t)
        seed = tf.to_relative(ego_pred_at(scn.ego_start, scn.target_lane, t), t)
        caster = c.RayCaster(rel_obs, c.RayCasterOptions())
        res = caster.inflate_convex_region(seed, rel_domain, c.InflationOptions())
        ok = res.status in (c.SolveStatus.SUCCESS, c.SolveStatus.MAX_ITERATIONS)
        regions.append(res.region if ok else None)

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
    return overlaps.mean(), overlaps.min(), broken, len(overlaps)


# ============================================================================
# Layer 2：端到端。走完整 SpacetimePlanner.plan，量走廊体积 + 规划成功率。
# 贴真实管线（含 seed 解析与图搜索），证畸变消除转化为成功率。
# ============================================================================
def cold_start_ego(scn: Scenario):
    o = c.EgoPredictionOptions()
    o.start_position = np.array(scn.ego_start, dtype=float)
    o.travel_direction = np.array([1.0, 0.0])
    o.initial_speed = CRUISE_SPEED
    o.t0 = 0.0
    o.horizon = HORIZON
    o.dt = SLICE_DT
    o.command.target_lateral = float(scn.target_lane)
    o.command.lateral_transition_time = 2.5
    return c.predict_ego_kinematic(o)


def plan_endtoend(scn: Scenario, v_ref: float):
    opts = c.SpacetimePlannerOptions()
    opts.corridor.horizon = HORIZON
    opts.corridor.slice_dt = SLICE_DT
    opts.corridor.t0 = 0.0
    opts.corridor.reference_velocity = np.array([v_ref, 0.0])
    opts.corridor.obstacle_inflation = np.array(OBSTACLE_INFLATION)
    opts.forward_direction = np.array([1.0, 0.0])
    opts.retiming_iterations = 2
    opts.time_allocation.max_speed = MAX_SPEED
    opts.time_allocation.reference_speed = CRUISE_SPEED

    planner = c.SpacetimePlanner(opts)
    ego = cold_start_ego(scn)
    obstacles = build_obstacles(scn)
    return planner.plan(ego, obstacles, domain_polygon())


def corridor_volume(result):
    """走廊时空体积 = Σ 截面面积 × 时间跨度。规划失败计 0。"""
    if result.status not in (c.SolveStatus.SUCCESS, c.SolveStatus.MAX_ITERATIONS):
        return 0.0
    vol = 0.0
    for r in result.corridor.regions:
        dur = max(r.t_max - r.t_min, 1e-6)
        vol += r.spatial.area() * dur
    return vol


def plan_success(result):
    return 1.0 if result.status == c.SolveStatus.SUCCESS else 0.0


# ============================================================================
# 实验矩阵
# ============================================================================
def sweep_vref(scenarios, n=11, jobs=None):
    """E1+E3：固定场景，扫 v_ref ∈ [0, CRUISE]。并行单元 = (场景, v_ref) 单元格。
    返回行: (v_ref, 平均断裂切片数, 平均相邻重叠, 平均走廊体积, 成功率)。"""
    vrefs = np.linspace(0.0, CRUISE_SPEED, n)
    cells = [(si, float(v)) for v in vrefs for si in range(len(scenarios))]
    payload = [(scenarios[si], v) for (si, v) in cells]
    results = parallel_map(_vref_cell, payload, jobs=jobs,
                           desc="E1+E3 扫 v_ref", log=log)

    # 按 v_ref 聚合各场景。
    rows = []
    for vi, v in enumerate(vrefs):
        broken, ov, vol, succ = [], [], [], []
        for ci, (si, cv) in enumerate(cells):
            if abs(cv - v) > 1e-12 or results[ci] is None:
                continue
            brk, mean_ov, cvol, csucc = results[ci]
            broken.append(brk); ov.append(mean_ov)
            vol.append(cvol); succ.append(csucc)
        rows.append((float(v), np.mean(broken), np.mean(ov),
                     np.mean(vol), np.mean(succ)))
    return rows


def sweep_relspeed(scenarios, speeds=None, jobs=None):
    """E2+E4：固定 v_ref∈{0(绝对系), CRUISE(相对系)}，扫障碍速度。并行单元 = (场景, 速度)。
    返回行: (obstacle_speed, abs_broken, rel_broken, abs_succ, rel_succ)。"""
    if speeds is None:
        speeds = np.linspace(0.0, CRUISE_SPEED, 9)
    cells = [(float(sp), bi) for sp in speeds for bi in range(len(scenarios))]
    payload = []
    for sp, bi in cells:
        base = scenarios[bi]
        scn = Scenario(base.name, base.ego_start, base.target_lane,
                       list(base.obstacles_spec), obstacle_speed=sp)
        payload.append(scn)
    results = parallel_map(_relspeed_cell, payload, jobs=jobs,
                           desc="E2+E4 扫障碍速度", log=log)

    rows = []
    for sp in speeds:
        abs_brk, rel_brk, abs_succ, rel_succ = [], [], [], []
        for ci, (csp, bi) in enumerate(cells):
            if abs(csp - sp) > 1e-12 or results[ci] is None:
                continue
            ab, rb, asu, rsu = results[ci]
            abs_brk.append(ab); rel_brk.append(rb)
            abs_succ.append(asu); rel_succ.append(rsu)
        rows.append((float(sp), np.mean(abs_brk), np.mean(rel_brk),
                     np.mean(abs_succ), np.mean(rel_succ)))
    return rows


# ---- 并行 worker（模块级、入参/返回可 pickle；在子进程内就地构造 pycortado 对象）----
def _vref_cell(args):
    """单元格 (Scenario, v_ref) → (断裂切片数, 平均重叠, 走廊体积, 成功率)。"""
    scn, v = args
    _, mean_ov, brk, _ = corridor_connectivity(scn, v)   # Layer 1
    res = plan_endtoend(scn, v)                          # Layer 2
    return brk, mean_ov, corridor_volume(res), plan_success(res)


def _relspeed_cell(scn):
    """单元格 Scenario(已设 obstacle_speed) → (abs_brk, rel_brk, abs_succ, rel_succ)。"""
    abs_brk = corridor_connectivity(scn, 0.0)[2]
    rel_brk = corridor_connectivity(scn, CRUISE_SPEED)[2]
    abs_succ = plan_success(plan_endtoend(scn, 0.0))
    rel_succ = plan_success(plan_endtoend(scn, CRUISE_SPEED))
    return abs_brk, rel_brk, abs_succ, rel_succ



# ============================================================================
# 输出：CSV + 图
# ============================================================================
def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def make_plots(outdir, vref_rows, rel_rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib 不可用，跳过画图（CSV 已生成）")
        return

    vr = np.array(vref_rows)
    rs = np.array(rel_rows)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    # 英文标签：matplotlib 默认字体无中文字形，避免缺字警告。
    ax[0, 0].plot(vr[:, 0], vr[:, 1], "o-", color="tab:red")
    ax[0, 0].set(title="E1  Broken slices vs v_ref (Layer1)",
                 xlabel="v_ref (m/s)", ylabel="avg broken slices")
    ax[0, 1].plot(vr[:, 0], vr[:, 4], "s-", color="tab:green")
    ax[0, 1].set(title="E3  Planning success vs v_ref (Layer2)",
                 xlabel="v_ref (m/s)", ylabel="success rate", ylim=(-0.05, 1.05))
    ax[1, 0].plot(rs[:, 0], rs[:, 1], "o-", label="absolute (v_ref=0)")
    ax[1, 0].plot(rs[:, 0], rs[:, 2], "o-", label="relative (v_ref=cruise)")
    ax[1, 0].set(title="E2  Broken slices vs obstacle speed",
                 xlabel="obstacle speed (m/s)", ylabel="avg broken slices")
    ax[1, 0].legend()
    ax[1, 1].plot(rs[:, 0], rs[:, 3], "s-", label="absolute (v_ref=0)")
    ax[1, 1].plot(rs[:, 0], rs[:, 4], "s-", label="relative (v_ref=cruise)")
    ax[1, 1].set(title="E4  Success vs obstacle speed (KEY FIGURE)",
                 xlabel="obstacle speed (m/s)", ylabel="success rate", ylim=(-0.05, 1.05))
    ax[1, 1].legend()

    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    p = outdir / "ablation_relative_frame.png"
    fig.savefig(p, dpi=130)
    log.success(f"图已保存: {p}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_jobs_arg(parser)
    args = parser.parse_args()

    # benchmark 产物统一归档到顶层 benchmark/（结果图纳入版本控制，作为论文资产）。
    outdir = Path(__file__).resolve().parents[1] / "benchmark" / "relative_frame_synthetic"
    scenarios = default_scenarios()
    log.info(f"场景数: {len(scenarios)}  |  v_ref 上限(巡航): {CRUISE_SPEED} m/s")

    log.info("跑 E1+E3: 扫 v_ref ...")
    vref_rows = sweep_vref(scenarios, jobs=args.jobs)
    log.info("跑 E2+E4: 扫障碍速度 (绝对系 vs 相对系) ...")
    rel_rows = sweep_relspeed(scenarios, jobs=args.jobs)

    write_csv(outdir / "sweep_vref.csv",
              ["v_ref", "broken_slices", "mean_overlap", "corridor_volume",
               "success_rate"], vref_rows)
    write_csv(outdir / "sweep_relspeed.csv",
              ["obstacle_speed", "abs_broken", "rel_broken", "abs_success",
               "rel_success"], rel_rows)
    make_plots(outdir, vref_rows, rel_rows)

    log.info("=== 关键数字 ===")
    log.info(f"v_ref=0   断裂切片={vref_rows[0][1]:.1f}  成功率={vref_rows[0][4]:.2f}")
    log.info(f"v_ref=max 断裂切片={vref_rows[-1][1]:.1f}  成功率={vref_rows[-1][4]:.2f}")
    hi = rel_rows[-1]
    log.info(f"高障碍速度({hi[0]:.0f}m/s): 绝对系断裂={hi[1]:.1f} 成功率={hi[3]:.2f}"
             f"  |  相对系断裂={hi[2]:.1f} 成功率={hi[4]:.2f}")
    if vref_rows[-1][1] < vref_rows[0][1] - 1e-6 and vref_rows[-1][4] > vref_rows[0][4]:
        log.success(">> C1 成立: v_ref↑ → 走廊断裂↓ 且 成功率↑ (相对系消畸变、保连通)")
    else:
        log.warning(">> 注意: 未见 v_ref↑→断裂↓→成功率↑ 的单调趋势，需复查场景/参数")


if __name__ == "__main__":
    main()
