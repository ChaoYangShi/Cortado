#!/usr/bin/env python3
"""ST-GCS 路口车道汇入博弈走廊的绝对坐标系 3D 可视化（Drake Meshcat 后端）。

场景：自车在汇入匝道（低车道）上，上层行为规划下达拓扑指令"汇入主路"。
主路上有一前一后两辆车形成一个随时间前移的间隙，自车必须在这个间隙里完成
汇入。算法层无条件实现"汇入"指令——温启动 seed 朝主路车道横向过渡——而
"加速抢在后车前汇入 vs 减速让过后车再汇入"的时机博弈，由下游 ST-GCS 的柔性
时间配给自然涌现（算法架构.md §3），脚本不含任何"何时汇入"的 if-else。

复用超车脚本里与场景无关的渲染/几何辅助函数；几何常量与渲染为汇入场景重写。

运行（必须用带 pydrake 的 venv 解释器）：

    .venv-drake/bin/python scripts/visualize_st_gcs_merge.py --hold 600

然后浏览器打开脚本打印的 meshcat web_url。
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup_logger  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

log = setup_logger("visualize_st_gcs_merge")

_REPO = Path(__file__).resolve().parents[1]


def _load_overtake_module():
    """以模块形式加载超车脚本，复用其路径引导与场景无关的辅助函数。"""
    path = Path(__file__).with_name("visualize_st_gcs_overtake.py")
    spec = importlib.util.spec_from_file_location("st_overtake_viz", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # 触发 _bootstrap_paths + pydrake/pycortado 导入
    return mod


_ov = _load_overtake_module()
c = _ov.c
Rgba = _ov.Rgba
RigidTransform = _ov.RigidTransform


# ---- 车道汇入场景几何 ----
MERGE_LANE_Y = 1.4   # 汇入匝道（自车起始）
MAIN_LANE_Y = 3.6    # 主路直行车道
ROAD_X_MIN, ROAD_X_MAX = 0.0, 36.0
ROAD_Y_MIN, ROAD_Y_MAX = 0.30, 5.20

EGO_START = np.array([5.0, MERGE_LANE_Y])
MAIN_SPEED = 3.0       # 主路参考车速（相对系基准，使障碍柱近乎直立）
MERGE_SPEED = 3.0      # 自车温启动纵向速度
PREDICTION_HORIZON = 7.0

# 颜色沿用超车脚本的语义
COL_SELECTED = Rgba(0.16, 0.45, 0.92, 0.30)
COL_UNSELECTED = Rgba(0.55, 0.57, 0.60, 0.10)
COL_OBSTACLE = Rgba(0.85, 0.27, 0.24, 0.45)
COL_SKELETON = Rgba(0.10, 0.10, 0.12, 1.0)
COL_REFERENCE = Rgba(0.10, 0.70, 0.40, 1.0)
COL_LANE = Rgba(0.30, 0.30, 0.30, 1.0)
COL_RAMP = Rgba(0.55, 0.40, 0.10, 1.0)   # 匝道边界线（暖色）


# ---------------------------------------------------------------------------
# 场景 + 规划
# ---------------------------------------------------------------------------
def cold_start_ego(start_position, t0=0.0):
    """冷启动：朝上层指令目标车道（主路）的运动学前向积分。"""
    o = c.EgoPredictionOptions()
    o.start_position = np.asarray(start_position, dtype=float)
    o.travel_direction = np.array([1.0, 0.0])
    o.initial_speed = MERGE_SPEED
    o.t0 = t0
    o.horizon = PREDICTION_HORIZON
    o.dt = 0.25
    o.command.target_lateral = MAIN_LANE_Y      # 上层决策：汇入主路
    o.command.lateral_transition_time = 2.5
    return c.predict_ego_kinematic(o)


def warm_start_ego(prev_result, t0, anchor):
    """滚动热启动：复用上一帧最优轨迹；无效时降级冷启动。"""
    if prev_result is not None and str(prev_result.status) == "SolveStatus.SUCCESS":
        ws = c.warm_start_from_trajectory(
            prev_result.reference, t0, PREDICTION_HORIZON, 0.25
        )
        if ws.is_valid():
            return ws
    return cold_start_ego(anchor, t0)


def build_scene():
    """汇入博弈：主路一前一后两车夹出一个间隙，自车从匝道汇入该间隙。"""
    obstacles = [
        # 主路前车（较慢，自车汇入它后方）
        _ov._make_obstacle("main_lead", [14.0, MAIN_LANE_Y], [2.7, 0.0], [1.4, 0.8]),
        # 主路后车（较快，从后方逼近，间隙随时间收窄 —— 构成"抢/让"博弈压力）
        _ov._make_obstacle("main_trail", [-3.0, MAIN_LANE_Y], [3.4, 0.0], [1.4, 0.8]),
    ]
    ego = cold_start_ego(EGO_START, t0=0.0)
    domain = c.Polygon.box(
        np.array([ROAD_X_MIN, ROAD_Y_MIN]), np.array([ROAD_X_MAX, ROAD_Y_MAX])
    )
    return ego, obstacles, domain


def advance_obstacles(obstacles, dt):
    """障碍物按各自速度推进 dt，用于滚动重规划的下一帧感知输入。"""
    moved = []
    for o in obstacles:
        m = c.StDynamicObstacle()
        m.position = np.asarray(o.position) + np.asarray(o.velocity) * dt
        m.velocity = np.asarray(o.velocity)
        m.size = np.asarray(o.size)
        moved.append(m)
    return moved


def plan(ego, obstacles, domain, t0=0.0):
    opts = c.SpacetimePlannerOptions()
    opts.corridor.horizon = PREDICTION_HORIZON
    opts.corridor.slice_dt = 0.5
    opts.corridor.t0 = t0
    opts.corridor.reference_velocity = np.array([MAIN_SPEED, 0.0])
    opts.corridor.obstacle_inflation = np.array([0.20, 0.12])
    opts.forward_direction = np.array([1.0, 0.0])
    opts.retiming_iterations = 2
    planner = c.SpacetimePlanner(opts)
    return planner.plan(ego, obstacles, domain)


# ---------------------------------------------------------------------------
# Meshcat 渲染（汇入场景）
# ---------------------------------------------------------------------------
def render(meshcat, result, obstacles, time_scale, n_obstacle_slices=6, top=False):
    meshcat.Delete()
    transform = result.transform
    regions = result.corridor.regions
    selected = set(int(i) for i in result.path_nodes)

    # 1. 走廊柱体
    for idx, region in enumerate(regions):
        verts3 = np.asarray(region.spatial.vertices, dtype=float)
        if len(verts3) < 3:
            continue
        v, f = _ov._prism_mesh(verts3, region.t_min, region.t_max,
                               transform, time_scale)
        color = COL_SELECTED if idx in selected else COL_UNSELECTED
        meshcat.SetTriangleMesh(f"/corridor/region_{idx}", v, f, color)

    # 2. GCS 骨架
    skel = []
    for idx in result.path_nodes:
        region = regions[int(idx)]
        rep = np.asarray(region.representative(), dtype=float)
        skel.append(_ov._abs_point3(transform, rep[:2], float(rep[2]), time_scale))
    if len(skel) >= 2:
        meshcat.SetLine("/corridor/skeleton", np.asarray(skel).T, 2.0, COL_SKELETON)

    # 3. 参考轨迹
    pts = np.asarray(result.reference.points, dtype=float)
    tms = np.asarray(result.reference.time, dtype=float)
    if len(pts) >= 2:
        ref3 = np.column_stack([pts, tms * time_scale])
        meshcat.SetLine("/corridor/reference", ref3.T, 4.0, COL_REFERENCE)

    # 4. 障碍物预测斜柱（前车/后车随时间夹出的间隙）
    slices = np.linspace(0.0, PREDICTION_HORIZON, n_obstacle_slices + 1)
    for oi, obstacle in enumerate(obstacles):
        for si in range(n_obstacle_slices):
            v, f = _ov._obstacle_prism(obstacle, float(slices[si]),
                                       float(slices[si + 1]), time_scale)
            meshcat.SetTriangleMesh(f"/obstacles/obs_{oi}/slice_{si}", v, f,
                                    COL_OBSTACLE)

    # 5. 地面车道线：主路（灰）+ 汇入匝道（暖色）。
    main = np.array([[ROAD_X_MIN, MAIN_LANE_Y, 0.0], [ROAD_X_MAX, MAIN_LANE_Y, 0.0]])
    meshcat.SetLine("/ground/main_lane", main.T, 1.5, COL_LANE)
    ramp = np.array([[ROAD_X_MIN, MERGE_LANE_Y, 0.0], [ROAD_X_MAX, MERGE_LANE_Y, 0.0]])
    meshcat.SetLine("/ground/merge_lane", ramp.T, 1.5, COL_RAMP)

    # 6. 起点 / 终点标记。
    _ov._set_marker(meshcat, "/ground/start",
                    np.array([EGO_START[0], EGO_START[1], 0.0]),
                    0.18, Rgba(0.05, 0.05, 0.05, 1.0))
    if len(pts) >= 1:
        goal = np.array([pts[-1, 0], pts[-1, 1], 0.0])
        _ov._set_marker(meshcat, "/ground/goal", goal, 0.18, COL_REFERENCE)

    _setup_camera(meshcat, top=top)


def _setup_camera(meshcat, top=False):
    if top:
        meshcat.Set2dRenderMode(RigidTransform(), xmin=ROAD_X_MIN, xmax=ROAD_X_MAX,
                                ymin=ROAD_Y_MIN, ymax=ROAD_Y_MAX)
    else:
        meshcat.SetCameraPose(
            camera_in_world=np.array([-6.0, -18.0, 26.0]),
            target_in_world=np.array([16.0, 2.5, 7.0]),
        )


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def _parse_args():
    p = argparse.ArgumentParser(
        description="ST-GCS lane-merge game corridor 3D viz (Drake Meshcat)")
    p.add_argument("--time-scale", type=float, default=2.0,
                   help="秒 -> z 高度的缩放因子（默认 2.0）")
    p.add_argument("--obstacle-slices", type=int, default=6,
                   help="障碍物预测斜柱的时间切片数")
    p.add_argument("--animate", action="store_true", help="录制沿参考轨迹的时间动画")
    p.add_argument("--top", action="store_true", help="使用俯视 2D 渲染模式")
    p.add_argument("--frames", type=int, default=1,
                   help="滚动重规划帧数（>1 时启用滚动热启动；默认 1）")
    p.add_argument("--replan-dt", type=float, default=0.5,
                   help="滚动重规划帧间隔（秒，默认 0.5）")
    p.add_argument("--hold", type=float, default=600.0,
                   help="渲染后保持 Meshcat 服务器存活的秒数（0 表示不等待）")
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    ego, obstacles, domain = build_scene()
    result = plan(ego, obstacles, domain, t0=0.0)
    prev = result
    for k in tqdm(range(1, max(1, args.frames)), desc="滚动重规划",
                  dynamic_ncols=True):
        t0 = k * args.replan_dt
        obstacles = advance_obstacles(obstacles, args.replan_dt)
        anchor = np.asarray(prev.reference.points[0]) if prev is not None else EGO_START
        ego = warm_start_ego(prev, t0, anchor)
        result = plan(ego, obstacles, domain, t0=t0)
        warm = prev is not None and str(prev.status) == "SolveStatus.SUCCESS"
        log.info(f"frame {k}: t0={t0:.2f}  {'热启动' if warm else '冷启动'}  "
                 f"status={result.status}  regions={len(result.corridor.regions)}")
        prev = result

    log.info(f"plan status      : {result.status}")
    log.info(f"corridor regions : {len(result.corridor.regions)}")
    log.info(f"selected path    : {list(int(i) for i in result.path_nodes)}")
    log.info(f"reference points : {len(result.reference.points)}")
    if str(result.status) != "SolveStatus.SUCCESS":
        log.error("规划未成功，无法可视化走廊。")
        return 1

    meshcat = _ov.Meshcat()
    render(meshcat, result, obstacles, args.time_scale,
           n_obstacle_slices=args.obstacle_slices, top=args.top)
    if args.animate:
        _ov.animate(meshcat, result, args.time_scale)

    log.success(f"Meshcat ready  ->  {meshcat.web_url()}")
    log.info("（绝对系：x/y 为地面，竖直 z 轴为时间 t*scale；蓝柱=选中走廊，"
             "绿线=汇入参考轨迹，红柱=主路前/后车预测，暖线=汇入匝道）")

    if args.hold > 0:
        log.info(f"保持服务器存活 {args.hold:.0f}s（Ctrl-C 提前退出）...")
        try:
            time.sleep(args.hold)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

