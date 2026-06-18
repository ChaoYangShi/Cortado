#!/usr/bin/env python3
"""ST-GCS 超车变道走廊的绝对坐标系 3D 可视化（Drake Meshcat 后端）。

把 cortado::st::SpacetimePlanner 规划出的时空走廊画进浏览器 Meshcat：以
(x, y, t) 为三维空间，时间作为竖直 z 轴。走廊节点是相对系里的“直立柱体”，
经伽利略逆变换 to_absolute 还原到大地系后会沿时间轴自然斜伸 —— 超车-返回
行为直接表现为走廊管道随时间向前推进并向旁车道偏移再压回。

运行（必须用带 pydrake 的 venv 解释器，且不能让 repo 根目录遮蔽 pydrake 内部的
drake LCM 模块，脚本头部已做处理）：

    .venv-drake/bin/python scripts/visualize_st_gcs_overtake.py --hold 600

然后浏览器打开脚本打印的 meshcat web_url。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]


def _bootstrap_paths() -> None:
    """剔除 repo 根，避免本地 drake/ 源码目录遮蔽 pydrake 内部的 drake 模块；
    再用绝对路径挂上编译好的 pycortado 扩展。"""
    shadow = {"", str(_REPO), os.getcwd()}
    sys.path[:] = [p for p in sys.path if p not in shadow]
    candidates = [
        os.environ.get("CORTADO_PYTHON_MODULE_DIR", ""),
        str(_REPO / "build" / "bindings" / "python"),
        str(Path("/tmp/cortado-build") / "bindings" / "python"),
    ]
    # 倒序插入：列表靠前的候选最终位于 sys.path[0]（优先级最高），避免被
    # /tmp 下的陈旧 build 遮蔽。
    for cand in reversed(candidates):
        if cand and Path(cand).exists():
            sys.path.insert(0, cand)


_bootstrap_paths()

import pycortado as c  # noqa: E402
from pydrake.geometry import Meshcat, Rgba  # noqa: E402
from pydrake.math import RigidTransform, RotationMatrix  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup_logger  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

log = setup_logger("visualize_st_gcs_overtake")


# ---- 超车-返回场景几何（与 visualize_dynamic_overtake_return.py 对齐）----
LANE_LOW_Y = 1.8
LANE_HIGH_Y = 5.4
LANE_CENTER_Y = 3.6
ROAD_X_MIN, ROAD_X_MAX = 0.0, 30.0
ROAD_Y_MIN, ROAD_Y_MAX = 0.35, 6.85

EGO_START = np.array([1.0, LANE_LOW_Y])
CRUISE_SPEED = 2.4
PREDICTION_HORIZON = 7.0

# 颜色（RGBA，分量 0..1）
COL_SELECTED = Rgba(0.16, 0.45, 0.92, 0.30)   # 选中走廊柱体（蓝，半透明）
COL_UNSELECTED = Rgba(0.55, 0.57, 0.60, 0.10)  # 未选中柱体（淡灰）
COL_OBSTACLE = Rgba(0.85, 0.27, 0.24, 0.45)    # 障碍物预测斜柱（红）
COL_SKELETON = Rgba(0.10, 0.10, 0.12, 1.0)     # GCS 骨架线
COL_REFERENCE = Rgba(0.10, 0.70, 0.40, 1.0)    # 参考轨迹线（绿）
COL_LANE = Rgba(0.30, 0.30, 0.30, 1.0)         # 地面车道参考线
COL_EGO = Rgba(0.05, 0.05, 0.05, 1.0)          # 自车 marker


# ---------------------------------------------------------------------------
# 场景 + 规划
# ---------------------------------------------------------------------------
def _make_obstacle(name, position, velocity, size):
    o = c.StDynamicObstacle()
    o.position = np.asarray(position, dtype=float)
    o.velocity = np.asarray(velocity, dtype=float)
    o.size = np.asarray(size, dtype=float)
    return o


def build_scene():
    """构造超车-返回场景：自车低车道，前方慢车挡道，旁车道有车让出空间。"""
    obstacles = [
        _make_obstacle("slow_lead", [6.2, LANE_LOW_Y], [0.45, 0.0], [1.35, 0.75]),
        _make_obstacle("passing_car", [11.2, LANE_HIGH_Y], [0.95, 0.0], [1.35, 0.75]),
    ]

    # 首帧冷启动：上层行为规划已下达拓扑指令"向高车道变道超车"。算法层无
    # 条件实现该指令——纵向匀速前向积分，横向朝目标车道平滑过渡。seed 因此
    # 偏向高车道、落在"超车"同伦类，走廊随之建在超车通道里；"减速等待 vs
    # 加速直接变道"的时机由下游 GCS 柔性时间配给自然涌现。
    ego = cold_start_ego(EGO_START, t0=0.0)

    domain = c.Polygon.box(
        np.array([ROAD_X_MIN, ROAD_Y_MIN]), np.array([ROAD_X_MAX, ROAD_Y_MAX])
    )
    return ego, obstacles, domain


def advance_obstacles(obstacles, dt):
    """把障碍物按各自速度推进 dt，用于滚动重规划的下一帧感知输入。"""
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
    opts.corridor.reference_velocity = np.array([CRUISE_SPEED, 0.0])
    opts.corridor.obstacle_inflation = np.array([0.15, 0.10])
    opts.forward_direction = np.array([1.0, 0.0])
    opts.retiming_iterations = 2

    planner = c.SpacetimePlanner(opts)
    return planner.plan(ego, obstacles, domain)


def cold_start_ego(start_position, t0=0.0):
    """冷启动：朝上层指令目标车道(高车道)的运动学前向积分。"""
    o = c.EgoPredictionOptions()
    o.start_position = np.asarray(start_position, dtype=float)
    o.travel_direction = np.array([1.0, 0.0])
    o.initial_speed = CRUISE_SPEED
    o.t0 = t0
    o.horizon = PREDICTION_HORIZON
    o.dt = 0.25
    o.command.target_lateral = LANE_HIGH_Y
    o.command.lateral_transition_time = 2.5
    return c.predict_ego_kinematic(o)


def warm_start_ego(prev_result, t0, start_position):
    """滚动热启动：复用上一帧最优轨迹；过短或无效时降级冷启动。"""
    if prev_result is not None and str(prev_result.status) == "SolveStatus.SUCCESS":
        ws = c.warm_start_from_trajectory(
            prev_result.reference, t0, PREDICTION_HORIZON, 0.25
        )
        if ws.is_valid():
            return ws
    return cold_start_ego(start_position, t0)


# ---------------------------------------------------------------------------
# 几何映射：相对系多边形 + 时间区间 -> 绝对系斜棱柱 (3xN 顶点, 3xM 三角面)
# ---------------------------------------------------------------------------
def _prism_mesh(rel_vertices, t_min, t_max, transform, time_scale):
    """把相对系凸多边形在 [t_min, t_max] 两层经 to_absolute 抬升为斜棱柱。

    返回 (vertices 3xN, faces 3xM)。底/顶面各 fan 出 N-2 个三角形，侧面 N
    个四边形拆成 2N 个三角形。柱体本身是凸的，三角化平凡，无需 qhull。"""
    n = len(rel_vertices)
    bottom = np.empty((n, 3))
    top = np.empty((n, 3))
    for i, v in enumerate(rel_vertices):
        v = np.asarray(v, dtype=float)
        ab = np.asarray(transform.to_absolute(v, t_min), dtype=float)
        at = np.asarray(transform.to_absolute(v, t_max), dtype=float)
        bottom[i] = (ab[0], ab[1], t_min * time_scale)
        top[i] = (at[0], at[1], t_max * time_scale)

    verts = np.vstack([bottom, top])  # 下层 0..n-1, 上层 n..2n-1

    faces = []
    for i in range(1, n - 1):  # 底面 fan
        faces.append((0, i, i + 1))
    for i in range(1, n - 1):  # 顶面 fan
        faces.append((n, n + i + 1, n + i))
    for i in range(n):  # 侧面四边形 -> 两三角
        j = (i + 1) % n
        faces.append((i, j, n + j))
        faces.append((i, n + j, n + i))

    return verts.T, np.asarray(faces, dtype=np.int32).T


def _abs_point3(transform, rel_xy, t, time_scale):
    """相对系点在时刻 t 的绝对系 3D 坐标 (x, y, t*scale)。"""
    a = np.asarray(transform.to_absolute(np.asarray(rel_xy, dtype=float), t), dtype=float)
    return np.array([a[0], a[1], t * time_scale])


def _obstacle_prism(obstacle, t_min, t_max, time_scale):
    """障碍物足迹（绝对系 AABB）在 [t_min, t_max] 抬升为斜棱柱。
    障碍物 footprint_at 已在绝对系，无需 transform。"""
    fb = obstacle.footprint_at(t_min, 0.0, np.zeros(2))
    ft = obstacle.footprint_at(t_max, 0.0, np.zeros(2))
    vb = np.asarray(fb.vertices, dtype=float)
    vt = np.asarray(ft.vertices, dtype=float)
    n = len(vb)
    bottom = np.column_stack([vb, np.full(n, t_min * time_scale)])
    top = np.column_stack([vt, np.full(n, t_max * time_scale)])
    verts = np.vstack([bottom, top])
    faces = []
    for i in range(1, n - 1):
        faces.append((0, i, i + 1))
    for i in range(1, n - 1):
        faces.append((n, n + i + 1, n + i))
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j))
        faces.append((i, n + j, n + i))
    return verts.T, np.asarray(faces, dtype=np.int32).T


# ---------------------------------------------------------------------------
# Meshcat 渲染
# ---------------------------------------------------------------------------
def render(meshcat, result, obstacles, time_scale, n_obstacle_slices=5, top=False):
    meshcat.Delete()
    transform = result.transform
    regions = result.corridor.regions
    selected = set(int(i) for i in result.path_nodes)

    # 1. 走廊柱体：选中蓝色高亮，其余淡灰。
    for idx, region in enumerate(regions):
        verts3 = np.asarray(region.spatial.vertices, dtype=float)
        if len(verts3) < 3:
            continue
        v, f = _prism_mesh(verts3, region.t_min, region.t_max, transform, time_scale)
        color = COL_SELECTED if idx in selected else COL_UNSELECTED
        meshcat.SetTriangleMesh(f"/corridor/region_{idx}", v, f, color)

    # 2. GCS 骨架：选中 region 的 representative 点（相对系）-> 绝对系连线。
    skel = []
    for idx in result.path_nodes:
        region = regions[int(idx)]
        rep = np.asarray(region.representative(), dtype=float)  # (x, y, t)
        skel.append(_abs_point3(transform, rep[:2], float(rep[2]), time_scale))
    if len(skel) >= 2:
        meshcat.SetLine("/corridor/skeleton", np.asarray(skel).T, 2.0, COL_SKELETON)

    # 3. 参考轨迹（绝对系物理时间）：z = t * scale。
    pts = np.asarray(result.reference.points, dtype=float)
    tms = np.asarray(result.reference.time, dtype=float)
    if len(pts) >= 2:
        ref3 = np.column_stack([pts, tms * time_scale])
        meshcat.SetLine("/corridor/reference", ref3.T, 4.0, COL_REFERENCE)

    # 4. 障碍物预测斜柱：沿规划时域取若干切片。
    slices = np.linspace(0.0, PREDICTION_HORIZON, n_obstacle_slices + 1)
    for oi, obstacle in enumerate(obstacles):
        for si in range(n_obstacle_slices):
            v, f = _obstacle_prism(obstacle, float(slices[si]), float(slices[si + 1]), time_scale)
            meshcat.SetTriangleMesh(f"/obstacles/obs_{oi}/slice_{si}", v, f, COL_OBSTACLE)

    # 5. 地面车道参考线 (z=0)。
    for y in (LANE_LOW_Y, LANE_CENTER_Y, LANE_HIGH_Y):
        lane = np.array([[ROAD_X_MIN, y, 0.0], [ROAD_X_MAX, y, 0.0]])
        meshcat.SetLine(f"/ground/lane_{y:.1f}", lane.T, 1.0, COL_LANE)

    # 6. 起点 / 终点标记（地面）。
    _set_marker(meshcat, "/ground/start", np.array([EGO_START[0], EGO_START[1], 0.0]),
                0.18, Rgba(0.05, 0.05, 0.05, 1.0))
    if len(pts) >= 1:
        goal = np.array([pts[-1, 0], pts[-1, 1], 0.0])
        _set_marker(meshcat, "/ground/goal", goal, 0.18, COL_REFERENCE)

    _setup_camera(meshcat, top=top)


def _set_marker(meshcat, path, position, radius, rgba):
    from pydrake.geometry import Sphere
    meshcat.SetObject(path, Sphere(radius), rgba)
    meshcat.SetTransform(path, RigidTransform(position))


def _setup_camera(meshcat, top=False):
    if top:
        meshcat.Set2dRenderMode(RigidTransform(), xmin=ROAD_X_MIN, xmax=ROAD_X_MAX,
                                ymin=ROAD_Y_MIN, ymax=ROAD_Y_MAX)
    else:
        # 斜后上方俯瞰，时间轴朝上。
        meshcat.SetCameraPose(
            camera_in_world=np.array([-6.0, -16.0, 24.0]),
            target_in_world=np.array([14.0, 3.6, 7.0]),
        )


# ---------------------------------------------------------------------------
# 时间动画：沿参考轨迹推自车 marker + 当前时间水平面
# ---------------------------------------------------------------------------
def animate(meshcat, result, time_scale, fps=30.0):
    from pydrake.geometry import Sphere

    pts = np.asarray(result.reference.points, dtype=float)
    tms = np.asarray(result.reference.time, dtype=float)
    if len(pts) < 2:
        return

    meshcat.SetObject("/ego", Sphere(0.35), COL_EGO)

    t0, t1 = float(tms[0]), float(tms[-1])
    n_frames = max(2, int((t1 - t0) * fps))
    sample_t = np.linspace(t0, t1, n_frames)
    ego_x = np.interp(sample_t, tms, pts[:, 0])
    ego_y = np.interp(sample_t, tms, pts[:, 1])

    meshcat.StartRecording(frames_per_second=fps)
    for k, t in enumerate(sample_t):
        meshcat.SetSimulationTime(float(t))
        pos = np.array([ego_x[k], ego_y[k], t * time_scale])
        meshcat.SetTransform("/ego", RigidTransform(pos))
    meshcat.StopRecording()
    meshcat.PublishRecording()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def _parse_args():
    p = argparse.ArgumentParser(description="ST-GCS overtake corridor 3D viz (Drake Meshcat)")
    p.add_argument("--time-scale", type=float, default=2.0,
                   help="秒 -> z 高度的缩放因子（默认 2.0）")
    p.add_argument("--obstacle-slices", type=int, default=5,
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

    # 滚动重规划：首帧冷启动，其后每帧用上一帧最优轨迹做热启动（架构 §1）。
    # 障碍物随帧前移以模拟真实感知刷新。
    result = plan(ego, obstacles, domain, t0=0.0)
    prev = result
    for k in tqdm(range(1, max(1, args.frames)), desc="滚动重规划",
                  dynamic_ncols=True):
        t0 = k * args.replan_dt
        obstacles = advance_obstacles(obstacles, args.replan_dt)
        # 自车起点取上一帧轨迹在 t0 处的位置（滚动锚点）。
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

    meshcat = Meshcat()
    render(meshcat, result, obstacles, args.time_scale,
           n_obstacle_slices=args.obstacle_slices, top=args.top)
    if args.animate:
        animate(meshcat, result, args.time_scale)

    log.success(f"Meshcat ready  ->  {meshcat.web_url()}")
    log.info("（绝对坐标系：x/y 为地面，竖直 z 轴为时间 t*scale；蓝柱=选中走廊，"
             "绿线=参考轨迹，红柱=障碍物预测，黑线=GCS 骨架）")

    if args.hold > 0:
        log.info(f"保持服务器存活 {args.hold:.0f}s（Ctrl-C 提前退出）...")
        try:
            time.sleep(args.hold)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
