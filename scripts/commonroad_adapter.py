#!/usr/bin/env python3
"""CommonRoad (NGSIM US-101 直线高速) → pycortado 输入的适配器。

US-101 子集是无人机/摄像头俯拍的真实美国高速车流（等价 highD），lanelet 朝向集中度
0.996（近乎完美直线），正好匹配 Cortado 相对系「车道平行于 +x」的假设。

场景在原始坐标里是斜的（主朝向约 -41°），adapter 做一次刚体旋转把主朝向对齐到 +x：
旋转是仿射、保持一切几何关系（相对系逻辑不变），且让 forward 恒为 +x。

必须用 venv 跑：.venv-drake/bin/python（commonroad-io 装在该 venv）。
"""

from __future__ import annotations

import glob
import os
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from loguru import logger

warnings.filterwarnings("ignore")  # 抑制 CommonRoad deprecated-format 噪声


def load_pycortado():
    repo = Path(__file__).resolve().parents[1]
    for cand in (str(repo / "build" / "bindings" / "python"),
                 os.environ.get("CORTADO_PYTHON_MODULE_DIR", "")):
        if cand and Path(cand).exists():
            sys.path.insert(0, cand)
    import pycortado as cortado
    return cortado


c = load_pycortado()

US101_DIR = "data/commonroad/scenarios/recorded/NGSIM/US101"
STRAIGHTNESS_MIN = 0.95   # lanelet 朝向集中度阈值（筛直线高速）


def rot_matrix(ang: float) -> np.ndarray:
    ca, sa = np.cos(ang), np.sin(ang)
    return np.array([[ca, -sa], [sa, ca]])


@dataclass
class CRScene:
    """旋转对齐后的直线高速场景，forward 恒为 +x。"""

    name: str
    ego_pos: np.ndarray          # 旋转后自车起点
    ego_speed: float             # 自车初速度 (m/s)
    obstacles: list              # pycortado.StDynamicObstacle（旋转后，常速）
    domain: object               # pycortado.Polygon（旋转后所有车道顶点的包络 box）
    mean_traffic_speed: float    # 场景平均车速（分桶用）
    n_obstacles: int
    lane_lines: list = field(default_factory=list)  # 旋转后各车道左/右边界折线(绝对系)


def _scene_main_angle(scn) -> float:
    angs = []
    for ll in scn.lanelet_network.lanelets:
        cv = ll.center_vertices
        angs.append(np.arctan2(cv[-1, 1] - cv[0, 1], cv[-1, 0] - cv[0, 0]))
    angs = np.array(angs)
    return float(np.arctan2(np.mean(np.sin(angs)), np.mean(np.cos(angs))))


def _straightness(scn, main_ang) -> float:
    angs = []
    for ll in scn.lanelet_network.lanelets:
        cv = ll.center_vertices
        angs.append(np.arctan2(cv[-1, 1] - cv[0, 1], cv[-1, 0] - cv[0, 0]))
    angs = np.array(angs)
    return float(np.sqrt(np.mean(np.cos(angs))**2 + np.mean(np.sin(angs))**2))


def load_scene(xml_path: str):
    """读一个 CommonRoad 场景，旋转对齐到 forward=+x，返回 CRScene 或 None(非直线)。"""
    from commonroad.common.file_reader import CommonRoadFileReader

    scn, pps = CommonRoadFileReader(xml_path).open()
    main_ang = _scene_main_angle(scn)
    if _straightness(scn, main_ang) < STRAIGHTNESS_MIN:
        return None  # 非直线，跳过

    R = rot_matrix(-main_ang)   # 把主朝向旋到 +x
    pp = list(pps.planning_problem_dict.values())[0]
    ego_pos = R @ np.asarray(pp.initial_state.position, dtype=float)
    ego_speed = float(pp.initial_state.velocity)

    obstacles = []
    speeds = []
    for o in scn.dynamic_obstacles:
        st = o.initial_state
        p = R @ np.asarray(st.position, dtype=float)
        # 速度方向 = 障碍 orientation（旋转后减主朝向），常速预测
        v = float(st.velocity)
        theta = float(st.orientation) - main_ang
        vel = np.array([v * np.cos(theta), v * np.sin(theta)])
        shp = o.obstacle_shape
        size = np.array([float(getattr(shp, "length", 4.5)),
                         float(getattr(shp, "width", 2.0))])
        ob = c.StDynamicObstacle()
        ob.position = p
        ob.velocity = vel
        ob.size = size
        obstacles.append(ob)
        speeds.append(v)

    # domain：旋转后所有 lanelet 顶点的包络 box（直线高速下车道平行，box 够用）。
    # 同时收集旋转后的车道左/右边界折线，供可视化画路面（相对系里会随 t 后退流动）。
    pts = []
    lane_lines = []
    for ll in scn.lanelet_network.lanelets:
        left = (R @ ll.left_vertices.T).T
        right = (R @ ll.right_vertices.T).T
        pts.append(left)
        pts.append(right)
        lane_lines.append(left)
        lane_lines.append(right)
    pts = np.vstack(pts)
    lo = np.array([pts[:, 0].min(), pts[:, 1].min()])
    hi = np.array([pts[:, 0].max(), pts[:, 1].max()])
    domain = c.Polygon.box(lo, hi)

    return CRScene(
        name=str(scn.scenario_id),
        ego_pos=ego_pos,
        ego_speed=ego_speed,
        obstacles=obstacles,
        domain=domain,
        mean_traffic_speed=float(np.mean(speeds)) if speeds else 0.0,
        n_obstacles=len(obstacles),
        lane_lines=lane_lines,
    )


def iter_us101_scenes(limit=None):
    """遍历 US-101 直线高速场景，yield CRScene。"""
    files = sorted(glob.glob(os.path.join(US101_DIR, "*.xml")))
    if limit:
        files = files[:limit]
    for f in files:
        try:
            scn = load_scene(f)
        except Exception as e:  # 个别场景可能解析异常，跳过不中断
            logger.bind(tag="commonroad_adapter").warning(
                f"[skip] {os.path.basename(f)}: {e}")
            continue
        if scn is not None:
            yield scn
