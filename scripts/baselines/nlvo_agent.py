#!/usr/bin/env python3
"""NLVO 速度障碍 baseline 子类(re-implemented following Fiorini & Shiller 1998)。

闭环每帧:从当前 ego 状态做短时域 VO 滚动 —— 每步在可达速度盘(±a·dt)内选 VO 锥外、最贴
期望速度(朝目标车道+巡航)的速度,积分出一条 reference 轨迹交基类 MPC 跟踪。reactive 单步
择速是 VO 本性;不接 CBF/影子,纵向/横向避撞都靠 VO 锥。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from highway_agent_base import HighwayPlannerAgent, BaseAgentConfig, VEHICLE_LENGTH, VEHICLE_WIDTH  # noqa: E402

MAX_ACCEL = 4.0
N_ANGLE = 24
TIME_HORIZON_VO = 3.0
COMB_RADIUS = 0.5 * np.hypot(VEHICLE_LENGTH, VEHICLE_WIDTH) + 1.0   # ego+障碍合成半径


def _in_vo(v, ego_pos, oc, ov, R):
    """速度 v 是否落入障碍(位置 oc、速度 ov)的截断 VO 锥(前瞻 TIME_HORIZON_VO 内碰撞)。"""
    rel_p = oc - ego_pos
    rel_v = v - ov
    dist = np.linalg.norm(rel_p)
    if dist <= R:
        return True
    rv2 = float(rel_v @ rel_v)
    if rv2 < 1e-9:
        return False
    tau = float(rel_p @ rel_v) / rv2
    if tau <= 0.0 or tau > TIME_HORIZON_VO:
        return False
    return float(np.linalg.norm(rel_p - rel_v * tau)) < R


class NlvoAgent(HighwayPlannerAgent):
    def __init__(self, cortado, config: BaseAgentConfig = None, forward_direction=(1.0, 0.0)):
        super().__init__(cortado, config or BaseAgentConfig(), forward_direction)

    def _select_v(self, ego_pos, ego_vel, v_des, obs_snap, v_max, dt):
        """可达速度盘内选 VO 外最贴 v_des 的速度;全在 VO 内则紧急减速。"""
        r_acc = MAX_ACCEL * dt
        cands = [ego_vel.copy()]
        for rr in np.linspace(r_acc/3, r_acc, 3):
            for ang in np.linspace(0, 2*np.pi, N_ANGLE, endpoint=False):
                cands.append(ego_vel + rr*np.array([np.cos(ang), np.sin(ang)]))
        best, bc = None, np.inf
        for v in cands:
            if np.linalg.norm(v) > v_max+1e-9 or v[0] < 0.0:
                continue
            if any(_in_vo(v, ego_pos, oc, ov, COMB_RADIUS) for oc, ov in obs_snap):
                continue
            cost = float(np.linalg.norm(v - v_des))
            if cost < bc:
                bc, best = cost, v
        return (best, True) if best is not None else (ego_vel*0.5, False)

    def plan_reference(self, obs, obstacles, ego_pos, ego_speed,
                       target_lateral, roll_dt, t):
        times = np.arange(0.0, self.cfg.horizon + 1e-9, self.cfg.slice_dt)
        dt = self.cfg.slice_dt
        v_cr = max(ego_speed, 1.0)
        v_max = self.cfg.cruise_speed + self.cfg.mpc_speed_margin + 5.0
        pos = np.asarray(ego_pos, float).copy()
        vel = float(ego_speed) * self.forward.copy()
        obs0 = [(np.asarray(o.position, float), np.asarray(o.velocity, float)) for o in obstacles]
        pts = [pos.copy()]
        for k in range(1, len(times)):
            tk = times[k-1]
            dy = target_lateral - pos[1]
            v_des = np.array([v_cr, np.clip(dy/1.5, -2.0, 2.0)])
            snap = [(oc + ov*tk, ov) for oc, ov in obs0]
            v, feasible = self._select_v(pos, vel, v_des, snap, v_max, dt)
            if not feasible:
                # 可达速度盘内无 VO 锥外速度 → 只能紧急减速(无解 fallback,规划失败)。
                self._planner_degraded = True
            pos = pos + v*dt; vel = v
            pts.append(pos.copy())
        ref = self.c.Trajectory()
        ref.points = pts
        ref.time = [float(x) for x in times]
        return ref
