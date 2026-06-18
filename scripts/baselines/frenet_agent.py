#!/usr/bin/env python3
"""Frenet 多项式 baseline 子类(re-implemented following Werling et al. 2010, ICRA)。

闭环每帧:从当前 ego 状态生成 Frenet 候选簇(横向 quintic 到目标车道、纵向 quartic 跟速度),
按代价(jerk + 末态偏差 + 时间)排序,选首个无碰撞候选,转成绝对系 Trajectory 交基类 MPC 跟踪。
直线高速下 Frenet≈笛卡尔(s=x, l=y)。不接 CBF/影子,纵向避撞靠它自己的减速候选(dv<0)。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from highway_agent_base import HighwayPlannerAgent, BaseAgentConfig, VEHICLE_LENGTH, VEHICLE_WIDTH  # noqa: E402

T_SAMPLES = (3.0, 4.0, 5.0, 6.0, 7.0)
DV_SAMPLES = (-6.0, -3.0, 0.0, 2.0)     # 末态纵向速度偏移(含减速,纵向避撞)
K_JERK, K_LAT, K_DV, K_TIME = 0.1, 1.0, 0.5, 0.2
SAFE_RADIUS = 0.5 * VEHICLE_LENGTH + 1.0   # 质点到障碍中心的纵向安全半径(含半车长)
SAFE_LAT = 0.5 * VEHICLE_WIDTH + 0.5


def _quintic(x0, v0, a0, xT, vT, aT, T):
    c0, c1, c2 = x0, v0, 0.5 * a0
    T2, T3, T4, T5 = T*T, T**3, T**4, T**5
    A = np.array([[T3, T4, T5], [3*T2, 4*T3, 5*T4], [6*T, 12*T2, 20*T3]])
    b = np.array([xT-(c0+c1*T+c2*T2), vT-(c1+2*c2*T), aT-2*c2])
    c3, c4, c5 = np.linalg.solve(A, b)
    return (c0, c1, c2, c3, c4, c5)


def _quartic(x0, v0, a0, vT, aT, T):
    c0, c1, c2 = x0, v0, 0.5 * a0
    T2, T3 = T*T, T**3
    A = np.array([[3*T2, 4*T3], [6*T, 12*T2]])
    b = np.array([vT-(c1+2*c2*T), aT-2*c2])
    c3, c4 = np.linalg.solve(A, b)
    return (c0, c1, c2, c3, c4)


def _ev(coef, t):
    return sum(c * t**i for i, c in enumerate(coef))


def _jerk3(coef, t):
    if len(coef) < 4:
        return 0.0
    return sum(i*(i-1)*(i-2)*c*t**(i-3) for i, c in enumerate(coef) if i >= 3)


class FrenetAgent(HighwayPlannerAgent):
    def __init__(self, cortado, config: BaseAgentConfig = None, forward_direction=(1.0, 0.0)):
        super().__init__(cortado, config or BaseAgentConfig(), forward_direction)

    def _candidate(self, ego_pos, ego_speed, target_y, T, dv, times):
        """一条候选:横向 quintic 到 target_y、纵向 quartic 跟 cruise+dv。返回 (pts, jerk)。"""
        x0, y0 = float(ego_pos[0]), float(ego_pos[1])
        v_cr = max(ego_speed, 1.0)
        vT = max(v_cr + dv, 0.0)
        lat = _quintic(y0, 0.0, 0.0, target_y, 0.0, 0.0, T)
        lon = _quartic(x0, v_cr, 0.0, vT, 0.0, T)
        pts = np.empty((len(times), 2)); jerk = 0.0
        for i, dt in enumerate(times):
            if dt <= T:
                x, y = _ev(lon, dt), _ev(lat, dt)
                jerk += _jerk3(lat, dt)**2 + _jerk3(lon, dt)**2
            else:
                x, y = _ev(lon, T) + vT*(dt-T), target_y
            pts[i] = (x, y)
        return pts, float(jerk)

    def _collision_free(self, pts, times, obstacles):
        """整条轨迹(含段间插值)是否避开所有障碍(常速预测)。安全半径对齐 Cortado
        obstacle_inflation 口径:纵向半车长+1.0、横向半车宽+0.5。段间插值消除离散漏判。"""
        for o in obstacles:
            p0 = np.asarray(o.position, float); v = np.asarray(o.velocity, float)
            for i in range(len(times)):
                # 网格点 + 到下一点的段间插值(各 2 个内点)。
                if i + 1 < len(times):
                    fracs = (0.0, 0.33, 0.66)
                else:
                    fracs = (0.0,)
                for fr in fracs:
                    if i + 1 < len(times):
                        pt = (1-fr)*pts[i] + fr*pts[i+1]
                        tt = (1-fr)*times[i] + fr*times[i+1]
                    else:
                        pt, tt = pts[i], times[i]
                    oc = p0 + v*tt
                    if abs(pt[0]-oc[0]) < SAFE_RADIUS and abs(pt[1]-oc[1]) < SAFE_LAT:
                        return False
        return True

    def plan_reference(self, obs, obstacles, ego_pos, ego_speed,
                       target_lateral, roll_dt, t):
        times = np.arange(0.0, self.cfg.horizon + 1e-9, self.cfg.slice_dt)
        y0 = float(ego_pos[1])
        cands = []
        for T in T_SAMPLES:
            for dv in DV_SAMPLES:
                pts, jerk = self._candidate(ego_pos, ego_speed, target_lateral, T, dv, times)
                cost = K_JERK*jerk + K_LAT*abs(target_lateral-y0) + K_DV*abs(dv) + K_TIME*T
                cands.append((cost, pts))
        cands.sort(key=lambda cc: cc[0])
        chosen = None
        for _, pts in cands:
            if self._collision_free(pts, times, obstacles):
                chosen = pts; break
        if chosen is None:
            # 全部候选都碰撞:离散候选簇覆盖不足 → 明知碰撞硬选代价最优(规划失败)。
            self._planner_degraded = True
            chosen = cands[0][1]
        ref = self.c.Trajectory()
        ref.points = [chosen[i] for i in range(len(times))]
        ref.time = [float(x) for x in times]
        return ref
