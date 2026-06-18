#!/usr/bin/env python3
"""SSC baseline 子类(re-implemented following Ding et al. 2019, RA-L)。

Cortado 直接对标。闭环每帧:绝对系(非相对伽利略系——这正是 C1 要消除的畸变源)沿种子轨迹
逐时间切片膨胀**轴对齐立方体(AABB)**走廊,走廊内做 QP,输出绝对系 Trajectory 交基类 MPC
跟踪。AABB 比任意凸多面体保守(矩形贴不合斜向移动障碍)——与 Cortado 的核心区别。
不接 CBF/影子;走廊约束本身保证避撞,纵向减速可由立方体被前车截断时的 QP 涌现。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from highway_agent_base import HighwayPlannerAgent, BaseAgentConfig, VEHICLE_LENGTH, VEHICLE_WIDTH  # noqa: E402

from pydrake.solvers import MathematicalProgram, OsqpSolver, SolverOptions  # noqa: E402

_QP = SolverOptions()
_QP.SetOption(OsqpSolver().solver_id(), "verbose", 0)

MAX_X_EXP, MAX_Y_EXP = 60.0, 8.0
SEED_TRANS = 4.0
INFL = (0.5*VEHICLE_LENGTH + 1.0, 0.5*VEHICLE_WIDTH + 0.5)   # 障碍膨胀(含半车身)


def _obstacle_box(o, t):
    p = np.asarray(o.position, float) + np.asarray(o.velocity, float) * t
    h = np.array(INFL)
    return p - h, p + h


def _inflate_cube(seed, boxes, dom_lo, dom_hi):
    """从 seed 向 ±x/±y 轴对齐膨胀出不含障碍的矩形 (lo, hi)。先 y 后 x。"""
    sx, sy = float(seed[0]), float(seed[1])
    lim_xp = min(dom_hi[0], sx+MAX_X_EXP); lim_xm = max(dom_lo[0], sx-MAX_X_EXP)
    lim_yp = min(dom_hi[1], sy+MAX_Y_EXP); lim_ym = max(dom_lo[1], sy-MAX_Y_EXP)
    for blo, bhi in boxes:
        if bhi[0] > sx and blo[0] < sx:          # 障碍 x 跨过种子 → 限 y
            if blo[1] >= sy: lim_yp = min(lim_yp, blo[1])
            if bhi[1] <= sy: lim_ym = max(lim_ym, bhi[1])
    lo = np.array([sx, lim_ym]); hi = np.array([sx, lim_yp])
    for blo, bhi in boxes:
        if bhi[1] > lo[1] and blo[1] < hi[1]:    # y 区间重叠 → 限 x
            if blo[0] >= sx: lim_xp = min(lim_xp, blo[0])
            if bhi[0] <= sx: lim_xm = max(lim_xm, bhi[0])
    lo[0] = lim_xm; hi[0] = lim_xp
    return lo, hi


class SscAgent(HighwayPlannerAgent):
    def __init__(self, cortado, config: BaseAgentConfig = None, forward_direction=(1.0, 0.0)):
        super().__init__(cortado, config or BaseAgentConfig(), forward_direction)

    def plan_reference(self, obs, obstacles, ego_pos, ego_speed,
                       target_lateral, roll_dt, t):
        times = np.arange(0.0, self.cfg.horizon + 1e-9, self.cfg.slice_dt)
        x0, y0 = float(ego_pos[0]), float(ego_pos[1])
        v = max(ego_speed, 1.0)
        # 绝对系规划域(随 ego)。
        dom_lo = np.array([x0 - self.cfg.domain_margin_x,
                           min(self.cfg.lane_ys) - self.cfg.lane_width*0.5])
        dom_hi = np.array([x0 + self.cfg.perception_range + self.cfg.domain_margin_x,
                           max(self.cfg.lane_ys) + self.cfg.lane_width*0.5])
        # 逐切片膨胀立方体走廊。
        cubes = []
        for dt in times:
            frac = min(dt/SEED_TRANS, 1.0)
            seed = np.array([x0 + v*dt, y0 + (target_lateral-y0)*frac])
            boxes = [_obstacle_box(o, dt) for o in obstacles]
            lo, hi = _inflate_cube(seed, boxes, dom_lo, dom_hi)
            cubes.append((lo, hi, seed))
        # 走廊内 QP(决策变量=各切片位置,box 约束线性,跟踪种子+平滑)。
        N = len(times)
        prog = MathematicalProgram()
        X = prog.NewContinuousVariables(N, 2, "x")
        degenerate = 0          # 走廊膨胀失败(贴种子)的切片数 —— 绝对系 AABB 的断裂病态
        for i in range(N):
            lo, hi, seed = cubes[i]
            prog.AddQuadraticCost(np.sum((X[i]-seed)**2))
            if 0 < i < N-1:
                prog.AddQuadraticCost(0.3*np.sum((X[i+1]-2*X[i]+X[i-1])**2))
            if hi[0]-lo[0] > 0.2 and hi[1]-lo[1] > 0.2:
                prog.AddBoundingBoxConstraint(lo[0], hi[0], X[i,0])
                prog.AddBoundingBoxConstraint(lo[1], hi[1], X[i,1])
            else:
                prog.AddBoundingBoxConstraint(seed[0], seed[0], X[i,0])
                prog.AddBoundingBoxConstraint(seed[1], seed[1], X[i,1])
                degenerate += 1
        prog.AddBoundingBoxConstraint(x0, x0, X[0,0])
        prog.AddBoundingBoxConstraint(y0, y0, X[0,1])
        prog.SetInitialGuess(X, np.array([cu[2] for cu in cubes]))
        sol = OsqpSolver().Solve(prog, None, _QP)
        if not sol.is_success():
            self._planner_degraded = True    # QP 不可行 → 规划失败(无兜底,续用上一帧)
            return None
        # 走廊大面积退化(贴种子)=膨胀失败,QP 虽"求解成功"但解被钉死、未真正避障 → 计为失败。
        if degenerate > 0.2 * N:
            self._planner_degraded = True
        Xv = sol.GetSolution(X)
        ref = self.c.Trajectory()
        ref.points = [Xv[i] for i in range(N)]
        ref.time = [float(x) for x in times]
        return ref
