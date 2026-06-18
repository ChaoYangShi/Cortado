#!/usr/bin/env python3
"""Cortado agent —— HighwayPlannerAgent 的相对系时空走廊子类。

把 Cortado 的私有部分接到基类钩子:
  - plan_reference  → 温启动(滚动热启动/冷启动降级) + 时空规划(相对系走廊+ST-GCS+时间分配)
  - on_plan_fail    → 影子减速轨迹(沿当前车道强力刹车,架构 §5)
  - post_control    → 控制域 CBF 纵向安全过滤(架构 §4,只采纳纵向急刹)

行为/MPC/动作用基类共用实现。CBF/影子是 Cortado 私有,baseline 子类不接(对照设计)。
逻辑与原 cortado_highway_agent.py 保持一致,仅重构到基类钩子结构。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from highway_agent_base import (HighwayPlannerAgent, BaseAgentConfig,    # noqa: E402
                                WHEELBASE, ACCEL_RANGE, STEER_RANGE)


@dataclass
class CortadoConfig(BaseAgentConfig):
    """Cortado 专属参数(在基类配置上补走廊/温启动/影子/CBF)。"""
    obstacle_inflation: tuple = (1.0, 0.5)
    warm_start_dt: float = 0.25
    retiming_iterations: int = 2
    shadow_decel: float = 5.0
    shadow_settle_time: float = 1.0
    cbf_enabled: bool = True
    cbf_alpha_1: float = 2.0
    cbf_alpha_2: float = 2.0
    cbf_inflation: tuple = (1.0, 0.5)


class CortadoAgent(HighwayPlannerAgent):
    def __init__(self, cortado, config: CortadoConfig = None, forward_direction=(1.0, 0.0)):
        config = config or CortadoConfig()
        super().__init__(cortado, config, forward_direction)
        c = cortado
        # 影子刹车 MPC 配置(同基类 MPC 但 reference_speed=0 强刹)。
        bo = c.AckermannMpcOptions()
        for a in ("dt", "horizon_steps", "wheelbase", "max_speed", "min_speed",
                  "max_acceleration", "max_deceleration", "max_steering",
                  "max_steering_rate", "position_gain", "speed_gain",
                  "heading_gain", "lookahead_time"):
            setattr(bo, a, getattr(self.mpc.options, a))
        bo.forward_direction = self.forward.copy()
        bo.reference_speed = 0.0
        self._brake_opts = bo
        self._cruise_opts = self.mpc.options
        # CBF 由基类统一构造(self.cbf),只用障碍 footprint、不喂走廊墙 —— 后处理与 baseline
        # 一致。Cortado 不再喂时空墙(去掉墙优势,只比规划层轨迹)。

    # ---- 温启动 -----------------------------------------------------------
    def _cold_start(self, ego_pos, ego_speed, target_lateral):
        o = self.c.EgoPredictionOptions()
        o.start_position = np.asarray(ego_pos, dtype=float)
        o.travel_direction = self.forward.copy()
        o.initial_speed = float(ego_speed)
        o.t0 = 0.0
        o.horizon = self.cfg.horizon
        o.dt = self.cfg.warm_start_dt
        o.command.target_lateral = float(target_lateral)
        o.command.lateral_transition_time = self.cfg.lateral_transition_time
        return self.c.predict_ego_kinematic(o)

    def _warm_start(self, ego_pos, ego_speed, target_lateral, roll_dt):
        if self._prev_reference is not None:
            opts = self.c.WarmStartOptions()
            opts.ego_position = np.asarray(ego_pos, dtype=float)
            opts.travel_direction = self.forward.copy()
            opts.roll_dt = float(roll_dt)
            opts.horizon = self.cfg.horizon
            opts.dt = self.cfg.warm_start_dt
            opts.command.target_lateral = float(target_lateral)
            opts.command.lateral_transition_time = self.cfg.lateral_transition_time
            ws = self.c.warm_start_seed(self._prev_reference, opts)
            if ws.is_valid() and len(ws.positions) >= 2:
                return ws, True
        return self._cold_start(ego_pos, ego_speed, target_lateral), False

    def _plan(self, ego_pred, obstacles, ego_pos):
        opts = self.c.SpacetimePlannerOptions()
        opts.corridor.horizon = self.cfg.horizon
        opts.corridor.slice_dt = self.cfg.slice_dt
        opts.corridor.t0 = 0.0
        opts.corridor.reference_velocity = self.forward * self.cfg.cruise_speed
        opts.corridor.obstacle_inflation = np.asarray(self.cfg.obstacle_inflation, dtype=float)
        opts.forward_direction = self.forward.copy()
        opts.retiming_iterations = self.cfg.retiming_iterations
        opts.time_allocation.max_speed = self.cfg.cruise_speed + 10.0
        opts.time_allocation.min_speed = 0.0
        opts.time_allocation.reference_speed = self.cfg.cruise_speed
        x0 = float(ego_pos[0]) - self.cfg.domain_margin_x
        x1 = float(ego_pos[0]) + self.cfg.perception_range + self.cfg.domain_margin_x
        y_lo = min(self.cfg.lane_ys) - self.cfg.lane_width * 0.5
        y_hi = max(self.cfg.lane_ys) + self.cfg.lane_width * 0.5
        domain = self.c.Polygon.box(np.array([x0, y_lo]), np.array([x1, y_hi]))
        return self.c.SpacetimePlanner(opts).plan(ego_pred, obstacles, domain)

    # ---- 钩子 -------------------------------------------------------------
    def plan_reference(self, obs, obstacles, ego_pos, ego_speed,
                       target_lateral, roll_dt, t):
        ego_pred, warm = self._warm_start(ego_pos, ego_speed, target_lateral, roll_dt)
        res = self._plan(ego_pred, obstacles, ego_pos)
        ok = str(res.status) == "SolveStatus.SUCCESS" and len(res.reference.points) >= 2
        # 热启动 seed 致 INFEASIBLE 时降级冷启动同帧重试。
        if not ok and warm:
            res = self._plan(self._cold_start(ego_pos, ego_speed, target_lateral),
                             obstacles, ego_pos)
            ok = str(res.status) == "SolveStatus.SUCCESS" and len(res.reference.points) >= 2
        if ok:
            self._prev_walls = list(res.walls)
            return res.reference
        return None

    def on_plan_fail(self, ego_pos, ego_speed):
        """影子减速轨迹:沿当前车道中心强力刹车。返回供基类 MPC 跟踪的 reference。"""
        o = self.c.ShadowBrakeOptions()
        o.ego_position = np.asarray(ego_pos, dtype=float)
        o.travel_direction = self.forward.copy()
        o.initial_speed = float(ego_speed)
        o.lane_center_lateral = float(self._nearest_lane_y(ego_pos[1]))
        o.deceleration = self.cfg.shadow_decel
        o.lateral_settle_time = self.cfg.shadow_settle_time
        o.t0 = 0.0
        o.horizon = self.cfg.horizon
        o.dt = self.cfg.slice_dt
        self._prev_walls = None   # 影子模式不喂陈旧走廊墙
        # 影子用强刹 MPC 配置跟踪。
        self.mpc.set_options(self._brake_opts)
        ref = self.c.shadow_brake_trajectory(o)
        # 注:基类 act 之后调 _mpc_nominal 用的是强刹配置;post_control 后恢复巡航。
        return ref

    def post_control(self, ego_pos, ego_speed, ego_heading, accel, steering_rate,
                     obstacles, t):
        # 恢复巡航 MPC 配置(影子帧把 mpc 切到了强刹)。CBF 委托基类统一实现
        # (只用障碍 footprint、不喂走廊墙,与 baseline 后处理完全一致)。
        self.mpc.set_options(self._cruise_opts)
        return super().post_control(ego_pos, ego_speed, ego_heading,
                                    accel, steering_rate, obstacles, t)
