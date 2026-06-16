#!/usr/bin/env python3
"""把 Cortado 时空规划 + 阿克曼 MPC 跟踪接入 HighwayEnv 的自车控制。

适配器与具体环境解耦，只负责四件事（见 算法架构.md）：

1. 观测 → 障碍物：HighwayEnv 的 Kinematics 观测（绝对坐标、未归一化）逐行
   转成 cortado 的动态障碍物。
2. 行为决策层：Cortado 算法层不做宏观决策，只实现上层拓扑指令。这里用一个
   轻量启发式扮演"上层行为规划"，挑出目标车道并下达 ManeuverCommand。
3. 温启动：首帧朝目标车道做运动学冷启动，之后复用上一帧规划轨迹滚动热启动。
4. 控制转换：SpacetimePlanner 出绝对系参考轨迹 → AckermannMpc 跟踪 →
   归一化成 HighwayEnv 的 [加速度, 转向角] 动作。

不改动 Cortado C++ 核心，纯 Python 适配层。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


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


# HighwayEnv 的连续动作量程（见 envs/common/action.py）。
ACCEL_RANGE = (-5.0, 5.0)          # m/s²
STEER_RANGE = (-np.pi / 4, np.pi / 4)  # rad
# HighwayEnv 车辆几何（kinematics.py: LENGTH=5, WIDTH=2，航向修正用 LENGTH/2 作轴距）。
VEHICLE_LENGTH = 5.0
VEHICLE_WIDTH = 2.0
WHEELBASE = VEHICLE_LENGTH / 2.0


@dataclass
class AgentConfig:
    """适配器与场景相关的可调参数。"""

    lane_ys: tuple[float, ...] = (0.0, 4.0, 8.0, 12.0)  # 各车道中心横坐标
    lane_width: float = 4.0
    cruise_speed: float = 20.0          # 期望巡航车速 m/s（见下方稳定性说明）
    horizon: float = 7.0                # 规划时域 s
    # 走廊时间切片步长 s。0.25 而非 0.5：参考点密度翻倍。变道收敛对参考离散
    # 分辨率敏感——粗参考(0.5→13点/7s≈10m/点)下 MPC 纯追踪最近点的横向修正
    # 会因相邻点斜率被"抹平"而提前消失，导致是否走完车道随种子形状非单调地
    # 碰运气（实测 transition=2.0 卡 3.77m、2.5 却到位）；细化到 0.25 后各
    # transition 都能稳定收敛到车道中心。
    slice_dt: float = 0.25
    warm_start_dt: float = 0.25         # ego 预测采样步长 s
    obstacle_inflation: tuple[float, float] = (1.0, 0.5)  # 障碍膨胀半长(纵,横) m
    perception_range: float = 120.0     # 纳入规划的前向感知距离 m
    domain_margin_x: float = 10.0       # 规划域纵向余量 m
    # 行为决策层阈值
    follow_speed_gap: float = 3.0       # 前车比期望慢多少触发变道意愿 m/s
    front_trigger_dist: float = 45.0    # 触发变道的前车距离阈值 m
    lane_change_gap: float = 22.0       # 相邻车道前后所需净空 m
    # 变道横向过渡时间 s。2.5 而非 4.5：transition 必须与 MPC lookahead(1.0s)
    # 同量级，否则 SmoothStep(lookahead/transition) 只走全程很小一截（4.5 时
    # 仅 12.6%），MPC 追的"胡萝卜"横向偏移过小→横向速度被压到 ~0.74m/s，在
    # merge 汇入段可用的 ~10s 内根本走不完变道（终点只到 y=3.78）。2.5 把峰值
    # 横向速度抬到 ~1.2m/s（+70%）且能在 ~4.4s 内到位，过冲仍 <0.15m。
    lateral_transition_time: float = 2.5
    replan_every: int = 1               # 每多少个决策步重规划一次
    # MPC 跟踪器参数。纯追踪式控制器追前方 lookahead 点，纵向误差恒正，故
    # position_gain 需小、speed_gain 偏大，max_speed 硬卡在巡航速度让纵向自然
    # 贴住巡航。横向在高速 + 短轴距(2.5m)下相位裕度差：heading 累积速率 ∝
    # speed/轴距，25m/s 会欠阻尼过冲冲出车道，故巡航定在 20m/s 并用 10Hz 控制、
    # 长变道过渡、小 position_gain + 适中 heading_gain，把变道过冲压进 0.5m 内。
    mpc_dt: float = 0.1                 # 与 policy step 对齐 s（10Hz）
    mpc_horizon_steps: int = 15
    mpc_position_gain: float = 0.15
    mpc_speed_gain: float = 2.0
    mpc_heading_gain: float = 2.5
    mpc_lookahead_time: float = 1.0
    mpc_max_steering_rate: float = 2.0  # rad/s
    mpc_speed_margin: float = 0.5       # max_speed = cruise + margin


@dataclass
class AgentDebug:
    """单步调试信息，供 runner 打印/叠加显示。"""

    status: str = "init"
    target_lane_y: float = 0.0
    warm: bool = False
    n_obstacles: int = 0
    tracking_error: float = float("inf")
    accel: float = 0.0
    steering: float = 0.0
    reference_pts: int = 0


class CortadoHighwayAgent:
    """驱动 HighwayEnv 自车的 Cortado 规划-跟踪闭环控制器。"""

    def __init__(self, cortado, config: AgentConfig, forward_direction=(1.0, 0.0)):
        self.c = cortado
        self.cfg = config
        self.forward = np.asarray(forward_direction, dtype=float)
        self.forward /= np.linalg.norm(self.forward)

        # 复用的 MPC 跟踪器（绝对系物理时间轨迹 → 阿克曼控制）。
        mpc_opts = cortado.AckermannMpcOptions()
        mpc_opts.dt = config.mpc_dt
        mpc_opts.horizon_steps = config.mpc_horizon_steps
        mpc_opts.wheelbase = WHEELBASE
        mpc_opts.max_speed = config.cruise_speed + config.mpc_speed_margin
        mpc_opts.min_speed = 0.0
        mpc_opts.max_acceleration = ACCEL_RANGE[1]
        mpc_opts.max_deceleration = -ACCEL_RANGE[0]
        mpc_opts.max_steering = STEER_RANGE[1]
        mpc_opts.max_steering_rate = config.mpc_max_steering_rate
        mpc_opts.reference_speed = config.cruise_speed
        mpc_opts.position_gain = config.mpc_position_gain
        mpc_opts.speed_gain = config.mpc_speed_gain
        mpc_opts.heading_gain = config.mpc_heading_gain
        mpc_opts.lookahead_time = config.mpc_lookahead_time
        mpc_opts.forward_direction = self.forward.copy()
        self.mpc = cortado.AckermannMpc(mpc_opts)

        self._prev_reference = None   # 上一帧规划出的参考轨迹（热启动用）
        self._prev_target_lateral = None  # 上一帧目标车道，用于检测拓扑指令切换
        self._prev_t = None           # 上一帧的绝对时间，用于算滚动卷动量
        self._committed_lane = None   # 已承诺的变道目标车道（迟滞，防抖）
        self._steering = 0.0          # MPC 维护的当前转向角状态
        self._step = 0
        self.debug = AgentDebug()

    # ------------------------------------------------------------------
    # 1. 观测 → 障碍物
    # ------------------------------------------------------------------
    def _extract_obstacles(self, obs: np.ndarray, ego_pos: np.ndarray):
        """把 Kinematics 观测（绝对坐标）逐行转成时空动态障碍物。

        观测首行是自车，其余是他车；features 约定为
        [presence, x, y, vx, vy, heading]。只纳入前向感知范围内的车。
        """
        obstacles = []
        for row in obs:
            presence = row[0]
            if presence < 0.5:
                continue
            x, y, vx, vy = float(row[1]), float(row[2]), float(row[3]), float(row[4])
            # 跳过自车（位置与 ego 几乎重合的那一行）。
            if abs(x - ego_pos[0]) < 1e-3 and abs(y - ego_pos[1]) < 1e-3:
                continue
            dx = (np.array([x, y]) - ego_pos) @ self.forward
            if dx < -VEHICLE_LENGTH or dx > self.cfg.perception_range:
                continue
            o = self.c.StDynamicObstacle()
            o.position = np.array([x, y], dtype=float)
            o.velocity = np.array([vx, vy], dtype=float)
            o.size = np.array([VEHICLE_LENGTH, VEHICLE_WIDTH], dtype=float)
            obstacles.append(o)
        return obstacles

    # ------------------------------------------------------------------
    # 2. 行为决策层（扮演上层行为规划，下达拓扑指令）
    # ------------------------------------------------------------------
    def _nearest_lane_y(self, y: float) -> float:
        return min(self.cfg.lane_ys, key=lambda ly: abs(ly - y))

    def _lane_index(self, y: float) -> int:
        return int(np.argmin([abs(ly - y) for ly in self.cfg.lane_ys]))

    def _gap_ahead(self, obstacles, ego_pos, lane_y):
        """目标车道上自车前方最近车的纵向净空（沿前向）。无车则返回 +inf。"""
        best = float("inf")
        for o in obstacles:
            p = np.asarray(o.position, dtype=float)
            if abs(p[1] - lane_y) > self.cfg.lane_width * 0.5:
                continue
            dx = (p - ego_pos) @ self.forward
            if dx >= -VEHICLE_LENGTH:
                best = min(best, dx)
        return best

    def _gap_behind(self, obstacles, ego_pos, lane_y):
        best = float("inf")
        for o in obstacles:
            p = np.asarray(o.position, dtype=float)
            if abs(p[1] - lane_y) > self.cfg.lane_width * 0.5:
                continue
            dx = (ego_pos - p) @ self.forward
            if dx >= -VEHICLE_LENGTH:
                best = min(best, dx)
        return best

    def decide_maneuver(self, obstacles, ego_pos, ego_speed) -> float:
        """挑目标车道并返回其中心横坐标 target_lateral。

        带承诺/迟滞的轻量启发式：真正的变道时机由下游 GCS 时间配给涌现，但
        车道方向的选择必须稳定——一旦承诺变道到某车道，就锁定该目标直到横向
        到位，期间不再翻转，避免每个控制周期重新决策导致方向抖动失控。
        """
        cur_y = self._nearest_lane_y(ego_pos[1])
        cur_idx = self._lane_index(ego_pos[1])

        # 变道承诺未完成（还没横向到位）→ 保持承诺，不重新评估。
        if self._committed_lane is not None:
            if abs(ego_pos[1] - self._committed_lane) > 0.4:
                return self._committed_lane
            self._committed_lane = None  # 已到位，解除承诺，可重新评估

        front = self._gap_ahead(obstacles, ego_pos, cur_y)
        if front >= self.cfg.front_trigger_dist:
            return cur_y  # 当前道畅通，保持

        # 当前道受阻：在相邻车道里挑净空更优且后方安全的，承诺过去。
        candidates = [i for i in (cur_idx - 1, cur_idx + 1)
                      if 0 <= i < len(self.cfg.lane_ys)]
        best_idx, best_front = cur_idx, front
        for idx in candidates:
            ly = self.cfg.lane_ys[idx]
            ahead = self._gap_ahead(obstacles, ego_pos, ly)
            behind = self._gap_behind(obstacles, ego_pos, ly)
            if behind >= self.cfg.lane_change_gap and ahead > best_front + 5.0:
                best_idx, best_front = idx, ahead
        if best_idx != cur_idx:
            self._committed_lane = self.cfg.lane_ys[best_idx]
            return self._committed_lane
        return cur_y

    # ------------------------------------------------------------------
    # 3. 温启动（冷启动 / 滚动热启动）
    #
    # 闭环关键：规划时间原点每帧恒为 0，相对系原点钉在真实 ego 当前位置
    # （corridor_builder 用 ego.positionAt(t0) 当原点）。绝对时间 t 只用于
    # 障碍物预测，不进规划时间轴，否则伽利略平移 v*(t-t0) 会随帧累积，把
    # reference 越推越超前 ego（开环 demo 不暴露此问题，闭环会正反馈漂移）。
    # ------------------------------------------------------------------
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
        """滚动热启动：委托 C++ warm_start_seed 构造 seed。纵向卷动上一帧轨迹
        （保留 GCS 时间分配的速度/博弈 profile）、横向每帧朝目标车道重绘
        （自我纠正，始终携带目标意图）、时间轴 rebase 回 [0, horizon]、起点钉到
        真实 ego——全部在 C++ 内完成。无效则降级冷启动。"""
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
                self.debug.warm = True
                return ws
        self.debug.warm = False
        return self._cold_start(ego_pos, ego_speed, target_lateral)

    # ------------------------------------------------------------------
    # 4. 时空规划
    # ------------------------------------------------------------------
    def _plan(self, ego_pred, obstacles, ego_pos):
        opts = self.c.SpacetimePlannerOptions()
        opts.corridor.horizon = self.cfg.horizon
        opts.corridor.slice_dt = self.cfg.slice_dt
        opts.corridor.t0 = 0.0  # 时间原点每帧重置；障碍物按当前位置常速预测
        opts.corridor.reference_velocity = self.forward * self.cfg.cruise_speed
        opts.corridor.obstacle_inflation = np.asarray(self.cfg.obstacle_inflation, dtype=float)
        opts.forward_direction = self.forward.copy()
        opts.retiming_iterations = 2
        # 时间分配速度上下界必须按真实尺度放开，否则默认 max_speed=20 在 25m/s
        # 巡航下会让每段最小通过时间 L/v_max 超出时间窗，导致 INFEASIBLE。
        opts.time_allocation.max_speed = self.cfg.cruise_speed + 10.0
        opts.time_allocation.min_speed = 0.0
        opts.time_allocation.reference_speed = self.cfg.cruise_speed

        x0 = float(ego_pos[0]) - self.cfg.domain_margin_x
        x1 = float(ego_pos[0]) + self.cfg.perception_range + self.cfg.domain_margin_x
        y_lo = min(self.cfg.lane_ys) - self.cfg.lane_width * 0.5
        y_hi = max(self.cfg.lane_ys) + self.cfg.lane_width * 0.5
        domain = self.c.Polygon.box(np.array([x0, y_lo]), np.array([x1, y_hi]))

        planner = self.c.SpacetimePlanner(opts)
        return planner.plan(ego_pred, obstacles, domain)

    # ------------------------------------------------------------------
    # 5. 跟踪 → 归一化动作
    # ------------------------------------------------------------------
    def _track(self, ego_pos, ego_speed, ego_heading, reference):
        state = self.c.MpcAckermannState()
        state.x = float(ego_pos[0])
        state.y = float(ego_pos[1])
        state.heading = float(ego_heading)
        state.speed = float(ego_speed)
        state.steering = float(self._steering)
        result = self.mpc.solve(state, reference)
        traj = result.trajectory
        if str(result.status) != "SolveStatus.SUCCESS" or len(traj.controls) == 0:
            return None, result
        accel = float(traj.controls[0].acceleration)
        # 取积分后的下一时刻转向角（MPC 内部状态），比对转向率再积分更稳。
        next_steer = float(traj.states[1].steering) if len(traj.states) > 1 else self._steering
        self._steering = next_steer
        self.debug.tracking_error = float(result.tracking_error)
        return (accel, next_steer), result

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def _safe_decel_action(self, ego_speed):
        """规划/跟踪失败时的兜底：沿当前航向匀力减速（影子减速的简化版）。"""
        accel = -min(ACCEL_RANGE[1], 0.4 * ego_speed + 1.0)
        return self._normalize(accel, 0.0)

    @staticmethod
    def _normalize(accel, steering):
        a = np.clip(accel, *ACCEL_RANGE) / ACCEL_RANGE[1]
        s = np.clip(steering, *STEER_RANGE) / STEER_RANGE[1]
        return np.array([a, s], dtype=np.float32)

    def act(self, obs: np.ndarray, ego_vehicle, t: float) -> np.ndarray:
        """单步：感知 → 行为决策 → 温启动 → 时空规划 → MPC 跟踪 → 归一化动作。"""
        ego_pos = np.asarray(ego_vehicle.position, dtype=float)
        ego_speed = float(ego_vehicle.speed)
        ego_heading = float(ego_vehicle.heading)

        obstacles = self._extract_obstacles(obs, ego_pos)
        self.debug.n_obstacles = len(obstacles)

        target_lateral = self.decide_maneuver(obstacles, ego_pos, ego_speed)
        self.debug.target_lane_y = target_lateral

        # 上层下达新拓扑指令（目标车道切换）时必须打破热启动：否则热启动一直
        # 复用上一帧锁在原车道的轨迹，新指令永远进不去走廊，车不会变道。清空
        # 上一帧轨迹强制朝新目标车道冷启动重新外推（见 算法架构.md 第 1 节）。
        if (self._prev_target_lateral is not None
                and abs(target_lateral - self._prev_target_lateral) > 1e-3):
            self._prev_reference = None
        self._prev_target_lateral = target_lateral

        # 自上一帧规划以来真实经过的时间，用于滚动热启动卷动量（首帧用 mpc_dt）。
        roll_dt = self.cfg.mpc_dt if self._prev_t is None else max(t - self._prev_t, 0.0)
        self._prev_t = t

        need_replan = (self._step % max(1, self.cfg.replan_every) == 0
                       or self._prev_reference is None)
        if need_replan:
            ego_pred = self._warm_start(ego_pos, ego_speed, target_lateral, roll_dt)
            result = self._plan(ego_pred, obstacles, ego_pos)
            ok = str(result.status) == "SolveStatus.SUCCESS" and len(result.reference.points) >= 2
            # 热启动 seed 在相对系的纵向漂移可能让时间分配不可解；架构要求此时
            # 优雅降级到冷启动（朝目标车道的干净运动学外推）在同一帧重试。
            if not ok and self.debug.warm:
                cold = self._cold_start(ego_pos, ego_speed, target_lateral)
                result = self._plan(cold, obstacles, ego_pos)
                ok = str(result.status) == "SolveStatus.SUCCESS" and len(result.reference.points) >= 2
                self.debug.warm = False
            if ok:
                self._prev_reference = result.reference
                self.debug.status = "plan-ok"
                self.debug.reference_pts = len(result.reference.points)
            else:
                self.debug.status = f"plan-fail:{result.status}"
        self._step += 1

        if self._prev_reference is None:
            return self._safe_decel_action(ego_speed)

        ctrl, _ = self._track(ego_pos, ego_speed, ego_heading, self._prev_reference)
        if ctrl is None:
            self.debug.status = "track-fail"
            return self._safe_decel_action(ego_speed)

        accel, steering = ctrl
        self.debug.accel = accel
        self.debug.steering = steering
        return self._normalize(accel, steering)
