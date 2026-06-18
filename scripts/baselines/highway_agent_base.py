#!/usr/bin/env python3
"""HighwayEnv 闭环规划-跟踪 agent 的公共基类(Template Method)。

四方对照(Cortado / SSC / Frenet / NLVO)共用同一套**感知 + 行为决策 + MPC 跟踪 + 动作
归一化**管线,只有「规划出一条 reference 轨迹」这一步各自不同。基类掌控 act() 流程并暴露
两个钩子:
  - plan_reference(...)  必填:子类的规划算法,返回 MPC 可跟踪的绝对系带时刻轨迹。
  - on_plan_fail(...)    选填:规划失败时的兜底(Cortado 重写为影子刹车;baseline 默认续用
                         上一帧 reference,无则原地保速)。

按对照设计(见记忆 cortado-baseline-comparison):四方**只共用 MPC 跟踪 + 动作接口**,
安全/纵向退让各自处理 —— CBF/影子是 Cortado 私有,在 CortadoAgent 子类里加,baseline 不接。

抽取自 cortado_highway_agent.py 的通用部分,行为/MPC/动作逻辑与原实现保持一致。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# 车辆 / 动作物理常量(与 cortado_highway_agent 对齐)。
VEHICLE_LENGTH = 5.0
VEHICLE_WIDTH = 2.0
WHEELBASE = VEHICLE_LENGTH / 2.0
ACCEL_RANGE = (-5.0, 5.0)              # m/s²
STEER_RANGE = (-np.pi / 4, np.pi / 4)  # rad


@dataclass
class BaseAgentConfig:
    """四方共用的场景 / 行为 / MPC / 动作参数。"""
    lane_ys: tuple = (0.0, 4.0, 8.0, 12.0)
    lane_width: float = 4.0
    cruise_speed: float = 20.0
    horizon: float = 7.0
    slice_dt: float = 0.25
    perception_range: float = 120.0
    domain_margin_x: float = 10.0
    # 行为决策阈值。
    front_trigger_dist: float = 45.0   # 前车距离 < 此值触发变道意愿
    lane_change_gap: float = 22.0      # 相邻车道前后所需净空
    lateral_transition_time: float = 2.5
    # MPC 跟踪器(默认值对齐原 cortado_highway_agent.AgentConfig)。
    mpc_dt: float = 0.1
    mpc_horizon_steps: int = 15
    mpc_speed_margin: float = 0.5
    mpc_position_gain: float = 0.15
    mpc_speed_gain: float = 2.0
    mpc_heading_gain: float = 2.5
    mpc_lookahead_time: float = 1.0
    mpc_max_steering_rate: float = 2.0
    replan_every: int = 1
    # 统一 CBF 后处理(四方共用,只用障碍 footprint 做纵向急刹,不喂走廊墙)。
    cbf_enabled: bool = True
    cbf_alpha_1: float = 2.0
    cbf_alpha_2: float = 2.0
    cbf_inflation: tuple = (1.0, 0.5)


@dataclass
class AgentDebug:
    """单步调试信息(闭环 benchmark 逐帧采集)。"""
    status: str = "init"
    n_obstacles: int = 0
    target_lane_y: float = 0.0
    reference_pts: int = 0
    tracking_error: float = float("inf")
    accel: float = 0.0
    steering: float = 0.0
    plan_fail: bool = False


class HighwayPlannerAgent:
    """规划-跟踪闭环 agent 基类。子类只实现 plan_reference()(+ 可选 on_plan_fail)。"""

    def __init__(self, cortado, config: BaseAgentConfig, forward_direction=(1.0, 0.0)):
        self.c = cortado
        self.cfg = config
        self.forward = np.asarray(forward_direction, dtype=float)
        self.forward /= np.linalg.norm(self.forward)
        self.debug = AgentDebug()

        # 共用 MPC 跟踪器(绝对系物理时间轨迹 → 阿克曼控制)。
        mo = cortado.AckermannMpcOptions()
        mo.dt = config.mpc_dt
        mo.horizon_steps = config.mpc_horizon_steps
        mo.wheelbase = WHEELBASE
        mo.max_speed = config.cruise_speed + config.mpc_speed_margin
        mo.min_speed = 0.0
        mo.max_acceleration = ACCEL_RANGE[1]
        mo.max_deceleration = -ACCEL_RANGE[0]
        mo.max_steering = STEER_RANGE[1]
        mo.max_steering_rate = config.mpc_max_steering_rate
        mo.reference_speed = config.cruise_speed
        mo.position_gain = config.mpc_position_gain
        mo.speed_gain = config.mpc_speed_gain
        mo.heading_gain = config.mpc_heading_gain
        mo.lookahead_time = config.mpc_lookahead_time
        mo.forward_direction = self.forward.copy()
        self.mpc = cortado.AckermannMpc(mo)

        # 统一控制域 CBF(四方共用后处理)。只用障碍 footprint 做纵向急刹,不喂走廊墙
        # —— 后处理对四方 100% 一致,碰撞率差异全来自规划层轨迹。
        co = cortado.CbfOptions()
        co.model = cortado.DynamicsModel.ACKERMANN_KINEMATIC
        co.dt = config.mpc_dt
        co.wheelbase = WHEELBASE
        co.alpha_1 = config.cbf_alpha_1
        co.alpha_2 = config.cbf_alpha_2
        co.max_acceleration = ACCEL_RANGE[1]
        co.max_deceleration = -ACCEL_RANGE[0]
        co.max_steering = STEER_RANGE[1]
        co.max_steering_rate = config.mpc_max_steering_rate
        self.cbf = cortado.CbfFilter(co)

        # 闭环状态。
        self._steering = 0.0
        self._step = 0
        self._prev_t = None
        self._prev_reference = None
        self._committed_lane = None
        self._prev_target_lateral = None
        # 规划退化标志:子类在"无解 fallback"(QP 退化贴种子/全候选碰撞硬选/VO 全锥内急减速)
        # 时置 True。即使仍返回一条轨迹,本帧也计入规划失败 —— 跨方法对等口径(方案1)。
        self._planner_degraded = False

    # ---- 感知 -------------------------------------------------------------
    def _extract_obstacles(self, obs, ego_pos):
        """HighwayEnv Kinematics 观测(绝对坐标) → 时空动态障碍。
        features: [presence, x, y, vx, vy, heading]，首行自车。仅纳入前向感知范围内。"""
        obstacles = []
        for row in obs:
            if row[0] < 0.5:
                continue
            x, y, vx, vy = float(row[1]), float(row[2]), float(row[3]), float(row[4])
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

    # ---- 车道几何 / 行为决策 ----------------------------------------------
    def _nearest_lane_y(self, y):
        return min(self.cfg.lane_ys, key=lambda ly: abs(ly - y))

    def _lane_index(self, y):
        return int(np.argmin([abs(ly - y) for ly in self.cfg.lane_ys]))

    def _gap_ahead(self, obstacles, ego_pos, lane_y):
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

    def decide_maneuver(self, obstacles, ego_pos, ego_speed):
        """通用变道决策(四方共用,无规划器偏向):前车受阻→扫全车道找最开阔者→朝它迈
        一格(相邻道作跳板)→后方净空安全才承诺。带承诺迟滞防方向抖动。

        与 cortado_highway_agent.decide_maneuver 同启发式,但**去掉 Cortado 可行性闸**
        (原版朝跳板道 plan 成功才承诺,会偏向 Cortado)。四方面对同一行为决策。
        """
        cur_y = self._nearest_lane_y(ego_pos[1])
        cur_idx = self._lane_index(ego_pos[1])
        if self._committed_lane is not None:
            if abs(ego_pos[1] - self._committed_lane) > 0.4:
                return self._committed_lane
            self._committed_lane = None
        front = self._gap_ahead(obstacles, ego_pos, cur_y)
        if front >= self.cfg.front_trigger_dist:
            return cur_y
        clearance = {i: self._gap_ahead(obstacles, ego_pos, self.cfg.lane_ys[i])
                     for i in range(len(self.cfg.lane_ys))}
        best_idx = max(clearance, key=lambda i: clearance[i])
        if clearance[best_idx] <= front + 5.0 or best_idx == cur_idx:
            return cur_y
        step_idx = cur_idx + (1 if best_idx > cur_idx else -1)
        step_y = self.cfg.lane_ys[step_idx]
        if self._gap_behind(obstacles, ego_pos, step_y) < self.cfg.lane_change_gap:
            return cur_y
        self._committed_lane = step_y
        return step_y

    # ---- MPC 跟踪 + 动作 --------------------------------------------------
    def _mpc_nominal(self, ego_pos, ego_speed, ego_heading, reference):
        """用共用 MPC 跟踪 reference,返回标称控制 (accel, steering_rate)。失败返回 None。"""
        st = self.c.MpcAckermannState()
        st.x = float(ego_pos[0]); st.y = float(ego_pos[1])
        st.heading = float(ego_heading); st.speed = float(ego_speed)
        st.steering = float(self._steering)
        r = self.mpc.solve(st, reference)
        if str(r.status) != "SolveStatus.SUCCESS" or len(r.trajectory.controls) == 0:
            return None
        self.debug.tracking_error = float(r.tracking_error)
        c0 = r.trajectory.controls[0]
        return float(c0.acceleration), float(c0.steering_rate)

    def _gate_accel(self, accel, ego_speed):
        """速度门控:达巡航仍想加速时收住,压住纯追踪 lookahead 的系统性超速。"""
        vmax = self.cfg.cruise_speed
        if ego_speed >= vmax and accel > 0.0:
            return min(accel, -2.0 * (ego_speed - vmax))
        return accel

    @staticmethod
    def _normalize(accel, steering):
        a = np.clip(accel, *ACCEL_RANGE) / ACCEL_RANGE[1]
        s = np.clip(steering, *STEER_RANGE) / STEER_RANGE[1]
        return np.array([a, s], dtype=np.float32)

    def _emit(self, accel, steering_rate, ego_speed):
        """门控加速度 → 积分转向率到转向角 → 归一化成 HighwayEnv 动作。"""
        accel = self._gate_accel(accel, ego_speed)
        self._steering = float(np.clip(
            self._steering + steering_rate * self.cfg.mpc_dt, *STEER_RANGE))
        self.debug.accel = accel
        self.debug.steering = self._steering
        return self._normalize(accel, self._steering)

    # ---- 子类钩子 ---------------------------------------------------------
    def plan_reference(self, obs, obstacles, ego_pos, ego_speed,
                       target_lateral, roll_dt, t):
        """【子类必填】规划一条绝对系带时刻 reference(gcs.Trajectory,供 MPC 跟踪)。
        成功返回 reference;失败返回 None(交由 on_plan_fail / 续用上一帧)。"""
        raise NotImplementedError

    def on_plan_fail(self, ego_pos, ego_speed):
        """【子类选填】规划失败时的兜底 reference。基类默认:无兜底(返回 None,
        act 会续用上一帧 reference;若也没有则原地保速)。Cortado 重写为影子刹车。"""
        return None

    def post_control(self, ego_pos, ego_speed, ego_heading, accel, steering_rate,
                     obstacles, t):
        """统一 CBF 后处理(四方共用):只用前方路径带内障碍 footprint 做纵向急刹,不喂
        走廊墙。只采纳 CBF 的纵向减速、转向交还 MPC(动态障碍无路面拓扑,给转向权会甩出
        车道)。后处理对四方完全一致,碰撞率差异全来自规划层轨迹。"""
        if not self.cfg.cbf_enabled:
            return accel, steering_rate
        # 只喂 ego 路径带(当前道 + 正在变入的目标道)内的前方障碍。
        lateral = np.array([-self.forward[1], self.forward[0]])
        centers = [float(ego_pos @ lateral)]
        if self._committed_lane is not None:
            centers.append(float(self._committed_lane) * float(lateral[1]))
        band = self.cfg.lane_width * 0.6
        infl = np.asarray(self.cfg.cbf_inflation, dtype=float)
        footprints = []
        for o in obstacles:
            p = np.asarray(o.position, dtype=float)
            if (p - ego_pos) @ self.forward <= 0.0:
                continue
            if min(abs(float(p @ lateral) - cc) for cc in centers) > band:
                continue
            footprints.append(o.footprint_at(0.0, 0.0, infl))
        self.cbf.set_obstacles(footprints)
        self.cbf.clear_spacetime_walls()       # 统一不喂墙
        st = self.c.AckermannRobotState()
        st.x = float(ego_pos[0]); st.y = float(ego_pos[1])
        st.heading = float(ego_heading); st.speed = float(ego_speed)
        st.steering = float(self._steering)
        nom = self.c.AckermannControl()
        nom.acceleration = float(accel); nom.steering_rate = float(steering_rate)
        r = self.cbf.filter_ackermann(st, nom, 0.0)
        return float(r.control.acceleration), steering_rate

    # ---- 主流程(Template Method) ----------------------------------------
    def act(self, obs, ego_vehicle, t):
        """单步:感知 → 行为决策 → 规划(钩子) → MPC 跟踪 → 后处理(钩子) → 动作。"""
        ego_pos = np.asarray(ego_vehicle.position, dtype=float)
        ego_speed = float(ego_vehicle.speed)
        ego_heading = float(ego_vehicle.heading)

        obstacles = self._extract_obstacles(obs, ego_pos)
        self.debug.n_obstacles = len(obstacles)

        target_lateral = self.decide_maneuver(obstacles, ego_pos, ego_speed)
        self.debug.target_lane_y = target_lateral
        # 拓扑指令切换时打破热启动(强制朝新目标重规划)。
        if (self._prev_target_lateral is not None
                and abs(target_lateral - self._prev_target_lateral) > 1e-3):
            self._prev_reference = None
        self._prev_target_lateral = target_lateral

        roll_dt = self.cfg.mpc_dt if self._prev_t is None else max(t - self._prev_t, 0.0)
        self._prev_t = t

        need_replan = (self._step % max(1, self.cfg.replan_every) == 0
                       or self._prev_reference is None)
        if need_replan:
            self._planner_degraded = False     # 子类在 plan_reference 内 fallback 时置 True
            ref = self.plan_reference(obs, obstacles, ego_pos, ego_speed,
                                      target_lateral, roll_dt, t)
            degraded = self._planner_degraded
            if ref is not None:
                self._prev_reference = ref
                self.debug.reference_pts = len(ref.points)
                # 退化轨迹仍交 MPC 跟踪(baseline 无影子兜底),但本帧计为规划失败。
                self.debug.plan_fail = degraded
                self.debug.status = "plan-degraded" if degraded else "plan-ok"
            else:
                self.debug.status = "plan-fail"
                self.debug.plan_fail = True
        self._step += 1

        # 取本帧 reference:成功用新的,失败先试子类兜底,再续用上一帧。
        # 注:degraded(ref 非 None)时 reference 已是退化轨迹;on_plan_fail 仅 baseline 返回
        # None(不兜底)、Cortado 在真·无解(ref None)时返回影子刹车。
        reference = self._prev_reference
        if self.debug.plan_fail:
            fb = self.on_plan_fail(ego_pos, ego_speed)
            if fb is not None:
                reference = fb

        nominal = None
        if reference is not None:
            nominal = self._mpc_nominal(ego_pos, ego_speed, ego_heading, reference)
        if nominal is None:
            # 无可跟踪参考/跟踪失败:保速直行(baseline 最朴素兜底)。
            accel, steering_rate = 0.0, 0.0
            self.debug.status = self.debug.status + "|track-fail"
        else:
            accel, steering_rate = nominal

        accel, steering_rate = self.post_control(
            ego_pos, ego_speed, ego_heading, accel, steering_rate, obstacles, t)
        return self._emit(accel, steering_rate, ego_speed)
