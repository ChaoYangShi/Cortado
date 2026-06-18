#!/usr/bin/env python3
"""在 HighwayEnv 上用 Cortado 时空规划-MPC 跟踪驱动自车。

    .venv-drake/bin/python scripts/run_highway_cortado.py --env highway-v0 --out /tmp/highway.gif
    .venv-drake/bin/python scripts/run_highway_cortado.py --env merge-v0   --out /tmp/merge.gif

加 --show 打开实时窗口（需要可用显示）；默认 headless 渲染导出 GIF。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "scripts"))

from _common import setup_logger  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

log = setup_logger("run_highway_cortado")


def _patch_merge_reward() -> None:
    """merge-v0 的 _rewards 写死了离散动作（action in [0,2]），连续动作下会抛
    ValueError。这里安全绕过：连续控制没有"变道动作"语义，该项记 0。"""
    from highway_env.envs.merge_env import MergeEnv
    from highway_env import utils
    from highway_env.vehicle.controller import ControlledVehicle

    def _rewards(self, action):
        scaled_speed = utils.lmap(self.vehicle.speed, self.config["reward_speed_range"], [0, 1])
        is_lane_change = bool(np.ravel(action).size == 1 and int(np.ravel(action)[0]) in (0, 2))
        return {
            "collision_reward": self.vehicle.crashed,
            "right_lane_reward": self.vehicle.lane_index[2] / 1,
            "high_speed_reward": scaled_speed,
            "lane_change_reward": is_lane_change,
            "merging_speed_reward": sum(
                (v.target_speed - v.speed) / v.target_speed
                for v in self.road.vehicles
                if v.lane_index == ("b", "c", 2) and isinstance(v, ControlledVehicle)
            ),
        }

    MergeEnv._rewards = _rewards


# 各场景的环境配置与适配器参数。
SCENARIOS = {
    "highway-v0": dict(
        lane_ys=(0.0, 4.0, 8.0, 12.0),
        env_config={
            "lanes_count": 4,
            "vehicles_count": 40,
            "duration": 40,
            "policy_frequency": 10,
            "simulation_frequency": 15,
        },
    ),
    "merge-v0": dict(
        lane_ys=(0.0, 4.0),
        env_config={
            "policy_frequency": 10,
            "simulation_frequency": 15,
        },
    ),
}


def _make_env(env_id: str, show: bool):
    import gymnasium as gym
    import highway_env  # noqa: F401  触发环境注册

    scenario = SCENARIOS[env_id]
    config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 10,
            "features": ["presence", "x", "y", "vx", "vy", "heading"],
            "absolute": True,
            "normalize": False,
            "see_behind": True,
            "order": "sorted",
        },
        "action": {"type": "ContinuousAction", "longitudinal": True, "lateral": True},
        "screen_width": 900,
        "screen_height": 220,
        "scaling": 4.0,
        "show_trajectories": False,
        # 离屏渲染：跳过 display.set_mode()，无需真实窗口即可 rgb_array 出图。
        # 注意不能设 SDL_VIDEODRIVER=dummy——highway_env 检测到该值会直接禁用
        # 渲染（graphics.py: enabled=False），导致出全黑帧。
        "offscreen_rendering": True,
    }
    config.update(scenario["env_config"])
    render_mode = "human" if show else "rgb_array"
    return gym.make(env_id, render_mode=render_mode, config=config)


def _build_agent(cortado, env_id: str, policy_freq: float, cruise_speed: float = 20.0):
    from cortado_highway_agent import AgentConfig, CortadoHighwayAgent

    scenario = SCENARIOS[env_id]
    cfg = AgentConfig(
        lane_ys=scenario["lane_ys"],
        cruise_speed=cruise_speed,
        replan_every=1,
    )
    return CortadoHighwayAgent(cortado, cfg, forward_direction=(1.0, 0.0)), 1.0 / policy_freq


def _save_gif(frames, out_path: Path, dt: float) -> None:
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(f) for f in frames]
    duration_ms = max(20, int(dt * 1000))
    images[0].save(
        out_path, save_all=True, append_images=images[1:],
        duration=duration_ms, loop=0,
    )
    log.success(f"saved {len(frames)} frames -> {out_path}")


def run(args) -> int:
    from cortado_highway_agent import load_pycortado

    if args.env == "merge-v0":
        _patch_merge_reward()

    cortado = load_pycortado()
    env = _make_env(args.env, args.show)
    policy_freq = SCENARIOS[args.env]["env_config"].get("policy_frequency", 5)
    agent, dt = _build_agent(cortado, args.env, policy_freq, args.cruise)

    obs, _ = env.reset(seed=args.seed)
    unwrapped = env.unwrapped
    frames = []
    t = 0.0
    collided = False

    for step in tqdm(range(args.steps), desc=f"rollout {args.env}",
                     dynamic_ncols=True):
        action = agent.act(np.asarray(obs, dtype=float), unwrapped.vehicle, t)
        obs, reward, terminated, truncated, info = env.step(action)
        t += dt

        d = agent.debug
        if step % args.log_every == 0:
            log.info(
                f"step {step:3d} t={t:5.2f} {d.status:18s} "
                f"lane_y={d.target_lane_y:4.1f} {'WARM' if d.warm else 'cold'} "
                f"obs={d.n_obstacles} trkerr={d.tracking_error:6.2f} "
                f"a={d.accel:+.2f} steer={np.degrees(d.steering):+5.1f}deg "
                f"v={unwrapped.vehicle.speed:5.2f} r={float(reward):.2f}"
            )

        if not args.show:
            frames.append(env.render())

        if unwrapped.vehicle.crashed:
            collided = True
            log.warning(f"!! collision at step {step}")
            break
        if terminated or truncated:
            log.info(f"episode end at step {step} (term={terminated} trunc={truncated})")
            break

    env.close()
    log.info(f"done: steps={step + 1} collided={collided} final_v={unwrapped.vehicle.speed:.2f}")

    if not args.show and frames:
        _save_gif(frames, args.out, dt)
    return 0


def _parse_args():
    p = argparse.ArgumentParser(description="Run Cortado spacetime planner on HighwayEnv")
    p.add_argument("--env", choices=list(SCENARIOS), default="highway-v0")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--cruise", type=float, default=20.0, help="期望巡航车速 m/s")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--show", action="store_true", help="实时窗口（需可用显示）")
    p.add_argument("--log-every", type=int, default=5)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.show:
        # 不设 SDL_VIDEODRIVER=dummy：highway_env 会据此禁用渲染出全黑帧。
        # 离屏渲染由 env config 的 offscreen_rendering 处理。
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    if args.out is None:
        args.out = Path(f"/tmp/cortado_{args.env.replace('-', '_')}.gif")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
