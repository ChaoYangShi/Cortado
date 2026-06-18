#!/usr/bin/env python3
"""四方闭环可视化:同一 seed/场景,四方法各跑一个 episode 并录制 GIF,直观对比行为。

用法:
    .venv-drake/bin/python scripts/visualize_baselines_closed_loop.py --env highway-v0 --seed 0
出:/tmp/closed_loop_<env>_<method>.gif × 4,以及每方法的 完成/碰撞/到终点 文本结论。

到终点判定:用环境自身的 terminated(未碰撞而终止=到达终点/通过匝道)。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))

from run_highway_cortado import _make_env, SCENARIOS, _patch_merge_reward, _save_gif  # noqa: E402
from cortado_highway_agent import load_pycortado                # noqa: E402
from cortado_agent import CortadoAgent, CortadoConfig           # noqa: E402
from frenet_agent import FrenetAgent                            # noqa: E402
from nlvo_agent import NlvoAgent                                # noqa: E402
from ssc_agent import SscAgent                                  # noqa: E402
from highway_agent_base import BaseAgentConfig                  # noqa: E402

cortado = load_pycortado()
_patch_merge_reward()


def make_agent(name, lanes, cruise):
    if name == "Cortado":
        return CortadoAgent(cortado, CortadoConfig(lane_ys=lanes, cruise_speed=cruise,
                                                   replan_every=1))
    cfg = BaseAgentConfig(lane_ys=lanes, cruise_speed=cruise, replan_every=1)
    return {"SSC": SscAgent, "Frenet": FrenetAgent, "NLVO": NlvoAgent}[name](cortado, cfg)


def run_record(name, env_id, seed, cruise, vehicles, max_steps=400):
    sc = SCENARIOS[env_id]
    sc["env_config"]["vehicles_count"] = vehicles
    env = _make_env(env_id, show=False)
    pf = sc["env_config"].get("policy_frequency", 10)
    dt = 1.0 / pf
    agent = make_agent(name, sc["lane_ys"], cruise)
    obs, _ = env.reset(seed=seed)
    uw = env.unwrapped
    t = 0.0
    frames = []
    speeds = []
    crashed = reached = False
    steps = 0
    for step in range(max_steps):
        a = agent.act(np.asarray(obs, dtype=float), uw.vehicle, t)
        obs, _, terminated, truncated, _ = env.step(a)
        t += dt; steps = step + 1
        speeds.append(float(uw.vehicle.speed))
        frames.append(env.render())
        if uw.vehicle.crashed:
            crashed = True; break
        if terminated:        # 未碰撞而 terminated = 到达终点(merge 过匝道 / highway 不会触发)
            reached = True; break
        if truncated:         # 时限到(highway 跑满)
            break
    env.close()
    final_x = float(uw.vehicle.position[0])
    return {
        "frames": frames, "dt": dt, "crashed": crashed, "reached": reached,
        "steps": steps, "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "final_x": final_x,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", default="highway-v0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cruise", type=float, default=25.0)
    p.add_argument("--outdir", default="/tmp")
    args = p.parse_args()
    vehicles = {"merge-v0": 30}.get(args.env, 40)

    print(f"四方可视化: env={args.env} seed={args.seed} cruise={args.cruise} 车流={vehicles}\n")
    print(f"{'方法':8s} {'结果':>6s} {'步数':>4s} {'均速':>5s} {'终点x':>6s}  GIF")
    for name in ["Cortado", "SSC", "Frenet", "NLVO"]:
        r = run_record(name, args.env, args.seed, args.cruise, vehicles)
        out = Path(args.outdir) / f"closed_loop_{args.env}_{name}.gif"
        if r["frames"]:
            _save_gif(r["frames"], out, r["dt"])
        result = "撞车" if r["crashed"] else ("到终点" if r["reached"] else "跑满时限")
        print(f"{name:8s} {result:>6s} {r['steps']:>4d} {r['mean_speed']:>5.1f} "
              f"{r['final_x']:>6.0f}  {out}")


if __name__ == "__main__":
    main()
