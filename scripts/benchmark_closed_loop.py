#!/usr/bin/env python3
"""闭环 benchmark（验证 C3 安全 + 闭环鲁棒性）。

与开环单帧 benchmark 不同：这里跑完整 episode —— agent 每帧重规划→执行→车动→环境变→
再规划，他车是 highway-env 的 IDM/MOBIL 反应式车流（会对 ego 动作反应）。统计闭环指标：
碰撞率、存活步数、通行效率、shadow 兜底触发率、CBF 介入率、急刹次数、规划失败率。

并做 CBF on/off 对照，体现安全组件的贡献（C3）。无渲染，纯统计。
必须用 .venv-drake/bin/python scripts/benchmark_closed_loop.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_highway_cortado import _make_env, SCENARIOS
from cortado_highway_agent import AgentConfig, CortadoHighwayAgent, load_pycortado
from _common import add_jobs_arg, parallel_map, setup_logger  # noqa: E402

log = setup_logger("benchmark_closed_loop")

cortado = load_pycortado()


def build_agent(env_id, cruise, cbf_enabled):
    sc = SCENARIOS[env_id]
    cfg = AgentConfig(lane_ys=sc["lane_ys"], cruise_speed=cruise,
                      replan_every=1, cbf_enabled=cbf_enabled)
    return CortadoHighwayAgent(cortado, cfg, forward_direction=(1.0, 0.0))


def run_episode(env_id, seed, cruise, cbf_enabled, max_steps=400):
    env = _make_env(env_id, show=False)
    policy_freq = SCENARIOS[env_id]["env_config"].get("policy_frequency", 10)
    dt = 1.0 / policy_freq
    agent = build_agent(env_id, cruise, cbf_enabled)

    obs, _ = env.reset(seed=seed)
    uw = env.unwrapped
    t = 0.0
    speeds, trkerrs, accels = [], [], []
    shadow_n = cbf_n = planfail_n = hardbrake_n = 0
    min_barrier = float("inf")
    crashed = False
    steps = 0
    prev_a = 0.0

    for step in range(max_steps):
        action = agent.act(np.asarray(obs, dtype=float), uw.vehicle, t)
        obs, reward, terminated, truncated, info = env.step(action)
        t += dt
        steps = step + 1

        d = agent.debug
        speeds.append(float(uw.vehicle.speed))
        trkerrs.append(d.tracking_error if np.isfinite(d.tracking_error) else 0.0)
        accels.append(d.accel)
        shadow_n += int(d.shadow)
        cbf_n += int(d.cbf_active)
        planfail_n += int(not d.status.startswith("plan-ok"))   # 成功=plan-ok 开头
        if np.isfinite(d.cbf_barrier):
            min_barrier = min(min_barrier, d.cbf_barrier)
        if d.accel < -3.0 or abs(d.accel - prev_a) > 4.0:   # 急刹/急加
            hardbrake_n += 1
        prev_a = d.accel

        if uw.vehicle.crashed:
            crashed = True
            break
        if terminated or truncated:
            break
    env.close()

    return {
        "seed": seed, "cbf": int(cbf_enabled), "crashed": int(crashed),
        "steps": steps, "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "shadow_frac": shadow_n / max(steps, 1),
        "cbf_frac": cbf_n / max(steps, 1),
        "planfail_frac": planfail_n / max(steps, 1),
        "hardbrake_per_ep": hardbrake_n,
        "mean_trkerr": float(np.mean(trkerrs)) if trkerrs else 0.0,
        "min_barrier": min_barrier if np.isfinite(min_barrier) else -1.0,
    }


def aggregate(rows):
    if not rows:
        return {}
    n = len(rows)
    return {
        "n_episodes": n,
        "collision_rate": np.mean([r["crashed"] for r in rows]),
        "mean_steps": np.mean([r["steps"] for r in rows]),
        "mean_speed": np.mean([r["mean_speed"] for r in rows]),
        "shadow_frac": np.mean([r["shadow_frac"] for r in rows]),
        "cbf_frac": np.mean([r["cbf_frac"] for r in rows]),
        "planfail_frac": np.mean([r["planfail_frac"] for r in rows]),
        "hardbrake_per_ep": np.mean([r["hardbrake_per_ep"] for r in rows]),
        "mean_trkerr": np.mean([r["mean_trkerr"] for r in rows]),
    }


def _episode_worker(args):
    """并行 worker：(env_id, seed, cruise, cbf, vehicles_count) → episode 统计 dict。"""
    env_id, seed, cruise, cbf, vehicles_count = args
    SCENARIOS[env_id]["env_config"]["vehicles_count"] = vehicles_count
    return run_episode(env_id, seed, cruise, cbf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n_ep", type=int, nargs="?", default=15,
                        help="每个 CBF 设置跑的 episode 数")
    add_jobs_arg(parser, help_extra=" episode 完全独立，可放心并行；注意 solve_p50_ms 在"
                                    "并行 CPU 争用下偏高，行为指标(碰撞/存活/速度)不受影响。")
    args = parser.parse_args()
    n_ep = args.n_ep
    env_id = "highway-v0"
    cruise = 30.0   # 高速：cruise=30 才暴露撞车三因(超速/缺影子/缺CBF)，CBF on/off 才有区分
    # 加密车流让安全组件真正被触发（默认 40 太稀疏，cruise=20 轻松跑满）。
    vehicles_count = 60
    SCENARIOS[env_id]["env_config"]["vehicles_count"] = vehicles_count
    outdir = Path(__file__).resolve().parents[1] / "benchmark" / "closed_loop"
    outdir.mkdir(parents=True, exist_ok=True)

    log.info(f"闭环 benchmark: {n_ep} episodes × CBF(on/off), env={env_id} 反应式车流")
    # 并行单元 = (cbf, seed) 笛卡尔积；保持 CBF on 在前的输出顺序便于聚合对照。
    payload = [(env_id, seed, cruise, cbf, vehicles_count)
               for cbf in (True, False) for seed in range(n_ep)]
    results = parallel_map(_episode_worker, payload, jobs=args.jobs,
                           desc="闭环episode", log=log)
    all_rows = [r for r in results if r is not None]

    for cbf in (True, False):
        rows = [r for r in all_rows if r["cbf"] == int(cbf)]
        if not rows:
            continue
        for r in rows:
            log.info(f"  cbf={int(cbf)} seed={r['seed']:2d} crash={r['crashed']} "
                     f"steps={r['steps']:3d} v={r['mean_speed']:4.1f} "
                     f"shadow={r['shadow_frac']:.2f} cbf={r['cbf_frac']:.2f} "
                     f"brake={r['hardbrake_per_ep']}")
        agg = aggregate(rows)
        tag = "CBF on " if cbf else "CBF off"
        log.info(f"  >>> [{tag}] 碰撞率={agg['collision_rate']:.2f} "
                 f"存活步={agg['mean_steps']:.0f} 速度={agg['mean_speed']:.1f} "
                 f"shadow率={agg['shadow_frac']:.2f} 急刹/ep={agg['hardbrake_per_ep']:.1f}")

    with open(outdir / "closed_loop.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)

    on = aggregate([r for r in all_rows if r["cbf"]])
    off = aggregate([r for r in all_rows if not r["cbf"]])
    log.info("=== 闭环聚合（反应式车流, highway-v0）===")
    log.info(f"{'指标':18s} {'CBF on':>10s} {'CBF off':>10s}")
    for k, name in [("collision_rate","碰撞率"),("mean_steps","存活步"),
                    ("mean_speed","平均速度"),("shadow_frac","shadow率"),
                    ("hardbrake_per_ep","急刹/ep"),("planfail_frac","规划失败率")]:
        log.info(f"{name:18s} {on[k]:>10.3f} {off[k]:>10.3f}")
    if on["collision_rate"] <= off["collision_rate"]:
        log.success(f">> CBF 降低碰撞率: {off['collision_rate']:.2f} → "
                    f"{on['collision_rate']:.2f} (C3 安全贡献)")


if __name__ == "__main__":
    main()
