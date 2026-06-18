#!/usr/bin/env python3
"""HighwayEnv 闭环四方对照 benchmark(Cortado / SSC / Frenet / NLVO)。

四方在同一 HighwayEnv 反应式车流(IDM/MOBIL)里跑多 seed 完整 episode,同一中立行为决策
(基类 decide_maneuver),只规划层不同。对齐 SSC 论文的闭环范式(频繁重规划 + 完整系统),
统计闭环动态指标:碰撞率 / 完成率 / 通行效率 / jerk 平滑度 / 变道次数 / 急刹 / 求解耗时。

回答核心问题(见记忆 cortado-baseline-comparison):闭环 + 纵向退让生效后,Cortado 相对系
走廊在交互车流中的竞争力 —— 是否如预期追上/超过自由调纵向的 Frenet。

必须用 .venv-drake/bin/python scripts/benchmark_baselines_closed_loop.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))

from run_highway_cortado import _make_env, SCENARIOS, _patch_merge_reward  # noqa: E402
from cortado_highway_agent import load_pycortado              # noqa: E402
from cortado_agent import CortadoAgent, CortadoConfig         # noqa: E402
from frenet_agent import FrenetAgent                          # noqa: E402
from nlvo_agent import NlvoAgent                              # noqa: E402
from ssc_agent import SscAgent                                # noqa: E402
from highway_agent_base import BaseAgentConfig                # noqa: E402
from _common import add_jobs_arg, parallel_map, setup_logger  # noqa: E402

log = setup_logger("benchmark_baselines_closed_loop")

cortado = load_pycortado()
_patch_merge_reward()   # merge-v0 _rewards 连续动作 bug 绕过(幂等);fork 前调,子进程继承
METHOD_ORDER = ["Cortado", "SSC", "Frenet", "NLVO"]


def build_agent(name, env_id, cruise):
    sc = SCENARIOS[env_id]
    lanes = sc["lane_ys"]
    if name == "Cortado":
        return CortadoAgent(cortado, CortadoConfig(lane_ys=lanes, cruise_speed=cruise,
                                                   replan_every=1))
    cfg = BaseAgentConfig(lane_ys=lanes, cruise_speed=cruise, replan_every=1)
    return {"SSC": SscAgent, "Frenet": FrenetAgent, "NLVO": NlvoAgent}[name](cortado, cfg)


# 变道压力场景:保持标准密度(不加密,留出相邻车道变道空间),只把 ego 前方同车道的慢车
# target_speed 压低,制造"前车挡路但旁道有空间"的格局 —— 迫使频繁变道,考验变道决策/执行质量
# (而非把所有车道堵死逼出缓行)。降速不加密是关键:加密会填满旁道、退化成缓行等待。
HARD_SLOW_SPEED = 12.0        # 被压低的慢车目标速度 (m/s),与 cruise=25 形成 ~13m/s 相对速度
HARD_SLOW_RANGE = 100.0       # ego 前方多远内、且与 ego 同车道的车纳入压速(米)
HARD_LANE_TOL = 2.0           # 与 ego 横向距离 < 此值视为"同车道前车"(挡路者)


def _inject_hard_scenario(uw):
    """reset 后把 ego 前方**同车道**的慢车压低 target_speed,制造变道压力(旁道留空间)。"""
    ego = uw.vehicle
    ego_x = float(ego.position[0])
    ego_y = float(ego.position[1])
    cand = [v for v in uw.road.vehicles if v is not ego
            and hasattr(v, "target_speed")
            and 0.0 < float(v.position[0]) - ego_x < HARD_SLOW_RANGE
            and abs(float(v.position[1]) - ego_y) < HARD_LANE_TOL]   # 仅同车道前车
    for v in cand:
        v.target_speed = HARD_SLOW_SPEED


def run_episode(name, env_id, seed, cruise, max_steps=400, hard=False):
    env = _make_env(env_id, show=False)
    pf = SCENARIOS[env_id]["env_config"].get("policy_frequency", 10)
    dt = 1.0 / pf
    agent = build_agent(name, env_id, cruise)

    obs, _ = env.reset(seed=seed)
    uw = env.unwrapped
    if hard:
        _inject_hard_scenario(uw)
    t = 0.0
    speeds, accels, solve_ms = [], [], []
    planfail_n = hardbrake_n = 0
    crashed = False
    reached = False
    steps = 0
    prev_a = 0.0
    # 变道追踪:decide_maneuver 目标车道切换=发起一次变道;ego 横向到达目标±0.5m=成功。
    lc_initiated = lc_succeeded = 0
    pending_target = None      # 当前未完成的变道目标 y(None=无进行中变道)
    prev_target = None

    for step in range(max_steps):
        t0 = perf_counter()
        action = agent.act(np.asarray(obs, dtype=float), uw.vehicle, t)
        solve_ms.append((perf_counter() - t0) * 1e3)
        obs, _, terminated, truncated, _ = env.step(action)
        t += dt
        steps = step + 1

        d = agent.debug
        speeds.append(float(uw.vehicle.speed))
        accels.append(d.accel)
        planfail_n += int(getattr(d, "plan_fail", not d.status.startswith("plan-ok")))
        if d.accel < -3.0 or abs(d.accel - prev_a) > 4.0:
            hardbrake_n += 1
        prev_a = d.accel

        # 变道发起检测:目标车道 y 相对当前 ego 车道有切换(且与上一帧目标不同)。
        ego_y = float(uw.vehicle.position[1])
        ty = float(d.target_lane_y)
        if prev_target is not None and abs(ty - prev_target) > 0.1:
            # 新目标 ≠ 当前 ego 所在(差>1m 才算真变道,排除回正微调)。
            if abs(ty - ego_y) > 1.0:
                lc_initiated += 1
                pending_target = ty
        prev_target = ty
        # 变道完成检测:ego 横向到达进行中目标 ±0.5m。
        if pending_target is not None and abs(ego_y - pending_target) <= 0.5:
            lc_succeeded += 1
            pending_target = None

        if uw.vehicle.crashed:
            crashed = True
            break
        if terminated:        # 未碰撞而终止 = 到达终点(merge 过匝道;highway 无此触发)
            reached = True
            break
        if truncated:         # 时限到(highway 跑满 duration)
            break
    env.close()

    # jerk:加速度差分(纵向)。
    acc = np.asarray(accels)
    jerk = float(np.mean(np.abs(np.diff(acc)) / dt)) if len(acc) > 1 else 0.0
    mean_speed = float(np.mean(speeds)) if speeds else 0.0
    # 完成判据:不撞,且(到达终点 reached)或(跑满时限且真在前进)。merge 用 reached
    # (过匝道才算成功);highway 无终点、用"跑满时限+均速≥半巡航"(排除停住伪完成)。
    completed = int(not crashed and (reached or
                    (steps >= max_steps - 1 and mean_speed >= 0.5 * cruise)))
    # 低速占比:速度<巡航40%的帧占比,量化"龟速避撞"程度。
    slow_frac = float(np.mean(np.asarray(speeds) < 0.4 * cruise)) if speeds else 0.0
    final_x = float(uw.vehicle.position[0])
    return {
        "method": name, "seed": seed, "crashed": int(crashed),
        "reached": int(reached), "steps": steps,
        "completed": completed,
        "mean_speed": mean_speed,
        "slow_frac": slow_frac,
        "final_x": final_x,
        "lc_initiated": lc_initiated,
        "lc_succeeded": lc_succeeded,
        "planfail_frac": planfail_n / max(steps, 1),
        "hardbrake_per_ep": hardbrake_n,
        "mean_jerk": jerk,
        "solve_p50_ms": float(np.percentile(solve_ms, 50)) if solve_ms else 0.0,
    }


def aggregate(rows, method):
    sub = [r for r in rows if r["method"] == method]
    if not sub:
        return None
    n = len(sub)
    tot_init = sum(r["lc_initiated"] for r in sub)
    tot_succ = sum(r["lc_succeeded"] for r in sub)
    return {
        "n": n,
        "collision_rate": np.mean([r["crashed"] for r in sub]),
        "completion_rate": np.mean([r["completed"] for r in sub]),
        "mean_speed": np.mean([r["mean_speed"] for r in sub]),
        "slow_frac": np.mean([r["slow_frac"] for r in sub]),
        "final_x": np.mean([r["final_x"] for r in sub]),
        "lc_initiated": tot_init / n,                         # 每 episode 平均发起变道次数
        "lc_success_rate": (tot_succ / tot_init) if tot_init else float("nan"),  # 变道成功率
        "mean_jerk": np.mean([r["mean_jerk"] for r in sub]),
        "hardbrake": np.mean([r["hardbrake_per_ep"] for r in sub]),
        "planfail_frac": np.mean([r["planfail_frac"] for r in sub]),
        "solve_p50_ms": np.median([r["solve_p50_ms"] for r in sub]),
    }


def make_plots(outdir, rows, env_id):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Cortado": "#2a9d8f", "SSC": "#e76f51", "Frenet": "#e9c46a", "NLVO": "#8d99ae"}
    aggs = {m: aggregate(rows, m) for m in METHOD_ORDER}
    x = np.arange(len(METHOD_ORDER))
    cols = [colors[m] for m in METHOD_ORDER]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    # 主面板=规划层质量四联(碰撞率被 CBF 拉平,不作主指标)。
    panels = [("planfail_frac", "规划失败率 (越低越好)"),
              ("solve_p50_ms", "求解耗时 p50 ms (越低越好)"),
              ("lc_success_rate", "变道成功率 (越高越好)"),
              ("mean_jerk", "jerk (越低越平滑)")]
    for j, (key, title) in enumerate(panels):
        vals = [(aggs[m][key] if aggs[m] else 0) for m in METHOD_ORDER]
        vals = [0.0 if (v is None or v != v) else v for v in vals]   # nan/None → 0
        ax[j].bar(x, vals, color=cols)
        ax[j].set_xticks(x); ax[j].set_xticklabels(METHOD_ORDER, fontsize=8)
        ax[j].set_title(title, fontsize=10)
        for xi, v in enumerate(vals):
            ax[j].text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        if key == "solve_p50_ms":
            ax[j].set_yscale("log")
    fig.suptitle(f"HighwayEnv 闭环规划层对照 ({env_id}, 四方共用 MPC+CBF 后端)", fontsize=12)
    fig.tight_layout()
    p = outdir / f"baselines_closed_loop_{env_id}.png"
    fig.savefig(p, dpi=130)
    log.success(f"图已保存: {p}")


def _episode_worker(args):
    """并行 worker：(name, env_id, seed, cruise, vehicles_count, density, hard) → 统计 dict。"""
    name, env_id, seed, cruise, vehicles_count, density, hard = args
    SCENARIOS[env_id]["env_config"]["vehicles_count"] = vehicles_count
    SCENARIOS[env_id]["env_config"]["vehicles_density"] = density
    return run_episode(name, env_id, seed, cruise, hard=hard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n_ep", type=int, nargs="?", default=15,
                        help="每个方法跑的 seed 数")
    parser.add_argument("env_id", nargs="?", default="highway-v0",
                        help="HighwayEnv 环境 id")
    add_jobs_arg(parser, help_extra=" episode 独立可并行；solve_p50_ms 在并行 CPU 争用下"
                                    "偏高，行为指标(碰撞/完成/速度/jerk)不受影响。")
    parser.add_argument("--hard", action="store_true",
                        help="变道压力场景:同车道前方慢车(高相对速度),旁道留空间,迫使频繁变道")
    args = parser.parse_args()
    n_ep = args.n_ep
    env_id = args.env_id
    cruise = 25.0            # 高速典型巡航速度
    # 车流密度按环境区分:merge 汇入场景更难,用较稀车流(30);highway 直道用 40。
    # 变道压力场景**不加密**(保持标准密度,留旁道变道空间),只注入同车道前方慢车。
    vehicles_count = {"merge-v0": 30}.get(env_id, 40)
    density = 1.0
    SCENARIOS[env_id]["env_config"]["vehicles_count"] = vehicles_count
    SCENARIOS[env_id]["env_config"]["vehicles_density"] = density
    outdir = Path(__file__).resolve().parents[1] / "benchmark" / "baselines_closed_loop"
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"{env_id}_hard" if args.hard else env_id

    mode = "变道压力(同车道前方慢车,旁道留空间)" if args.hard else "标准反应式车流"
    log.info(f"闭环四方对照: {n_ep} seeds × 4 方法, env={env_id} {mode}, cruise={cruise}")
    # 并行单元 = (方法, seed) 笛卡尔积，按 METHOD_ORDER 顺序铺开。
    payload = [(name, env_id, seed, cruise, vehicles_count, density, args.hard)
               for name in METHOD_ORDER for seed in range(n_ep)]
    results = parallel_map(_episode_worker, payload, jobs=args.jobs,
                           desc="四方闭环episode", log=log)
    all_rows = [r for r in results if r is not None]
    if not all_rows:
        log.error(f"所有 episode 均失败(env={env_id})——检查环境配置/patch。无产物。")
        return

    for name in METHOD_ORDER:
        a = aggregate(all_rows, name)
        if a is None:
            continue
        log.info(f"  [{name:8s}] 规划失败={a['planfail_frac']:.1%} 耗时={a['solve_p50_ms']:.1f}ms "
                 f"变道成功={a['lc_success_rate']:.2f}({a['lc_initiated']:.1f}次) "
                 f"jerk={a['mean_jerk']:.2f} 急刹={a['hardbrake']:.0f} "
                 f"速度={a['mean_speed']:.1f} 龟速={a['slow_frac']:.0%} "
                 f"距离={a['final_x']:.0f}m | 碰撞率={a['collision_rate']:.2f}(CBF兜底,见下注)")

    with open(outdir / f"baselines_closed_loop_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    make_plots(outdir, all_rows, tag)

    log.info(f"=== 闭环聚合 (N={n_ep} seeds/方法, env={env_id}, {'硬场景' if args.hard else '标准'}) ===")
    log.info("规划层质量对照(四方共用 MPC+CBF 后端,差异全来自规划层轨迹):")
    log.info(f"{'方法':8s} {'规划失败':>7s} {'耗时ms':>7s} {'变道率':>6s} {'jerk':>6s} "
             f"{'急刹':>5s} {'速度':>6s} {'龟速':>5s} {'距离m':>6s} {'碰撞率':>6s}")
    for m in METHOD_ORDER:
        a = aggregate(all_rows, m)
        if a is None:
            continue
        log.info(f"{m:8s} {a['planfail_frac']:>6.1%} {a['solve_p50_ms']:>7.1f} "
                 f"{a['lc_success_rate']:>6.2f} {a['mean_jerk']:>6.2f} {a['hardbrake']:>5.0f} "
                 f"{a['mean_speed']:>6.1f} {a['slow_frac']:>5.0%} {a['final_x']:>6.0f} "
                 f"{a['collision_rate']:>6.2f}")
    log.info(">> 主指标=规划失败率/耗时/变道成功率/jerk/急刹:Cortado 规划层优劣的直接证据。")
    log.warning(">> 碰撞率不可作规划层优劣依据:四方共用 CBF 安全后端,纵向急刹兜底拉平了"
                "端到端碰撞率(见记忆 cortado-closed-loop-baseline-results)。")


if __name__ == "__main__":
    main()
