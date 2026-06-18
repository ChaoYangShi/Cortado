#!/usr/bin/env python3
"""Cortado 延迟分解 benchmark（验证 C2：实时性）。

实时基准：planning 层 = 100Hz(10ms 周期)，CBF 控制层 = 500Hz(2ms 周期)。
在真实 US-101 场景上测三层延迟（每项 warmup 后重复多次取 p50/p99/mean）：
  1. 端到端 SpacetimePlanner.plan   —— planning 层，对标 100Hz/10ms
  2. CorridorBuilder.build          —— 前端射线膨胀，最重模块
  3. CbfFilter.filter (单步)         —— 控制层，对标 500Hz/2ms

零外部依赖（不涉及 NLP/GCS 基线，那是对标项 4/5/10）。必须用 .venv-drake/bin/python。
"""

from __future__ import annotations

import argparse
import csv
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

import commonroad_adapter as A
import ablation_commonroad as AC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_jobs_arg, parallel_map, setup_logger  # noqa: E402

log = setup_logger("benchmark_latency")

c = A.c


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if "model name" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def timed(fn, repeat=300, warmup=30):
    """重复计时一个无参可调用，返回 (p50, p99, mean) 毫秒。"""
    for _ in range(warmup):
        fn()
    ts = np.empty(repeat)
    for i in range(repeat):
        t0 = perf_counter()
        fn()
        ts[i] = (perf_counter() - t0) * 1e3
    return float(np.percentile(ts, 50)), float(np.percentile(ts, 99)), float(ts.mean())


def planner_opts(scene):
    o = c.SpacetimePlannerOptions()
    o.corridor.horizon = AC.HORIZON
    o.corridor.slice_dt = AC.SLICE_DT
    o.corridor.t0 = 0.0
    o.corridor.reference_velocity = np.array([scene.ego_speed, 0.0])
    o.corridor.obstacle_inflation = np.array(AC.OBSTACLE_INFLATION)
    o.forward_direction = np.array([1.0, 0.0])
    o.retiming_iterations = 2
    o.time_allocation.max_speed = AC.max_speed_for(scene)
    o.time_allocation.reference_speed = max(scene.ego_speed, 1.0)
    return o


def make_ego(scene):
    eo = c.EgoPredictionOptions()
    eo.start_position = np.asarray(scene.ego_pos, dtype=float)
    eo.travel_direction = np.array([1.0, 0.0])
    eo.initial_speed = scene.ego_speed
    eo.t0 = 0.0
    eo.horizon = AC.HORIZON
    eo.dt = AC.SLICE_DT
    eo.command.target_lateral = float(scene.ego_pos[1])
    eo.command.lateral_transition_time = 2.5
    return c.predict_ego_kinematic(eo)


def bench_scene(scene):
    """对一个场景测三层延迟，返回 dict（各 (p50,p99,mean) ms）。"""
    opts = planner_opts(scene)
    ego = make_ego(scene)
    obstacles = scene.obstacles
    domain = scene.domain

    # 1. 端到端
    planner = c.SpacetimePlanner(opts)
    e2e = timed(lambda: planner.plan(ego, obstacles, domain))

    # 2. corridor 膨胀（前端最重）
    cb = c.CorridorBuilder(opts.corridor)
    corridor = timed(lambda: cb.build(ego, obstacles, domain))

    # 3. CBF 单步（500Hz 控制环）：在 ego 当前位姿上对名义控制做一次安全过滤
    cbf_opts = c.CbfOptions()
    cbf = c.CbfFilter(cbf_opts)
    cbf.set_obstacles([AC.obstacle_box_at(o, 0.0) for o in obstacles])
    st = c.RobotState()
    st.position = np.asarray(scene.ego_pos, dtype=float)
    st.velocity = np.array([scene.ego_speed, 0.0])
    nominal = np.array([0.0, 0.0])
    cbf_step = timed(lambda: cbf.filter(st, nominal), repeat=2000, warmup=100)

    return {"e2e": e2e, "corridor": corridor, "cbf": cbf_step}


def _scene_latency(xml_path):
    """并行 worker：从 XML 就地载入并测延迟 → CSV 行 tuple 或 None。"""
    try:
        s = A.load_scene(xml_path)
    except Exception:  # noqa: BLE001
        return None
    if s is None:
        return None
    r = bench_scene(s)
    return (s.name, r["e2e"][0], r["e2e"][1], r["e2e"][2],
            r["corridor"][0], r["corridor"][1],
            r["cbf"][0], r["cbf"][1], s.n_obstacles)


def main():
    import glob
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("limit", type=int, nargs="?", default=20,
                        help="测前 N 个场景")
    add_jobs_arg(
        parser, default=1,
        help_extra=" 本脚本测延迟，>1 会因 CPU 争用抬高所测 ms，使数字失真；"
                   "默认 1（串行，延迟可信）。")
    args = parser.parse_args()
    limit = args.limit
    if args.jobs and args.jobs > 1:
        log.warning(f"--jobs={args.jobs}>1：并行下 CPU 争用会抬高所测延迟，数字仅供参考。")
    outdir = Path(__file__).resolve().parents[1] / "benchmark" / "latency"
    outdir.mkdir(parents=True, exist_ok=True)

    cpu = cpu_name()
    log.info(f"CPU: {cpu}")
    log.info(f"测 {limit} 个 US-101 场景，每项重复多次取 p50/p99 ...")

    files = sorted(glob.glob(os.path.join(A.US101_DIR, "*.xml")))
    if limit:
        files = files[:limit]
    results = parallel_map(_scene_latency, files, jobs=args.jobs,
                           desc="延迟分解", log=log)
    rows = [r for r in results if r is not None]
    for r in rows:
        log.info(f"  {r[0]:22s} e2e p50={r[1]:.3f} p99={r[2]:.3f}ms  "
                 f"corridor p50={r[4]:.3f}ms  cbf p50={r[6]*1e3:.1f}us")

    if not rows:
        log.error("没读到场景")
        return

    with open(outdir / "latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "e2e_p50_ms", "e2e_p99_ms", "e2e_mean_ms",
                    "corridor_p50_ms", "corridor_p99_ms",
                    "cbf_p50_ms", "cbf_p99_ms", "n_obstacles"])
        w.writerows(rows)
    with open(outdir / "env.txt", "w") as f:
        f.write(f"CPU: {cpu}\n")
        f.write(f"scenes: {len(rows)} US-101\n")
        f.write(f"obstacle_inflation: {AC.OBSTACLE_INFLATION}\n")
        f.write(f"horizon: {AC.HORIZON}s, slice_dt: {AC.SLICE_DT}s\n")

    arr = np.array([(r[1], r[3], r[4], r[6]) for r in rows])  # e2e_p50,e2e_mean,corr_p50,cbf_p50
    n = len(rows)
    PLAN_PERIOD_MS = 10.0   # 100Hz planning 周期
    CBF_PERIOD_MS = 2.0     # 500Hz 控制周期
    e2e_med = np.median(arr[:, 0]); cbf_med = np.median(arr[:, 3])
    log.info(f"=== 聚合 (N={n} 场景, CPU={cpu}) ===")
    log.info(f"端到端 plan:      p50 中位={e2e_med:.3f}ms  "
             f"均值={arr[:,1].mean():.3f}ms  最差p99={max(r[2] for r in rows):.3f}ms")
    log.info(f"  corridor 膨胀:  p50 中位={np.median(arr[:,2]):.3f}ms "
             f"(占端到端 {np.median(arr[:,2])/e2e_med*100:.0f}%, 前端瓶颈)")
    log.info(f"  其余(图搜索+时间分配)≈ {e2e_med-np.median(arr[:,2]):.3f}ms")
    log.info(f"CBF 单步:          p50 中位={cbf_med*1e3:.1f}us")
    log.info("--- 实时性判据（planning=100Hz/10ms, CBF=500Hz/2ms）---")
    log.info(f"Planning 占 100Hz 周期: {e2e_med/PLAN_PERIOD_MS*100:.0f}%  "
             f"{'✓ 实时充裕' if e2e_med < PLAN_PERIOD_MS else '✗ 超周期'}")
    log.info(f"CBF 占 500Hz 周期:      {cbf_med/CBF_PERIOD_MS*100:.2f}%  "
             f"{'✓ 充裕' if cbf_med < CBF_PERIOD_MS else '✗ 超周期'}")


if __name__ == "__main__":
    main()
