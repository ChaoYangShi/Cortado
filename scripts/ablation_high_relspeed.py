#!/usr/bin/env python3
"""高相对速度子集消融（C1 最强证据）。

US-101 同向车流速度偏低(8~16m/s)、C1 区分度低。本脚本把真实场景速度按 k 缩放
(ego 与所有障碍同步 ×k，保持真实相对布局)，模拟更高速的高速公路：绝对系畸变 ∝
k|v_obs| 快速超断裂阈值，相对系因残余 |v_obs-ego| 小仍连通，差距随车速拉开。

k 限 ≤2（等效 ~26m/s 真实高速）：k≥2.5 时 ego 7s 行程冲出 ~200m 的 domain，是越界
artifact，逐(场景,k)做越界检查排除。inflation 用车身避障值 (2.7,1.2)。

必须用 .venv-drake/bin/python scripts/ablation_high_relspeed.py
"""

from __future__ import annotations

import argparse
import copy
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np

import commonroad_adapter as A
import ablation_commonroad as AC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_jobs_arg, parallel_map, setup_logger  # noqa: E402

log = setup_logger("ablation_high_relspeed")

c = A.c

K_VALUES = (1.0, 1.25, 1.5, 1.75, 2.0)   # 速度缩放；≤2 避 domain 越界
DOMAIN_USE_FRAC = 0.85                     # ego 行程超 domain 此比例则判越界


def scale_scene(s, k):
    obs = []
    for o in s.obstacles:
        m = c.StDynamicObstacle()
        m.position = np.asarray(o.position).copy()
        m.velocity = np.asarray(o.velocity) * k
        m.size = np.asarray(o.size).copy()
        obs.append(m)
    ns = copy.copy(s)
    ns.obstacles = obs
    ns.ego_speed = s.ego_speed * k
    return ns


def within_domain(scene):
    """ego 在 horizon 内沿 +x 行程是否还在 domain 内（排除越界 artifact）。"""
    dv = np.array(scene.domain.vertices)
    span = dv[:, 0].max() - scene.ego_pos[0]
    return scene.ego_speed * AC.HORIZON <= DOMAIN_USE_FRAC * span


def _cell(args):
    """并行 worker：(xml_path, k) → 单(场景,k)结果或 None（非直线/越界/解析失败）。
    返回 (k, ego_speed, abs_broken_bool, rel_broken_bool, abs_succ, rel_succ)。"""
    xml_path, k = args
    try:
        s = A.load_scene(xml_path)
    except Exception:  # noqa: BLE001
        return None
    if s is None:
        return None
    ss = scale_scene(s, k)
    if not within_domain(ss):
        return None
    abk = AC.corridor_connectivity(ss, 0.0)[0] > 0
    rbk = AC.corridor_connectivity(ss, ss.ego_speed)[0] > 0
    asucc = AC.plan_endtoend(ss, 0.0)
    rsucc = AC.plan_endtoend(ss, ss.ego_speed)
    return (float(k), float(ss.ego_speed), int(abk), int(rbk),
            float(asucc), float(rsucc))


def run(limit=None, jobs=None):
    files = sorted(glob.glob(os.path.join(A.US101_DIR, "*.xml")))
    if limit:
        files = files[:limit]
    # 并行单元 = (文件, k) 笛卡尔积。
    payload = [(f, k) for k in K_VALUES for f in files]
    results = parallel_map(_cell, payload, jobs=jobs,
                           desc="速度缩放扫描", log=log)

    rows = []   # (k, eff_speed, abs_brokenrate, rel_brokenrate, abs_succ, rel_succ, n_valid)
    for k in K_VALUES:
        cells = [r for (a, r) in zip(payload, results)
                 if abs(a[1] - k) < 1e-12 and r is not None]
        n_valid = len(cells)
        if n_valid == 0:
            continue
        ab = sum(r[2] for r in cells)
        rb = sum(r[3] for r in cells)
        egos = [r[1] for r in cells]
        asucc = [r[4] for r in cells]
        rsucc = [r[5] for r in cells]
        rows.append((k, float(np.mean(egos)), ab / n_valid, rb / n_valid,
                     float(np.mean(asucc)), float(np.mean(rsucc)), n_valid))
        log.info(f"  k={k:.2f} 等效均速={np.mean(egos):5.1f}m/s  断裂率 abs/rel="
                 f"{ab/n_valid:.2f}/{rb/n_valid:.2f}  成功率 abs/rel="
                 f"{np.mean(asucc):.2f}/{np.mean(rsucc):.2f}  (n={n_valid})")
    return rows


def make_plots(outdir, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib 不可用，跳过画图")
        return
    arr = np.array([(r[1], r[2], r[3], r[4], r[5]) for r in rows])
    # 列: 0 eff_speed, 1 abs_brokenrate, 2 rel_brokenrate, 3 abs_succ, 4 rel_succ
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))

    # 左（核心图）：规划成功率 vs 等效车速，abs vs rel 随速度拉开。
    ax[0].plot(arr[:, 0], arr[:, 3], "s-", color="#c44", label="absolute (v_ref=0)")
    ax[0].plot(arr[:, 0], arr[:, 4], "o-", color="#2a7", label="relative (v_ref=ego)")
    ax[0].fill_between(arr[:, 0], arr[:, 3], arr[:, 4], color="#2a7", alpha=0.12)
    ax[0].set(title="Planning success vs speed (US-101 scaled, KEY)",
              xlabel="effective mean speed (m/s)", ylabel="success rate",
              ylim=(-0.05, 1.05))
    ax[0].legend(); ax[0].grid(alpha=0.3)

    # 右：走廊断裂率 vs 等效车速。
    ax[1].plot(arr[:, 0], arr[:, 1], "s-", color="#c44", label="absolute (v_ref=0)")
    ax[1].plot(arr[:, 0], arr[:, 2], "o-", color="#2a7", label="relative (v_ref=ego)")
    ax[1].set(title="Fraction of scenes with broken corridor vs speed",
              xlabel="effective mean speed (m/s)", ylabel="fraction broken",
              ylim=(-0.05, 1.05))
    ax[1].legend(); ax[1].grid(alpha=0.3)

    fig.tight_layout()
    p = outdir / "ablation_high_relspeed.png"
    fig.savefig(p, dpi=130)
    log.success(f"图已保存: {p}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("limit", type=int, nargs="?", default=None,
                        help="只跑前 N 个场景（调试用）")
    add_jobs_arg(parser)
    args = parser.parse_args()
    limit = args.limit
    outdir = Path(__file__).resolve().parents[1] / "benchmark" / "high_relspeed"
    outdir.mkdir(parents=True, exist_ok=True)

    log.info(f"速度缩放扫描 (k={K_VALUES})，模拟高速工况 ...")
    rows = run(limit=limit, jobs=args.jobs)
    if not rows:
        log.error("没有有效场景")
        return

    with open(outdir / "high_relspeed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "eff_mean_speed", "abs_broken_rate", "rel_broken_rate",
                    "abs_success", "rel_success", "n_valid"])
        w.writerows(rows)
    make_plots(outdir, rows)

    log.info("=== C1 高速段拉开（绝对系 vs 相对系）===")
    for r in rows:
        gap = r[5] - r[4]
        log.info(f"  {r[1]:5.1f}m/s: 成功率 abs={r[4]:.2f} rel={r[5]:.2f}  "
                 f"相对系优势 +{gap:.2f}")
    peak = max(rows, key=lambda r: r[5] - r[4])
    log.success(f">> 最大优势在 ~{peak[1]:.0f}m/s: 相对系成功率比绝对系高 "
                f"{peak[5]-peak[4]:.2f}（abs {peak[4]:.2f} vs rel {peak[5]:.2f}）")


if __name__ == "__main__":
    main()
