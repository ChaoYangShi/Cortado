#!/usr/bin/env python3
"""脚本公共工具：loguru 日志 + tqdm 进度条 + 多进程并行（fork 上下文）。

所有实验/benchmark/可视化脚本共用这里的三件套，统一风格、避免重复样板：

- setup_logger(name): 配置 loguru，同时输出彩色控制台（经 tqdm.write 不冲突进度条）
  与 benchmark/_logs/<name>.log 文件；返回 logger。
- parallel_map(fn, items, jobs, desc): 把独立任务并行跑在多进程上，带 tqdm 进度条；
  jobs<=1 退化为串行（同样有进度条）。用 fork 上下文：子进程继承父进程已加载的
  pycortado C++ 扩展，无需重新 import；worker 函数须是模块级（可 pickle）。
- add_jobs_arg / resolve_jobs: 给 argparse 统一加 --jobs 选项。

设计约束：worker 的入参与返回值必须可 pickle（纯 float/str/dataclass-of-floats），
不要跨进程传 pycortado 对象（多不可 pickle）；在 worker 内部就地构造它们。
"""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from loguru import logger
from tqdm.auto import tqdm

_REPO = Path(__file__).resolve().parents[1]
_LOG_DIR = _REPO / "benchmark" / "_logs"

_CONSOLE_FMT = (
    "<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | "
    "<cyan>{extra[tag]}</cyan> - <level>{message}</level>"
)
_FILE_FMT = "{time:YYYY-MM-DD HH:mm:ss} | {level: <7} | {extra[tag]} | {message}"


def setup_logger(name: str, level: str = "INFO"):
    """配置 loguru：控制台（tqdm.write，彩色）+ 文件（benchmark/_logs/<name>.log）。

    控制台 sink 走 tqdm.write，进度条刷新时日志不会把进度条打乱。返回带 tag 的 logger。
    """
    logger.remove()
    logger.configure(extra={"tag": name})
    logger.add(
        lambda msg: tqdm.write(msg, end=""),
        level=level,
        colorize=True,
        format=_CONSOLE_FMT,
        enqueue=False,
    )
    try:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        logger.add(
            _LOG_DIR / f"{name}.log",
            level="DEBUG",
            rotation="10 MB",
            retention=5,
            encoding="utf-8",
            format=_FILE_FMT,
            enqueue=True,
        )
    except OSError:
        pass  # 日志目录不可写时仅控制台输出，不影响实验
    return logger.bind(tag=name)


def default_jobs(n_items: int, cap: int | None = None) -> int:
    """默认并行度：min(CPU 核数, 任务数[, cap])，至少 1。"""
    cpu = os.cpu_count() or 1
    j = min(cpu, n_items) if n_items else cpu
    if cap:
        j = min(j, cap)
    return max(1, j)


def add_jobs_arg(parser, default: int | None = None, help_extra: str = ""):
    """给 argparse 加 --jobs/-j。default=None 表示自动（min(CPU,任务数)）。"""
    parser.add_argument(
        "-j", "--jobs", type=int, default=default,
        help="并行进程数；1=串行；缺省自动按 CPU 与任务数取。" + help_extra,
    )
    return parser


def resolve_jobs(jobs: int | None, n_items: int, cap: int | None = None) -> int:
    """把 --jobs（可能为 None）解析成实际并行度。"""
    if jobs is None:
        return default_jobs(n_items, cap=cap)
    if jobs <= 0:
        return default_jobs(n_items, cap=cap)
    return min(jobs, max(1, n_items))


def parallel_map(fn, items, jobs: int | None = None, desc: str = "working",
                 cap: int | None = None, log=None):
    """并行执行 fn(item)（结果按输入顺序返回），带 tqdm 进度条。

    - jobs<=1：串行（仍有进度条）。
    - 否则：ProcessPoolExecutor + fork 上下文。fn 必须是模块级函数、入参/返回可 pickle。
    fn 抛异常时该项记 None（不中断整批），并通过 log 警告（若提供）。
    """
    items = list(items)
    if not items:
        return []
    jobs = resolve_jobs(jobs, len(items), cap=cap)

    if jobs <= 1:
        out = []
        for it in tqdm(items, desc=desc, dynamic_ncols=True):
            try:
                out.append(fn(it))
            except Exception as e:  # noqa: BLE001
                if log:
                    log.warning(f"任务失败({it!r:.80}): {e}")
                out.append(None)
        return out

    ctx = mp.get_context("fork")
    results: list = [None] * len(items)
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as ex:
        fut_to_idx = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for fut in tqdm(as_completed(fut_to_idx), total=len(items),
                        desc=desc, dynamic_ncols=True):
            idx = fut_to_idx[fut]
            try:
                results[idx] = fut.result()
            except Exception as e:  # noqa: BLE001
                if log:
                    log.warning(f"任务#{idx}失败: {e}")
                results[idx] = None
    return results
