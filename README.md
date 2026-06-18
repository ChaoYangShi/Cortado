# ☕ Cortado

> **A Ultra-Lightweight, Pure C++ Trajectory Planning Library based on Relative-Frame Spacetime Corridors & CBF.**

Cortado（可塔朵）是一个专注于**低延迟**与**零外部依赖**的自动驾驶局部轨迹规划基础库。它抛弃了笨重的半正定规划 (SDP) 求解器和庞大的中间件框架，仅依靠纯粹的计算几何与内存级数据流转，在动态车流中实现满足 100Hz 规划周期的安全变道规划。

## 🎬 效果演示 (Demos)

**高速密集车流变道 (Highway Dense-Traffic Lane Change)** —— 在 HighwayEnv 的四车道密集车流中，自车在相对时空走廊里寻路、由 MPC-CBF 跟踪执行，连续穿插超车并安全回正。

![Highway dense-traffic lane change](highway.gif)

**车道汇入博弈 (On-Ramp Merge)** —— 自车从匝道汇入主路，在相对时空系下捕捉主路车流让出的时空空隙，平滑并入目标车道。

![On-ramp merge](merge.gif)

> 两段动画均由 `scripts/run_highway_cortado.py` 在 HighwayEnv 上实时驱动 Cortado 的 Python 绑定生成，详见下方「运行 Demo」章节。

## ✨ 核心特性 (Core Features)

* **🚀 实时性能 (Real-Time):** 分层满足实时约束（实测 i9-14900HX，真实 US-101 密集车流 30+ 障碍）：规划层端到端 ~2.3ms（占 100Hz 周期 23%，瓶颈是前端射线膨胀 ~89%）；CBF 安全过滤单步 ~3μs（占 500Hz 控制周期 0.14%），支撑高频控制环。详见 `benchmark/latency/`。
* **🌌 相对时空表示 (Relative-Frame Spacetime):** 以巡航速度平移的伽利略参考系建模，让周边车流相对速度趋近于零、在 $(x, y, t)$ 中呈近直立柱体，从根本上消除绝对系下高速障碍的时空斜柱畸变；走廊半平面再经精确仿射逆变换还原回绝对系的**时变线性约束**，使下游 MPC-CBF 保持线性/QP。
* **🗡️ 纯几何切片 (Ray-casting Fast-IRIS):** 摒弃传统的优化求解器，采用底层优化的射线探测与 $O(N \log N)$ 半平面交算法，极速生成相对时空凸安全包络。
* **🧭 时空联合规划：走廊图搜索 + 解耦时间分配 (Spatio-Temporal Joint Planning):** 在 $(x, y, t)$ 联合表示与搜索——障碍的时间占据进入凸多面体的时间区间，时间单调的 A\* 在选区域序列与拓扑（"从左还是从右超车"）时就已联合考虑「该时刻该空间是否被占」，从而**避开经典 path-velocity 解耦（先路径后速度）的死锁**；精确通过时刻再由单调 sweep 的解耦时间分配在固定相对路径上配给。*注：这是时空联合**规划**（对标 EM 分离规划），可达性在时空图里联合、速度精调是解耦后处理；区别于把区域选择与轨迹联合求解的 GCS（MICP）——本架构不是 GCS。*
* **🛡️ CBF 动态护栏 (Control Barrier Functions):** 将宏观轨迹与底层高阶 CBF 约束结合，提供严密的数学前向不变集保证；约束直接来自逆变换得到的时变走廊半平面。
* **🚗 Ackermann MPC 跟踪 (Kinematic MPC):** 内置阿克曼运动学模型预测控制器，将规划出的几何轨迹转化为可执行的转向 / 加速度指令。
* **🐍 无缝 Python 互操作 (Python Bindings):** 核心算法由现代 C++ (C++20) 编写，通过 `pybind11` 暴露接口。在 Python 中极速验证算法直觉，在 C++ 中榨干硬件算力。

## 🛠️ 系统架构 (Architecture)

Cortado 的内存脉搏由以下几个纯粹的模块组成：

1. `cortado::geometry`：纯几何引擎。负责全向射线探测 (`RayCaster`) 与半平面求交、凸区域膨胀 (Fast-IRIS)。
2. `cortado::gcs`：走廊图模块（沿用 `gcs` 命名）。负责凸集重叠判定、图构建 (`Graph`) 与离散最短路搜索 + 事后 Bézier 轨迹平滑 (`Solver`)。注意这是带权图的 A\*/Dijkstra 搜索，区域选择与轨迹平滑是解耦的两步，并非联合凸优化的 GCS。
3. `cortado::cbf`：安全防线。负责基于当前状态的高阶障碍函数过滤 (`CbfFilter`)。
4. `cortado::mpc`：执行层。负责阿克曼运动学模型预测控制 (`AckermannMpc`)。
5. `bindings/python`：跨语言桥梁，导出为 `pycortado` 模块。

## 📦 依赖项 (Dependencies)

坚持“零赘肉”原则，Cortado 仅依赖最基础的数学库：

* [CMake](https://cmake.org/) (>= 3.16)
* [Eigen3](https://eigen.tuxfamily.org/) (纯头文件，矩阵与代数运算)
* [pybind11](https://github.com/pybind/pybind11) (仅在构建 Python 绑定时需要)

## ⚙️ 极速构建 (Build & Install)

### 构建 C++ 核心库

```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)
ctest --output-on-failure   # 运行单元测试
```

### 安装 Python 绑定

```bash
# 在项目根目录下执行
pip install .
```

## 🚀 快速上手 (Quick Start)

下面的示例展示一次完整的“感知 → 凸集膨胀 → GCS 寻路 → CBF 过滤”流水线，所有接口均来自 `pycortado` 模块：

```python
import numpy as np
import pycortado as ct

# 1. 定义规划域与动态障碍物（前方慢车）
domain = ct.Polygon.box(np.array([0.0, 0.35]), np.array([22.0, 5.0]))
obstacles = [ct.DynamicObstacle()]
obstacles[0].position = np.array([6.2, 1.8])
obstacles[0].velocity = np.array([0.45, 0.0])
obstacles[0].size = np.array([1.35, 0.75])

# 2. 沿轨迹时域预测障碍物足迹，作为静态规划障碍
pred_opts = ct.DynamicObstaclePredictionOptions()
pred_opts.horizon, pred_opts.sample_dt, pred_opts.lookahead = 7.0, 0.1, 4.0
obstacle_polys = ct.predict_dynamic_obstacle_polygons(obstacles, pred_opts)

# 3. Fast-IRIS：从若干种子点膨胀出凸安全区域
caster = ct.RayCaster(obstacle_polys, ct.RayCasterOptions())
regions = []
for seed in [np.array([3.0, 1.8]), np.array([10.0, 4.6]), np.array([18.0, 1.8])]:
    result = caster.inflate_convex_region(seed, domain, ct.InflationOptions())
    if result.status == ct.SolveStatus.SUCCESS:
        regions.append(result.region)

# 4. 构建凸集图 (GCS) 并求解平滑轨迹
graph = ct.Graph()
for i, region in enumerate(regions):
    graph.add_node(region, region.centroid(), f"region_{i}")
graph.connect_overlapping_regions(1e-6, True)

solver = ct.Solver(graph)
traj_opts = ct.TrajectoryOptions()
traj_opts.points_per_region = 8
result = solver.solve_points(np.array([1.0, 1.8]), np.array([20.5, 1.8]), traj_opts)
print(result.status, len(result.trajectory.points))

# 5. CBF 安全过滤：把名义控制裁剪进前向不变集
cbf = ct.CbfFilter(ct.CbfOptions())
cbf.set_obstacles(ct.current_dynamic_obstacle_polygons(obstacles))
state = ct.RobotState()
state.position, state.velocity = np.array([1.0, 1.8]), np.zeros(2)
filtered = cbf.filter(state, np.array([2.4, 0.0]))
print(filtered.status, np.asarray(filtered.control))
```

## 🎥 运行 Demo (Run the Demos)

构建好 Python 绑定后，直接运行脚本即可重新生成本页的两段动画：

```bash
# headless 渲染导出 GIF；加 --show 打开交互窗口（需要可用显示）
python scripts/run_highway_cortado.py --env highway-v0 --out highway.gif
python scripts/run_highway_cortado.py --env merge-v0   --out merge.gif

# 另有基础变道演示
python scripts/visualize_lane_change.py
```

脚本会自动从 `build/bindings/python` 或 `CORTADO_PYTHON_MODULE_DIR` 环境变量定位 `pycortado` 模块。
