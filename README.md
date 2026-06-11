# ☕ Cortado

> **A Ultra-Lightweight, Pure C++ Trajectory Planning Library based on Fast-IRIS & GCS-CBF.**

Cortado（可塔朵）是一个专注于**极低延迟**与**零外部依赖**的自动驾驶局部轨迹规划基础库。它抛弃了笨重的半正定规划 (SDP) 求解器和庞大的中间件框架，仅依靠纯粹的计算几何与内存级数据流转，在动态车流中实现毫秒级（< 1ms）的安全变道规划。

## 🎬 效果演示 (Demos)

**动态超车并回正 (Dynamic Overtake & Return)** —— 前车占道，自车感知到旁车让出的空隙后向左超车，并在通过后平滑回到原车道。

![Dynamic overtake and return](cortado_dynamic_overtake_return.gif)

**施工区 S 形绕行 (Construction-Zone S-Detour)** —— 三车道上散布的施工锥桶交替封堵上下半幅，自车沿着仅存的 S 形走廊蜿蜒穿行。

![Construction-zone S-detour](cortado_construction_detour.gif)

> 两段动画均由 `scripts/` 下的脚本实时驱动 Cortado 的 Python 绑定生成，详见下方「运行 Demo」章节。

## ✨ 核心特性 (Core Features)

* **🚀 极致性能 (Microsecond Latency):** 专为 100Hz+ 的高频控制周期设计。核心模块运算时间通常在 0.5ms 以内，不抢占主系统的 CPU 时间片。
* **🗡️ 纯几何切片 (Ray-casting Fast-IRIS):** 摒弃传统的优化求解器，采用底层优化的射线探测与 $O(N \log N)$ 半平面交算法，极速生成时空凸安全包络。
* **🧠 GCS 拓扑寻路 (Graph of Convex Sets):** 将非凸的动态博弈空间转化为图搜索问题，优雅解决“从左侧超车还是右侧超车”的离散决策与连续轨迹优化的耦合难题。
* **🛡️ CBF 动态护栏 (Control Barrier Functions):** 将宏观轨迹与底层高阶 CBF 约束结合，提供严密的数学前向不变集保证。
* **🚗 Ackermann MPC 跟踪 (Kinematic MPC):** 内置阿克曼运动学模型预测控制器，将规划出的几何轨迹转化为可执行的转向 / 加速度指令。
* **🐍 无缝 Python 互操作 (Python Bindings):** 核心算法由现代 C++ (C++20) 编写，通过 `pybind11` 暴露接口。在 Python 中极速验证算法直觉，在 C++ 中榨干硬件算力。

## 🛠️ 系统架构 (Architecture)

Cortado 的内存脉搏由以下几个纯粹的模块组成：

1. `cortado::geometry`：纯几何引擎。负责全向射线探测 (`RayCaster`) 与半平面求交、凸区域膨胀 (Fast-IRIS)。
2. `cortado::gcs`：拓扑构建器。负责凸集重叠判定、图构建 (`Graph`) 与离散路径搜索 + 连续轨迹优化 (`Solver`)。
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
# 默认输出 GIF 到 /tmp，加 --out 指定路径，加 --show 打开交互窗口
python scripts/visualize_dynamic_overtake_return.py --out cortado_dynamic_overtake_return.gif
python scripts/visualize_construction_detour.py     --out cortado_construction_detour.gif

# 另有基础变道演示
python scripts/visualize_lane_change.py
```

脚本会自动从 `build/bindings/python` 或 `CORTADO_PYTHON_MODULE_DIR` 环境变量定位 `pycortado` 模块。
