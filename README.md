# ☕ Cortado 

> **A Ultra-Lightweight, Pure C++ Trajectory Planning Library based on Fast-IRIS & GCS-CBF.**

Cortado（可塔朵）是一个专注于**极低延迟**与**零外部依赖**的自动驾驶局部轨迹规划基础库。它抛弃了笨重的半正定规划 (SDP) 求解器和庞大的中间件框架，仅依靠纯粹的计算几何与内存级数据流转，在动态车流中实现毫秒级（< 1ms）的安全变道规划。

## ✨ 核心特性 (Core Features)

* **🚀 极致性能 (Microsecond Latency):** 专为 100Hz+ 的高频控制周期设计。核心模块运算时间通常在 0.5ms 以内，不抢占主系统的 CPU 时间片。
* **🗡️ 纯几何切片 (Ray-casting Fast-IRIS):** 摒弃传统的优化求解器，采用底层优化的射线探测与 $O(N \log N)$ 半平面交算法，极速生成时空凸安全包络。
* **🧠 GCS 拓扑寻路 (Graph of Convex Sets):** 将非凸的动态博弈空间转化为图搜索问题，优雅解决“从左侧超车还是右侧超车”的离散决策与连续轨迹优化的耦合难题。
* **🛡️ CBF 动态护栏 (Control Barrier Functions):** 将宏观轨迹与底层高阶 CBF 约束结合，提供严密的数学前向不变集保证。
* **🐍 无缝 Python 互操作 (Python Bindings):** 核心算法由现代 C++ (C++20) 编写，通过 `pybind11` 暴露接口。在 Python 中极速验证算法直觉，在 C++ 中榨干硬件算力。

## 🛠️ 系统架构 (Architecture)

Cortado 的内存脉搏由以下四个纯粹的模块组成：

1. `cortado::geometry`：纯几何引擎。负责全向射线探测与半平面求交。
2. `cortado::gcs`：拓扑构建器。负责凸集重叠判定、图构建与离散路径搜索。
3. `cortado::cbf`：安全防线。负责基于当前状态的高阶障碍函数过滤。
4. `bindings/python`：跨语言桥梁。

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

# 在项目根目录下执行
pip install .

import numpy as np
import cortado as ct
import matplotlib.pyplot as plt

# 1. 初始化几何引擎与 GCS 求解器
caster = ct.geometry.RayCaster(num_rays=36)
solver = ct.gcs.Solver()

# 2. 注入当前自车状态与动态障碍物预测
ego_state = ct.State(x=0.0, y=0.0, heading=0.0, v=15.0)
obstacles = [
    ct.Obstacle(x=20.0, y=0.0, length=4.5, width=2.0), # 前方慢车
    # ... 其他动态障碍物
]

# 3. 极速生成凸集图并规划 (耗时 < 1ms)
polygons = caster.cast_and_intersect(ego_state, obstacles)
graph = ct.gcs.Graph(polygons)
optimal_trajectory = solver.solve(graph, target_lane_y=3.75)

# 4. 可视化验证
optimal_trajectory.plot()
plt.show()