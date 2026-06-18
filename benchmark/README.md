# Benchmark 结果归档

本目录存放 Cortado 各项 benchmark / 消融实验的**结果产物**（CSV + 图），作为论文与对外叙事的资产，纳入版本控制。原始数据集（CommonRoad .xml、highD CSV 等）不放这里，放在被 gitignore 的 `data/` 下。

## 目录

- `closed_loop/` — **闭环 benchmark（验证 C3 安全 + 闭环鲁棒性）**，由
  `scripts/benchmark_closed_loop.py` 生成。highway-v0 反应式车流(IDM/MOBIL)，cruise=30、
  60 车的高难度工况下跑完整 episode，CBF on/off 对照。
  - `closed_loop.csv` — 逐 episode：碰撞 / 存活步 / 速度 / shadow率 / CBF率 / 急刹。
  - `closed_loop.png` — 碰撞率 / 速度 / 急刹的 CBF on vs off 柱状对比。

- `latency/` — **延迟分解（验证 C2 实时性）**，由 `scripts/benchmark_latency.py` 生成
  （`.venv-drake/bin/python`，真实 US-101 多场景 p50/p99）。实时基准：planning=100Hz/10ms、
  CBF=500Hz/2ms。
  - `latency.csv` — 各场景端到端 / corridor / CBF 的 p50/p99。
  - `env.txt` — CPU、场景数、inflation/horizon 参数（可复现）。

- `relative_frame_synthetic/` — **相对伽利略系消融（合成高速场景）**，验证主贡献 C1。
  由 `scripts/ablation_relative_frame.py` 生成。
  - `sweep_vref.csv` — 扫 v_ref ∈ [0, 巡航]：走廊断裂数 / 相邻重叠 / 走廊体积 / 成功率。
  - `sweep_relspeed.csv` — 绝对系(v_ref=0) vs 相对系(v_ref=巡航) 扫障碍速度：断裂数 / 成功率。
  - `ablation_relative_frame.png` — 4 子图（E1 断裂 vs v_ref、E3 成功率 vs v_ref、
    E2 断裂 vs 障碍速度、E4 成功率 vs 障碍速度 = 核心图）。

- `commonroad/` — **CommonRoad（NGSIM US-101 真实直线高速）上的同款消融**。
  由 `scripts/ablation_commonroad.py` + `scripts/commonroad_adapter.py` 生成
  （必须用 `.venv-drake/bin/python`；数据在被 ignore 的 `data/commonroad/.../NGSIM/US101/`，
  72 个场景，朝向集中度 0.996）。
  - `us101_per_scene.csv` — 72 场景逐条：断裂数 / 最小重叠 / 成功率（绝对系 vs 相对系）。
  - `ablation_commonroad_us101.png` — 左=最小重叠裕度 rel vs abs 散点（97% 在对角线上方）；
    右=断裂场景率 vs 车速。

- `high_relspeed/` — **高相对速度子集（C1 最强证据）**，由 `scripts/ablation_high_relspeed.py`
  生成。把 US-101 真实场景速度按 k≤2 缩放（ego+障碍同步，保真实相对布局）模拟高速工况，
  逐场景做 domain 越界检查排除 artifact。
  - `high_relspeed.csv` — 各 k：等效均速 / 断裂率 / 成功率（abs vs rel）/ 有效样本数。
  - `ablation_high_relspeed.png` — 左=成功率 vs 等效车速（abs 下滑、rel 高位，差距随速拉开）；
    右=断裂率 vs 车速（rel 全速度段 0.00、abs 随速爬升）。

- `qp_vs_nlp/` — **下游优化退化对照（验证 C2：精确逆变换 → 凸 QP）**，由
  `scripts/ablation_qp_vs_nlp.py` 生成（必须 `.venv-drake/bin/python`，用 Drake 同一
  MathematicalProgram 框架建两个问题，OSQP 解 QP / SNOPT 解 NLP）。两段设计：
  - **段1 真实 US-101（零外推）**：逐场景对照，按车流均速分桶。
  - **段2 外推**：从真实最快子集（车流均速 ≥58km/h）按 k=1/1.2/1.5 缩放造空旷高速
    （真实 US-101 偏拥堵、无 ≥70km/h 场景），标注为外推趋势。
  - 对照本质（非稻草人）：**QP** 用走廊墙经 `inverse_transform` + 固定时刻 `evaluate_at(t_i)`
    退化的线性约束（决策变量仅位置）；**NLP** 把通过时刻 `T_i` 也当决策变量（联合时空
    规划本来面目），约束 `normal_xy·x+normal_t·T≤offset`（x-T 耦合）+ 动力学 `v·ΔT`（非凸）。
    目标同构、同一 reference 热启动 —— 差距只来自「是否解耦时间」这一个设计选择。
  - `qp_vs_nlp.csv` — 逐场景：QP/NLP 的有效解率 / p50/p99 耗时 / 目标值 / 物理碰撞穿透 /
    NLP timing 漂移 / 递归可行率。
  - `qp_vs_nlp.png` — 段1耗时箱线（对数轴）+ 段1可靠性柱状 + 段2耗时 vs 等效车速。

## 关键结论

**闭环安全（C3，highway-v0 反应式车流，cruise=30/60车，N=12）**
- **CBF 把碰撞率从 0.67 降到 0.08**，存活步 289→374。C3 安全贡献明确。
- 诚实权衡：CBF on 速度略降(29.8→25.7，减速避撞)、急刹多(2→55/ep，CBF 介入率 56~77% 控制
  不够平滑，是改进点)；CBF on 仍残余 8% 碰撞 → CBF 是 best-effort 安全过滤，非绝对保证。

**高相对速度子集（C1 最强，US-101 速度缩放模拟高速）**
- 成功率随等效车速拉开：13→24m/s，绝对系 0.85→0.50，相对系 0.91→1.00，优势 +0.06→+0.50。
- 断裂率：**相对系全速度段 0.00，绝对系随车速 0.15→0.44**。
- 诚实：高 k 因越界检查样本递减（n 68→4）；可信区间 16~20m/s（n≥16），24m/s 仅 n=4 作趋势。

**延迟 / 实时性（C2，i9-14900HX，真实 US-101 30+ 障碍）**
- 规划层端到端 p50 ~2.3ms，占 100Hz 周期 23% ✓ 充裕（瓶颈：前端射线膨胀 ~89%）。
- CBF 单步 ~3μs，占 500Hz 周期 0.14% ✓ 支撑高频控制环。
- 注意：planning 基准是 100Hz(10ms)，不是 <1ms；早期 README 的"<1ms/0.5ms"是 overclaim，已修正。

**下游优化退化（C2，QP vs NLP，CommonRoad US-101，Drake/OSQP+SNOPT）**
- **段1 真实数据（N=66）**：QP p50 ~4.8ms vs NLP ~183ms，**QP 快 ~38×**；有效解率 / 递归
  可行率两者均 0.97（同步），NLP timing 漂移中位仅 0.009s。即解的是同一个良态问题，差距
  **纯粹是凸 QP vs 非凸 NLP 的求解器结构代价** —— C2 论点（逆变换+解耦时间让下游退化成
  凸 QP）的最干净证据。
- **段2 外推（k=1/1.2/1.5 → ~58/70/87km/h）**：QP 全程 3.7–4.4ms 稳定（<10ms 周期），快
  43–52×；有效率两者持平。证明实时性优势随相对速度上升不退化。
- 诚实细节：QP/NLP 有效性**完全同步**（`US101-6_*` 两个场景两者同时失败，因上游走廊贴边、
  collision≈0.04，对两 backend 公平，非 QP 缺陷）。低/中相对速度走廊连通(topo 图有效)，QP
  无需约束加密(n_sub=0)即不撞障碍；约束加密仅作为极端高相对速度的可选项。
- 边界：真实 US-101 ego 中位仅 49km/h（数据集偏拥堵、最快 60–72km/h、无空旷高速），
  ≥70km/h 靠相对布局保真的速度外推得到，标注为外推趋势。

**合成场景（详见记忆 relative-frame-ablation-findings）**
- Prop 1 的正确指标是**跨切片凸集断裂数**，非单切片截面面积（后者对 v_ref 平移不变）。
- E4 核心对照：绝对系成功率全程 0.00，相对系 0.67~1.00；断裂数绝对系 2~3.3 vs 相对系 0~1.3。

**CommonRoad US-101 真实数据（N=72）**
- 主指标用**最小相邻重叠裕度（连续）**：绝对系 134 vs 相对系 169，**97% 场景相对系更宽裕**；
  断裂场景 7→2；端到端成功率 0.96→1.00。
- **适用边界**：同向高速相对速度小（ego-均速差 ~1.9 m/s），多数场景两系都成功，
  硬指标（成功率/断裂）区分度低，须看连续裕度；颠覆性差异留给 cut-in/穿插等高相对速度子集。
- 比合成场景（全成/全败）更可信：97% 裕度更大是统计级证据。
