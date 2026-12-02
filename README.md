# VRP-ALNS-DP

Mobile Production Vehicle Routing Problem (MoP-VRP) with a **dual print-speed** extension,
solved by **ALNS + dynamic programming**.

一辆配送车装一台 3D 打印机，客户订单在车上按配送顺序串行打印；每笔订单可选
**标准**（μ_s = 5）或 **快速**（μ_f = 3）打印，快速需付附加费。目标是

```
总行驶距离 + 总延误 + 快速打印附加费
```

越小越好。软时间窗：晚于关窗只计延误、照常服务。

**与论文的关系**：模型与算法框架来自 Wang, Ropke, Wen & Bergh (2023),
*The mobile production vehicle routing problem: Using 3D printing in last mile distribution*,
EJOR 305(3):1407–1423。**逐单选择打印速度是本项目在原模型上的扩展**——原论文的 μ 是每个算例
固定的场景参数，没有"快慢可选"这一决策维度。

---

## 1. 目录与分层

库层按"求解流程"分包，脚本层只负责解析参数、调用库、写出结果。

| 模块 | 对应流程 | 职责 |
|---|---|---|
| `vrp_alns_dp/model.py` | ① 题目账 | `Instance` / `Customer` / `Visit` / `Route`，只有算例数据 |
| `vrp_alns_dp/problem.py` | ② 口径账 | `Production`、`Policy`（评价口径）、`Problem`（题目 + 口径 + 车辆上限） |
| `vrp_alns_dp/construction.py` | ③ 初始解 | 参考车队、插入打分、随机插回与兜底 |
| `vrp_alns_dp/operators.py` | ④ 算子 | 移除算子注册表（`random`、`geo`）+ 修复算子 |
| `vrp_alns_dp/alns.py` | ④ 主循环 | `SolverSettings`、阈值接受、自适应算子权重 |
| `vrp_alns_dp/evaluation.py` | ⑤ 评价/排产 | `evaluate_route`、固定顺序下打印模式的精确 DP |
| `vrp_alns_dp/io_instances.py` | 算例读取 | 解析与格式校验 |
| `vrp_alns_dp/config.py` | 配置 | 读取 `config.toml` |

脚本：

| 文件 | 作用 |
|---|---|
| `solve_single_instance.py` | **兼容层**：保留旧的函数名与签名，并转发到 `vrp_alns_dp` |
| `solve_batch_dual_speed.py` | 56 个 benchmark 算例批量求解 |
| `tune_alns_parameters.py` | 初始阈值 T × 移除比例 交叉调参 |
| `plot_alns_convergence.py` | 收敛曲线与逐段计时 |
| `compare_fixed_route_objectives.py` | 固定访问顺序下三种排产目标对比（受控实验） |
| `plot_single_speed_cost_vs_mu.py` | 单速工时 μ 的成本敏感性 |
| `plot_fast_production_fee_sensitivity.py` | 快速打印费率 p 的敏感性 |

`mprp_config.py` 是配置模块的旧入口，现已改为 `vrp_alns_dp.config` 的再导出。

---

## 2. 安装

求解本身只用标准库（**Python ≥ 3.11**，需要 `tomllib`）。

只有三个出图脚本需要额外依赖，而且是**延迟导入**的（不出图就不会失败）：

```bash
pip install reportlab pypdfium2
```

---

## 3. 配置：`config.toml`

所有默认参数集中在这个文件；命令行参数仍可逐项覆盖。优先级：

```
命令行  >  MPRP_CONFIG 指向的文件  >  config.toml  >  代码内置兜底
```

| 段 | 内容 |
|---|---|
| `[dataset]` | 算例目录、默认算例、文件 μ（用于校验数据版本） |
| `[production]` | `standard_mu`、`fast_mu`、`premium_rate`（快印费 = standard_mu × premium_rate = 0.75） |
| `[solver]` | `seed`、`t_percent`、`removal_percent`、`iterations`、`restarts` |
| `[experiments.*]` | 五个实验各自的网格（`tune` / `convergence` / `mu_scan` / `fee_scan` / `fixed_route`） |

**默认值就是报告采用的基准**（种子 11、T = 2.5%、移除 5–30%、10,000 轮），所以**不带任何参数运行即可复现**。

换一组实验时不要改这个文件，另存一份再指过去：

```bash
MPRP_CONFIG=config_mu5.toml python solve_batch_dual_speed.py
```

查看当前生效配置：

```bash
python mprp_config.py
```

---

## 4. 关键口径（最容易踩坑的三处）

**① 车辆上限 = 算例文件给定的 κ，不是算法自己造的车队条数**

论文 §5.1 把文件里的车辆数定义为该算例**允许的最大车辆数**。参考车队（贪心顺序插入）只作
初始解兜底，且**一旦超过 κ 就不允许使用**——此时程序会明确报"在车辆上限 N 辆下未找到可行初始解"，
而不是偷偷放宽上限。

> 早期版本曾把参考车队的条数当上限，导致 RC101 用 18 辆、RC106 用 19 辆去解规定 17 辆的算例。
> 根因是参考车队按标准工时 μ_s=5 构造，而算例是按文件 μ=3 生成的，两者口径不同。

**② 打印顺序 = 访问顺序**

每车一台打印机、连续生产、切换模式无准备时间。论文 Proposition 1 证明最优解里每条机器的生产
顺序与路线顺序一致，因此排产只需决定"每段打多久"，不需要决策"何时开始打"（早打完永不吃亏）。

**③ 单速与双速是两种评价口径**

- 双速（默认）：`Policy.dual(production)`，每单可选标准或快速；
- 单速（工时敏感性实验用）：`Policy.uniform(production, mu)`，标准分支工时被 `mu` 替换。

口径由 `Problem` 携带，不再作为 `standard_mu` 参数在函数间传递。

---

## 5. 用法

命令行：

```bash
# 单算例（默认就是报告基准配置）
python solve_single_instance.py -f datasets/MPRP_c++_50_1_3/C101.dat --details

# 56 例批量
python solve_batch_dual_speed.py --workers 16

# 只用随机移除（关掉自适应算子集，便于对照）
python solve_single_instance.py -f datasets/MPRP_c++_50_1_3/C101.dat --operator-set random
```

作为库调用：

```python
from random import Random
from vrp_alns_dp import (Policy, Problem, Production, SolverSettings,
                         initial_solution, read_instance_data, run_alns)

instance = read_instance_data("datasets/MPRP_c++_50_1_3/C101.dat", expected_mu=3)
problem = Problem(instance, Policy.dual(Production(5.0, 3.0, 0.15)),
                  cap=instance.file_vehicles)
rng = Random(11)
initial, status = initial_solution(problem, rng, restarts=150)
best = run_alns(problem, initial, rng, SolverSettings(10000, 2.5, (5, 30)))
```

---

## 6. 验证

**① 逐值回归（重构不改变行为）**

| 基准 | 期望值 |
|---|---|
| 固定路线三目标（`--customers 34 23 41 24`） | 97.36 / 90.86 / 103.36（距离恒 82.36） |
| C101，10,000 轮，`--operator-set random` | 3,840.45（距离 864.28、延误 2,856.16、附加费 120.00） |
| C101，10,000 轮，`--operator-set adaptive` | 3,783.05（897.60 / 2,757.95 / 127.50） |

**② 与 C++ 参考实现逐值核对**

把 C++ 参考实现编译后（补丁见本地 `_cpp_build/prepare.py`，未随仓库提交），用 Python 独立重算
C++ 输出的路线：

| 算例 | C++ 自报（距离/延误/总成本） | Python 重算同一路线 | 偏差 |
|---|---|---|---|
| C101 | 367.078 / 661.837 / 1028.91 | 367.078 / 661.837 / 1028.914 | 0.0004 |
| R101 | 1080.75 / 638.449 / 1719.2 | 1080.747 / 638.449 / 1719.196 | 0.0004 |

**三项到小数点后 3 位一致**，说明两个实现的评价逻辑、时间窗语义、串行打印时序与约束完全等价。

---

## 7. 已知偏差与限制

| 项目 | 论文 | 本项目 | 影响 |
|---|---|---|---|
| 移除算子 | 6 个（Random / Worst / Worst-Delay / Worst-Dist / Geo / Demand） | 2 个（Random、Geo） | 结构多样性不足 |
| 修复算子 | regret-1/2/3/4 | 1 个：随机顺序取**第一个可行位置** | **这是当前解质量的主要短板** |
| 初始解 | 并行贪心插入（每轮插全局最便宜的客户） | 随机插回取第一个可行 | — |
| 不可行中间解 | C++ 允许客户未分配（罚 10000），由搜索修复 | 修复失败即整轮作废 | 紧时限算例（R1/RC1）能力受限 |
| 随机种子 | 每个设置 10 次取平均 | 单一固定种子 11 | 无误差区间 |

在上述同模型、同配置下实测（单速 μ=3、车辆上限 = 文件 κ、T=2.5%、移除 5–30%）：

| 算例 | C++ 参考 | 本项目 | 倍数 |
|---|---|---|---|
| C101（聚集型） | 1,028.91 | 3,362.99 | 3.27× |
| R101（随机型） | 1,719.20 | 2,017.27 | 1.17× |

把修复算子换成"全局最便宜插入"后，1,000 轮即可到 C101 1,115.47（1.08×）、R101 1,876.87（1.07×）；
再把初始解换成并行贪心，C101 与 C++ **完全相同**（1,028.91）。这两项尚未合入主分支。

---

## 8. 数据

默认读取 `datasets/MPRP_c++_50_1_3/*.dat`，**未随仓库提交**（见 `.gitignore`）。文件格式：

```
50            # 客户数
1             # 每车打印机数
5             # 最大车辆数 κ
200           # 单车容量
1236          # 最迟返仓时刻
0 35 32 10 166 235 90    # id x y demand TW1 TW2 service，共 50 行客户
...                      # 之后是 κ 行同坐标的仓库记录
3             # 原文件的 μ
```

算例源自 Wang et al. (2023) 配套发布的 benchmark（Solomon VRPTW 派生），
目录名 `MPRP_c++_{客户数}_{每车打印机数}_{版本}`。

---

## License

课程作业（MTH443），未指定开源许可。
