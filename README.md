# VRP-ALNS-DP

Mobile Production Vehicle Routing Problem (MoP-VRP) with a **dual print-speed** extension,
solved by **ALNS + dynamic programming**.

一辆配送车装一台 3D 打印机，客户订单在车上按配送顺序串行打印；每笔订单可选
**标准**（μ_s = 5）或 **快速**（μ_f = 3）打印，快速需付附加费。
目标是 `总行驶距离 + 总延误 + 快速打印附加费` 最小。

## 方法与论文的关系

- 模型与算法框架来自 Wang, Ropke, Wen & Bergh (2023), *The mobile production vehicle routing
  problem: Using 3D printing in last mile distribution*, EJOR 305(3):1407–1423。
- **双速打印决策是本项目在原模型上的扩展**（原论文的 μ 是每个算例固定的场景参数）。

## 文件说明

| 文件 | 作用 |
|---|---|
| `solve_single_instance.py` | 核心：算例读取、参考车队、初始解、ALNS 主循环、固定路线双速排产的 DP |
| `solve_batch_dual_speed.py` | 56 个 benchmark 算例的批量求解 |
| `tune_alns_parameters.py` | 初始阈值 T × 移除比例 的交叉调参 |
| `plot_alns_convergence.py` | 收敛曲线与逐段计时 |
| `compare_fixed_route_objectives.py` | 固定访问顺序下三种排产目标的对比 |
| `plot_single_speed_cost_vs_mu.py` | 单速工时 μ 从 3.0 到 5.0 的成本敏感性 |
| `plot_fast_production_fee_sensitivity.py` | 快速打印费率 p 的敏感性 |

## 运行环境

- Python 3.11+（用到 `tuple[...]`、`zip(..., strict=True)`、`X | None`）
- 绘图脚本额外依赖 `reportlab`、`pypdfium2`
- 无第三方数值/优化库依赖

## 数据

代码默认读取同目录下的 `datasets/MPRP_c++_50_1_3/*.dat`。数据未随本仓库提交。

文件格式（每份算例）：

```
50            # 客户数
1             # 每车打印机数
5             # 最大车辆数
200           # 单车容量
1236          # 最迟返仓时刻
0 35 32 10 166 235 90    # id x y demand TW1 TW2 service，共 50 行客户
...                      # 之后是 5 行同坐标的仓库记录
3             # 原文件的 μ
```

## 快速开始

```bash
python solve_single_instance.py -f datasets/MPRP_c++_50_1_3/C101.dat --details
python solve_single_instance.py --t 2.5 --destroy-percent 5 30 --iterations 10000 --seed 11
```

## 复现说明

全部实验固定随机种子 `11`。基准参数：`--t 2.5 --destroy-percent 5 30 --iterations 10000`。

## License

课程作业（MTH443），未指定开源许可。
