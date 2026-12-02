"""ALNS 主循环：阈值接受 + 自适应算子权重。

这里只做一件事：在"答案账"之间搬运解。评价口径与车辆上限都已在 `Problem` 里，
算子由注册表提供，因此加算子不需要改这个文件。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from random import Random
from typing import Callable, Sequence

from .evaluation import Solution
from .operators import DESTROY_OPERATORS, random_repair
from .problem import Problem

# 移除算子的自适应权重（Ropke & Pisinger 2006）：
# 三个得分档分别是"刷新历史最优 / 优于当前解 / 被接受但更差"。
DESTROY_SCORES = (33.0, 9.0, 13.0)
WEIGHT_DECAY = 0.9          # 每段更新时的历史权重衰减系数
WEIGHT_SEGMENT = 100        # 每 100 轮更新一次权重
WEIGHT_FLOOR = 0.05         # 权重下限，避免算子被永久淘汰


@dataclass(frozen=True)
class SolverSettings:
    """来自 config.toml [solver] 与命令行覆盖的求解参数。"""

    iterations: int
    t_percent: float
    removal_percent: tuple[int, int]

    def __post_init__(self) -> None:
        if self.iterations < 0:
            raise ValueError("迭代次数必须是非负数")
        if not isfinite(self.t_percent) or self.t_percent < 0:
            raise ValueError("初始阈值必须是非负数")
        lower, upper = self.removal_percent
        if not 0 < lower <= upper <= 100:
            raise ValueError("移除比例须满足 0 < 下限 ≤ 上限 ≤ 100")


def removal_counts(customer_count: int, percentages: tuple[int, int]) -> tuple[int, int]:
    """论文 §4.1.2 使用算例总客户数，两个百分比端点都向下取整。"""
    lower, upper = percentages
    if not 0 < lower <= upper <= 100:
        raise ValueError("移除比例须满足 0 < 下限 ≤ 上限 ≤ 100")
    return max(1, customer_count * lower // 100), max(1, customer_count * upper // 100)


def run_alns(problem: Problem, initial: Solution, rng: Random, settings: SolverSettings, *,
             destroy: Sequence[str] = ("random", "geo"),
             on_best_cost: Callable[[float], None] | None = None) -> Solution:
    """带自适应算子权重的 ALNS，返回历史最优可行解。

    接受判据为论文算法 1 的阈值接受：相对于历史最优解，阈值随轮数线性降到 0。
    当只给一个移除算子时不抽轮盘赌随机数，因此可与"单算子"版本逐值对照。
    """
    names = tuple(destroy)
    unknown = [name for name in names if name not in DESTROY_OPERATORS]
    if unknown:
        raise KeyError(f"未知的移除算子：{unknown}，可选 {sorted(DESTROY_OPERATORS)}")
    operators = [DESTROY_OPERATORS[name] for name in names]
    adaptive = len(operators) > 1

    lower, upper = removal_counts(len(problem.instance.customers), settings.removal_percent)
    weights = [1.0] * len(operators)
    segment_score = [0.0] * len(operators)
    segment_used = [0] * len(operators)
    current = best = initial

    for step in range(settings.iterations):
        # 按算法 1，首轮使用完整的 T_initial，每轮结束后递减。
        # step 从 0 开始，修复失败也消耗一轮，因此下一轮的阈值仍会降低。
        threshold = settings.t_percent / 100 * (1 - step / settings.iterations)
        if adaptive:
            total = sum(weights)
            pick = rng.random() * total
            chosen = 0
            acc = 0.0
            for position, weight in enumerate(weights):
                acc += weight
                if pick < acc:
                    chosen = position
                    break
        else:
            chosen = 0
        # λ1、λ2 控制每轮抽多少客户。T 与移除数量是两类不同的参数。
        count = rng.randint(lower, upper)
        partial, removed = operators[chosen](problem, current.routes, count, rng)
        candidate = random_repair(problem, partial, removed, rng)
        accepted = improved_current = improved_best = False
        if candidate is not None:
            gap = candidate.objective - best.objective
            # 相对于历史最优解做严格小于判断。乘法写法可避免最优目标为零时除零。
            if gap < best.objective * threshold:
                accepted = True
                improved_current = candidate.objective < current.objective - 1e-9
                current = candidate
                if gap < 0:
                    improved_best = True
                    best = candidate
        if adaptive:
            if improved_best:
                segment_score[chosen] += DESTROY_SCORES[0]
            elif improved_current:
                segment_score[chosen] += DESTROY_SCORES[1]
            elif accepted:
                segment_score[chosen] += DESTROY_SCORES[2]
            segment_used[chosen] += 1
            if (step + 1) % WEIGHT_SEGMENT == 0:
                for position in range(len(weights)):
                    if segment_used[position]:
                        average = segment_score[position] / segment_used[position]
                        weights[position] = max(WEIGHT_FLOOR,
                                                weights[position] * WEIGHT_DECAY
                                                + average * (1 - WEIGHT_DECAY))
                        segment_score[position] = 0.0
                        segment_used[position] = 0
        if on_best_cost is not None:
            on_best_cost(best.objective)
    return best
