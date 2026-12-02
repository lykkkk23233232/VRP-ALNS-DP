"""搜索算子：移除（destroy）与修复（repair）。

算子统一为"输入一个解，输出一个残缺解 + 待插客户"，因此可以放进注册表，
让 ALNS 按名字挑选、按权重自适应——这也是把 `run_alns` 从"写死一对算子"里解放出来的前提。
"""

from __future__ import annotations

from random import Random
from typing import Callable

from .construction import insertion_score, optimize_solution
from .evaluation import EPSILON, Solution
from .model import Mode, Route, Visit
from .problem import Problem

# 移除算子签名：问题、当前路线、要拔的数量、随机源 → (残缺路线, 待插客户下标)
RemoveOperator = Callable[[Problem, tuple[Route, ...], int, Random],
                          tuple[tuple[Route, ...], list[int]]]


def _rebuild(routes: tuple[Route, ...], removed: list[int]) -> tuple[tuple[Route, ...], list[int]]:
    removed_set = set(removed)
    partial = tuple(tuple(visit for visit in route if visit.customer not in removed_set)
                    for route in routes)
    return partial, removed


def random_destroy(_problem: Problem, routes: tuple[Route, ...], count: int,
                   rng: Random) -> tuple[tuple[Route, ...], list[int]]:
    """把整份解的客户汇在一起，无放回抽取 count 个作为待修复客户。"""
    flat = [visit.customer for route in routes for visit in route]
    return _rebuild(routes, rng.sample(flat, count))


def geo_destroy(problem: Problem, routes: tuple[Route, ...], count: int,
                rng: Random) -> tuple[tuple[Route, ...], list[int]]:
    """移除一个随机种子客户，以及离它最近的 count-1 个客户（论文 §4.1.2 的 Geo Removal）。"""
    instance = problem.instance
    assigned = [visit.customer for route in routes for visit in route]
    if count >= len(assigned):
        return _rebuild(routes, list(assigned))
    seed = rng.choice(assigned)
    ranked = sorted((index for index in assigned if index != seed),
                    key=lambda index: instance.distances[seed][index])
    return _rebuild(routes, [seed] + ranked[:count - 1])


DESTROY_OPERATORS: dict[str, RemoveOperator] = {
    "random": random_destroy,
    "geo": geo_destroy,
}


def random_repair(problem: Problem, partial: tuple[Route, ...], pending: list[int],
                  rng: Random, *, shuffle_customers: bool = True) -> Solution | None:
    """用标准模式把待插客户插回，取第一个可行位置。

    双速口径下随后在固定路线上用 DP 优化打印模式；单速口径直接返回标准排程。
    """
    instance = problem.instance
    routes = [tuple(Visit(visit.customer, Mode.STANDARD) for visit in route) for route in partial]
    scores = []
    for route in routes:
        score = insertion_score(problem, route)
        if score is None:
            return None
        scores.append(score)
    if shuffle_customers:
        rng.shuffle(pending)
    for customer in pending:
        demand = instance.customers[customer].demand
        # 先按剩余载量缩小候选范围；空路线保留一个插入位置，因此仍可启用尚未使用的车辆。
        candidates = [
            (vehicle, position)
            for vehicle, route in enumerate(routes)
            if scores[vehicle].load + demand <= instance.capacity + EPSILON
            for position in range(len(route) + 1)
        ]
        rng.shuffle(candidates)
        for vehicle, position in candidates:
            route = routes[vehicle]
            trial = route[:position] + (Visit(customer, Mode.STANDARD),) + route[position:]
            score = insertion_score(problem, trial)
            if score is not None:
                routes[vehicle], scores[vehicle] = trial, score
                break
        else:
            # 当前插法无法把所有客户放回时，整轮候选作废。
            return None
    if problem.policy.standard_mu is not None:
        return Solution(tuple(routes), sum(score.objective for score in scores))
    return optimize_solution(problem, tuple(routes))
