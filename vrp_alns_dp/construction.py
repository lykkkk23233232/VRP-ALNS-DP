"""构造初始解：参考车队、插入打分、随机插回，以及随机失败的兜底顺序。"""

from __future__ import annotations

from math import inf
from random import Random

from .evaluation import EPSILON, RouteResult, Solution, evaluate_route, optimize_fixed_route
from .model import Mode, Route, Visit
from .problem import Problem

DEFAULT_RESTARTS = 150


def _score_with_fast_fallback(problem: Problem, route: Route) -> RouteResult | None:
    """按标准生产评价候选顺序，用最快返仓时间判断后续排速是否还有可行解。"""
    score = evaluate_route(problem, route, enforce_horizon=False)
    if score is None or score.return_time <= problem.instance.horizon + EPSILON:
        return score
    fastest = tuple(Visit(visit.customer, Mode.FAST) for visit in route)
    if evaluate_route(problem, fastest) is None:
        return None
    return score


def insertion_score(problem: Problem, route: Route) -> RouteResult | None:
    """插入阶段的打分口径。

    双速口径（policy.standard_mu 为 None）带"全快印兜底"检查；
    单速口径直接按该工时评价——与重构前的 `insertion_scorer` 完全一致。
    """
    if problem.policy.standard_mu is None:
        return _score_with_fast_fallback(problem, route)
    return evaluate_route(problem, route)


def reference_fleet(problem: Problem) -> tuple[Route, ...]:
    """按论文 §5.1 的思路逐条构造可行路线（贪心顺序插入）。

    注意：这是**生成算例时**用的口径，与车辆上限无关；它的条数只用于对照与兜底。
    """
    instance = problem.instance
    single_routes = []
    for index, customer in enumerate(instance.customers):
        route = (Visit(index, Mode.STANDARD),)
        score = insertion_score(problem, route)
        if score is None:
            raise ValueError(f"客户 {customer.number} 按参考规则单独配送也无法满足容量或返仓时限")
        single_routes.append((route, score))

    depot = instance.depot
    pending = list(range(depot))
    routes: list[Route] = []
    while pending:
        # 用尚未服务且离仓库最远的客户开始一条新路线。
        seed = max(pending, key=lambda index: instance.distances[depot][index])
        pending.remove(seed)
        route, score = single_routes[seed]
        while pending:
            best = None
            best_cost = inf
            for index in pending:
                if score.load + instance.customers[index].demand > instance.capacity + EPSILON:
                    continue
                single_customer_route, _ = single_routes[index]
                for position in range(len(route) + 1):
                    trial = route[:position] + single_customer_route + route[position:]
                    trial_score = insertion_score(problem, trial)
                    if trial_score is None:
                        continue
                    cost = trial_score.distance + trial_score.delay
                    if cost < best_cost:
                        best = index, trial, trial_score
                        best_cost = cost
            if best is None:
                break
            index, route, score = best
            pending.remove(index)
        if problem.policy.standard_mu is None:
            optimized = optimize_fixed_route(problem, tuple(visit.customer for visit in route))
            if optimized is None:
                raise RuntimeError("参考路线无法在固定顺序下完成生产排程")
            route = optimized
        routes.append(route)
    return tuple(routes)


def optimize_solution(problem: Problem, routes: tuple[Route, ...]) -> Solution | None:
    """固定每条路线的客户顺序，用 DP 求最优生产模式并汇总目标值。"""
    optimized_routes = []
    cost = 0.0
    for route in routes:
        optimized = optimize_fixed_route(problem, tuple(visit.customer for visit in route))
        if optimized is None:
            return None
        score = evaluate_route(problem, optimized)
        if score is None:
            return None
        optimized_routes.append(optimized)
        cost += score.objective
    return Solution(tuple(optimized_routes), cost)


def initial_solution(problem: Problem, rng: Random, restarts: int = DEFAULT_RESTARTS, *,
                     reference: tuple[Route, ...] | None = None) -> tuple[Solution | None, str]:
    """先用必要条件检查不可行，再为搜索准备一份完整的初始解。

    顺序：随机插回（正序）→ 随机插回（开窗晚优先）→ 参考车队兜底。
    参考车队按标准工时构造，条数可能超过文件给定的上限，超过时不可使用。
    """
    instance = problem.instance
    cap = problem.vehicles
    demand = sum(customer.demand for customer in instance.customers)
    if demand > cap * instance.capacity + EPSILON:
        return None, "总需求超出车队容量"
    if demand * problem.policy.production.fast_time > cap * instance.horizon + EPSILON:
        return None, "全部使用快速模式时的打印工时仍超出车队可用时间"
    ids = list(range(len(instance.customers)))
    for index in ids:
        if evaluate_route(problem, (Visit(index, Mode.FAST),)) is None:
            return None, f"客户 {instance.customers[index].number} 单独配送也无法按时返仓或满足容量"

    if cap == 1:
        ordered = sorted(ids, key=lambda i: (instance.customers[i].due, instance.customers[i].ready))
        route = optimize_fixed_route(problem, tuple(ordered))
        if route is not None:
            score = evaluate_route(problem, route)
            if score is not None:
                return Solution((route,), score.objective), "可行（单车辆按关窗排序）"

    from .operators import random_repair      # 延迟导入，避免循环依赖

    empty = ((),) * cap
    for _ in range(restarts):
        solution = random_repair(problem, empty, ids.copy(), rng)
        if solution is not None:
            return solution, "可行（随机插回）"
    late_first = sorted(ids, key=lambda i: (-instance.customers[i].ready, -instance.customers[i].demand))
    for _ in range(restarts):
        solution = random_repair(problem, empty, late_first, rng, shuffle_customers=False)
        if solution is not None:
            return solution, "可行（随机插回，开窗晚优先）"

    if reference and len(reference) <= cap:
        routes = tuple(reference) + ((),) * (cap - len(reference))
        objective = 0.0
        for route in routes:
            score = evaluate_route(problem, route)
            if score is None:
                raise RuntimeError("参考车队路线不满足约束")
            objective += score.objective
        return Solution(routes, objective), "可行，沿用参考车队路线"
    if reference:
        return None, (f"在车辆上限 {cap} 辆下未找到可行初始解"
                      f"（参考车队按标准工时构造需要 {len(reference)} 辆）")
    return None, f"在车辆上限 {cap} 辆下未找到可行初始解"
