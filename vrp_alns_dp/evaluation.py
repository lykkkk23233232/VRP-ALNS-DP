"""评价与排产：给定路线怎么算成本，以及固定顺序下的最优打印模式。

这两件事原来混在 `solve_single_instance.py` 里，但它们是**纯函数**、不接触随机数、
不接触搜索状态，所以独立成一层，并成为唯一需要单元测试覆盖的核心。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import inf
from typing import NamedTuple

from .model import Mode, Route, Visit
from .problem import Problem

EPSILON = 1e-8              # 仅用于容量和返仓约束的浮点容差


class Stop(NamedTuple):
    customer: int
    mode: Mode
    print_start: float
    print_end: float
    arrival: float
    service_start: float
    departure: float
    delay: float


@dataclass(frozen=True)
class CostBreakdown:
    distance: float
    delay: float
    premium: float

    @property
    def total(self) -> float:
        return self.distance + self.delay + self.premium


@dataclass(frozen=True)
class RouteResult:
    load: float
    distance: float
    delay: float
    premium: float
    return_time: float
    stops: tuple[Stop, ...]

    @property
    def objective(self) -> float:
        return self.distance + self.delay + self.premium

    @property
    def breakdown(self) -> CostBreakdown:
        return CostBreakdown(self.distance, self.delay, self.premium)


@dataclass(frozen=True)
class Solution:
    routes: tuple[Route, ...]
    objective: float


def evaluate_route(problem: Problem, route: Route, details: bool = False, *,
                   enforce_horizon: bool = True) -> RouteResult | None:
    """按配送顺序串行打印，计算路线费用，并检查容量和返仓时限。"""
    instance = problem.instance
    policy = problem.policy
    load = print_end = departure = distance = delay = premium = 0.0
    stops = []
    fast = Mode.FAST
    depot = previous = instance.depot
    for visit in route:
        customer = instance.customers[visit.customer]
        load += customer.demand
        if load > instance.capacity + EPSILON:
            return None
        leg = instance.distances[previous][visit.customer]
        distance += leg
        arrival = departure + leg
        # 打印和车辆运动可以并行，下一单在上一单打印结束后开始。
        print_start = print_end
        print_end += policy.duration(customer, visit.mode)
        premium += policy.fee(customer, visit.mode)
        # 车辆到达、打印完工且时间窗已开启，三项都满足才能服务。
        start = max(arrival, print_end, customer.ready)
        departure = start + customer.service
        late = max(0.0, start - customer.due)
        delay += late
        if details:
            stops.append(Stop(customer.number, visit.mode, print_start, print_end,
                              arrival, start, departure, late))
        previous = visit.customer
    back = instance.distances[previous][depot]
    if enforce_horizon and departure + back > instance.horizon + EPSILON:
        return None
    return RouteResult(load, distance + back, delay, premium, departure + back, tuple(stops))


class Objective(Enum):
    """排产目标。"""

    DELAY = "Min Delay"
    PRODUCTION = "Min Production"
    TOTAL = "Min Total Cost"


class _State(NamedTuple):
    print_end: float
    departure: float
    delay: float
    premium: float
    fast_mask: int


def optimize_fixed_route(problem: Problem, order: tuple[int, ...],
                         objective: Objective = Objective.TOTAL) -> Route | None:
    """固定客户与配送顺序，求满足返仓限制的最优生产模式组合（精确 DP）。"""
    standard = tuple(Visit(index, Mode.STANDARD) for index in order)
    standard_score = evaluate_route(problem, standard)
    if not order or (standard_score is not None
                     and (standard_score.delay == 0 or objective is Objective.PRODUCTION)):
        return standard
    instance = problem.instance
    policy = problem.policy
    load = sum(instance.customers[index].demand for index in order)
    if load > instance.capacity + EPSILON:
        return None

    depot = instance.depot
    # 由返仓时限逆推各站最迟离开上界。
    deadlines = [instance.horizon - instance.distances[order[-1]][depot]]
    for previous, following in zip(reversed(order[:-1]), reversed(order[1:])):
        deadlines.append(deadlines[-1] - instance.distances[previous][following]
                         - instance.customers[following].service)
    deadlines.reverse()

    states = [_State(0, 0, 0, 0, 0)]
    previous = depot
    for position, (index, deadline) in enumerate(zip(order, deadlines, strict=True)):
        customer = instance.customers[index]
        leg = instance.distances[previous][index]
        durations = (policy.duration(customer, Mode.STANDARD),
                     policy.duration(customer, Mode.FAST))
        fees = (policy.fee(customer, Mode.STANDARD), policy.fee(customer, Mode.FAST))
        groups: dict[tuple[float, float], list[_State]] = {}
        for state in states:
            arrival = state.departure + leg
            for fast, (duration, fee) in enumerate(zip(durations, fees, strict=True)):
                print_end = state.print_end + duration
                start = max(arrival, print_end, customer.ready)
                departure = start + customer.service
                if departure > deadline + EPSILON:
                    continue
                delay = state.delay + max(0.0, start - customer.due)
                premium = state.premium + fee
                candidate = _State(print_end, departure, delay, premium,
                                   state.fast_mask | (fast << position))
                groups.setdefault((print_end, premium), []).append(candidate)
        states = []
        # 同一完工时刻和费用下，较早离开且延误较少的前缀可替代其余前缀。
        for group in groups.values():
            least_delay = inf
            for state in sorted(group, key=lambda s: (s.departure, s.delay)):
                if state.delay < least_delay:
                    states.append(state)
                    least_delay = state.delay
        if not states:
            return None
        previous = index

    if objective is Objective.DELAY:
        best = min(states, key=lambda s: (s.delay, s.premium, s.departure))
    elif objective is Objective.PRODUCTION:
        best = min(states, key=lambda s: (s.premium, s.delay, s.departure))
    else:
        best = min(states, key=lambda s: (s.delay + s.premium, s.premium, s.departure))
    return tuple(Visit(index, Mode.FAST if best.fast_mask & (1 << position) else Mode.STANDARD)
                 for position, index in enumerate(order))
