"""一车一台打印机的移动生产配送求解器。

本项目使用论文算法 1 的阈值接受规则，先按标准速度随机插回，再固定路线优化打印模式。
可直接运行本文件求解一个算例，其他实验脚本也从这里导入求解函数。
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from math import hypot, inf, isfinite
from pathlib import Path
from random import Random
from time import perf_counter
from typing import NamedTuple


DATASETS = Path(__file__).resolve().parent / "datasets"
DATASET_MU = 3               # 数据文件末行的 μ，统一读取这一组客户和仓库数据
DATASET_DIR = DATASETS / f"MPRP_c++_50_1_{DATASET_MU}"
DEFAULT_FILE = DATASET_DIR / "R101.dat"

DEFAULT_T = 10.0           # 论文表 1 的参考初始接受阈值，单位是百分数
DEFAULT_REMOVAL = (10, 40)  # 原论文给出的参考移除比例，单位也是百分数
DEFAULT_RESTARTS = 150
EPSILON = 1e-8              # 仅用于容量和返仓约束的浮点容差


class Mode(Enum):
    """每位客户的订单只在这两种生产模式中选择。"""
    STANDARD = "标准"
    FAST = "快速"


MODES = tuple(Mode)


class RouteObjective(Enum):
    DELAY = "Min Delay"
    PRODUCTION = "Min Production"
    TOTAL = "Min Total Cost"


@dataclass(frozen=True)
class Production:
    """直接填写两种模式的单位打印工时，订单的生产模式由搜索选择。"""
    mu: float = 5.0               # 标准生产系数，可直接填写
    fast_time: float = 3.0        # 快速生产系数，可直接填写
    premium_rate: float = 0.15     # 每单位标准打印工时对应的快速附加费
    fast_fee: float = field(init=False)

    def __post_init__(self) -> None:
        if not isfinite(self.mu) or self.mu <= 0:
            raise ValueError("标准单位工时 μ 须为正且有限")
        if not 0 < self.fast_time < self.mu:
            raise ValueError("快速单位工时须大于 0 且小于标准单位工时")
        if not isfinite(self.premium_rate) or self.premium_rate <= 0:
            raise ValueError("快速附加费系数须为正且有限")
        # 快速订单的附加费按标准单位工时和费用系数计算。
        fast_fee = self.mu * self.premium_rate
        if not isfinite(fast_fee) or fast_fee <= 0:
            raise ValueError("每单位需求的快速附加费超出数值范围")
        object.__setattr__(self, "fast_fee", fast_fee)

    def describe(self) -> str:
        return (f"生产系数 μ = {self.fast_time:g}、{self.mu:g}，"
                "分别为快速和标准生产每单位需求的打印工时。"
                f"每单位需求附加费为标准 0、快速 {self.fast_fee:g}"
                f"（系数 {self.premium_rate:g}）。")


DEFAULT_PRODUCTION = Production()


def add_production_arguments(parser: argparse.ArgumentParser) -> None:
    """求解与调参共用参数定义，保证两种入口采用相同的工时和费用口径。"""
    parser.add_argument("--mu", type=float, default=DEFAULT_PRODUCTION.mu,
                        help=f"标准模式单位打印工时，默认 {DEFAULT_PRODUCTION.mu:g}")
    fast = parser.add_mutually_exclusive_group()
    fast.add_argument("--fast-mu", type=float, default=DEFAULT_PRODUCTION.fast_time,
                      help=f"快速模式单位打印工时，默认 {DEFAULT_PRODUCTION.fast_time:g}")
    # 兼容旧报告中的复现命令。新实验直接填写快速单位工时。
    fast.add_argument("--speedup", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--premium", type=float, default=DEFAULT_PRODUCTION.premium_rate,
                        help="快速模式每单位需求的附加费为此系数乘以 μ，默认系数 0.15")


def production_from_args(args: argparse.Namespace) -> Production:
    """读取两种单位工时，并将旧命令显式指定的倍数换算为单位工时。"""
    fast_time = args.fast_mu
    if args.speedup is not None:
        if not isfinite(args.speedup) or args.speedup <= 1:
            raise ValueError("快速模式的加速倍数须大于 1 且有限")
        fast_time = args.mu / args.speedup
    return Production(mu=args.mu, fast_time=fast_time, premium_rate=args.premium)


@dataclass(frozen=True)
class Customer:
    number: int                 # 数据文件里的客户编号
    x: float
    y: float
    demand: float
    ready: float                # 最早开始服务时刻
    due: float                  # 超过此时刻开始服务会产生延误
    service: float


@dataclass(frozen=True)
class Instance:
    customers: tuple[Customer, ...]
    distances: tuple[tuple[float, ...], ...]
    capacity: float
    horizon: float              # 最迟返仓时刻
    file_mu: int                # 原文件的工时系数，用于区分数据版本
    file_vehicles: int          # 文件记录的车辆数，用于检查文件格式和对照
    production: Production      # 车队构造、路线排程和费用计算共用同一组参数
    fleet_routes: tuple[Route, ...] = ()

    @property
    def vehicles(self) -> int:
        """车辆上限取算例文件给定的最大车辆数。

        论文 §5.1：文件里的车辆数是该算例允许的**最大车辆数**，由作者在生成算例时
        用贪心顺序插入算法的路线条数决定，是算例的固有属性。求解阶段必须直接读取，
        不能再用本次的工时参数重算——参考车队是按标准工时 µ_s 构造的，而算例是按
        原文件 µ 生成的，两者口径不同，重算会得到偏大的车队规模。
        """
        return self.file_vehicles

    @property
    def reference_vehicles(self) -> int:
        """按本次工时参数构造的参考车队路线条数。

        仅用于对照与兜底：它按标准工时构造，可能与文件给定的车辆上限不一致
        （例如 RC101 文件为 17 辆，按 µ_s=5 需要 18 辆）。当它超过上限时不能使用。
        """
        return len(self.fleet_routes)


class Visit(NamedTuple):
    customer: int               # customers 的下标，输出时转换成原始编号
    mode: Mode                  # 订单的决策变量，取标准或快速


Route = tuple[Visit, ...]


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


@dataclass(frozen=True)
class Solution:
    routes: tuple[Route, ...]
    objective: float


def read_instance_data(path: Path, production: Production = DEFAULT_PRODUCTION) -> Instance:
    """读取算例数据和距离矩阵。"""
    rows = [line.split() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(rows) < 8 or any(len(row) != 1 for row in rows[:5] + rows[-1:]):
        raise ValueError("数据格式有误，需要五项表头及末行工时系数")
    n, printers, file_vehicles = (int(row[0]) for row in rows[:3])
    capacity, horizon = (float(row[0]) for row in rows[3:5])
    file_mu = float(rows[-1][0])
    if (n, printers) != (50, 1) or file_mu != DATASET_MU:
        raise ValueError(f"请选择 50 客户、每车一台打印机且文件 μ={DATASET_MU} 的算例")
    if file_vehicles < 1 or any(not isfinite(value) or value <= 0 for value in (capacity, horizon)):
        raise ValueError("车辆数、容量和返仓时限必须为正数")

    nodes = rows[5:-1]
    if len(nodes) != n + file_vehicles or any(len(row) != 7 for row in nodes):
        raise ValueError("客户或仓库行数有误，每行应有七个字段")
    points = tuple(Customer(int(row[0]), *map(float, row[1:])) for row in nodes)
    customers, depots = points[:n], points[n:]
    depot = depots[0]
    if len({customer.number for customer in customers}) != n:
        raise ValueError("客户编号有重复")
    for customer in customers:
        data = (customer.x, customer.y, customer.demand, customer.ready, customer.due, customer.service)
        if (not all(map(isfinite, data)) or customer.demand <= 0
                or not 0 <= customer.ready <= customer.due or customer.service < 0):
            raise ValueError(f"客户 {customer.number} 的坐标、需求、时间窗或服务时长有误")
    if (not all(map(isfinite, (depot.x, depot.y))) or
            any((p.x, p.y, p.demand, p.service) != (depot.x, depot.y, 0, 0) for p in depots)):
        raise ValueError("仓库行应使用相同坐标，且需求和服务时长为零")

    # 仓库在文件中重复写出。距离矩阵只存一份仓库，将其放在客户之后。
    locations = customers + (depot,)
    distances = tuple(tuple(hypot(a.x - b.x, a.y - b.y) for b in locations) for a in locations)
    return Instance(customers, distances, capacity, horizon, int(file_mu), file_vehicles, production)


def read_instance(path: Path, production: Production = DEFAULT_PRODUCTION) -> Instance:
    """读取算例并按本次生产参数构造参考车队。"""
    instance = read_instance_data(path, production)
    try:
        fleet_routes = greedy_fleet_routes(instance)
    except ValueError as error:
        raise ValueError(f"{path.name}，{error}") from error
    return replace(instance, fleet_routes=fleet_routes)


def evaluate_route(instance: Instance, route: Route, details: bool = False,
                   *, enforce_horizon: bool = True, standard_mu: float | None = None) -> RouteResult | None:
    """按配送顺序串行打印，计算路线费用，并检查容量和返仓时限。"""
    load = print_end = departure = distance = delay = premium = 0.0
    stops = []
    production = instance.production
    standard_time = production.mu if standard_mu is None else standard_mu
    fast = Mode.FAST
    depot = previous = len(instance.customers)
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
        if visit.mode is fast:
            print_end += customer.demand * production.fast_time
            premium += customer.demand * production.fast_fee
        else:
            print_end += customer.demand * standard_time
        # 车辆到达、打印完工且时间窗已开启，三项都满足才能服务。
        start = max(arrival, print_end, customer.ready)
        departure = start + customer.service
        late = max(0.0, start - customer.due)
        delay += late
        if details:
            stops.append(Stop(customer.number, visit.mode, print_start, print_end, arrival, start, departure, late))
        previous = visit.customer
    back = instance.distances[previous][depot]
    if enforce_horizon and departure + back > instance.horizon + EPSILON:
        return None
    return RouteResult(load, distance + back, delay, premium, departure + back, tuple(stops))


class ProductionState(NamedTuple):
    print_end: float
    departure: float
    delay: float
    premium: float
    fast_mask: int


def optimize_fixed_route(instance: Instance, order: tuple[int, ...],
                         objective: RouteObjective = RouteObjective.TOTAL) -> Route | None:
    """固定客户和配送顺序，求满足返仓限制的最优生产模式组合。"""
    standard = tuple(Visit(index, Mode.STANDARD) for index in order)
    standard_score = evaluate_route(instance, standard)
    if not order or (standard_score is not None
                     and (standard_score.delay == 0 or objective is RouteObjective.PRODUCTION)):
        return standard
    load = sum(instance.customers[index].demand for index in order)
    if load > instance.capacity + EPSILON:
        return None

    production = instance.production
    depot = len(instance.customers)
    deadlines = [instance.horizon - instance.distances[order[-1]][depot]]
    for previous, following in zip(reversed(order[:-1]), reversed(order[1:])):
        deadlines.append(deadlines[-1] - instance.distances[previous][following]
                         - instance.customers[following].service)
    deadlines.reverse()

    states = [ProductionState(0, 0, 0, 0, 0)]
    previous = depot
    for position, (index, deadline) in enumerate(zip(order, deadlines, strict=True)):
        customer = instance.customers[index]
        leg = instance.distances[previous][index]
        durations = (customer.demand * production.mu, customer.demand * production.fast_time)
        fees = (0.0, customer.demand * production.fast_fee)
        groups: dict[tuple[float, float], list[ProductionState]] = {}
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
                candidate = ProductionState(print_end, departure, delay, premium,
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

    if objective is RouteObjective.DELAY:
        best = min(states, key=lambda s: (s.delay, s.premium, s.departure))
    elif objective is RouteObjective.PRODUCTION:
        best = min(states, key=lambda s: (s.premium, s.delay, s.departure))
    else:
        best = min(states, key=lambda s: (s.delay + s.premium, s.premium, s.departure))
    return tuple(Visit(index, Mode.FAST if best.fast_mask & (1 << position) else Mode.STANDARD)
                 for position, index in enumerate(order))


def score_standard_insertion(instance: Instance, route: Route) -> RouteResult | None:
    """按标准生产评价候选顺序，用最快返仓时间判断后续排速是否还有可行解。"""
    score = evaluate_route(instance, route, enforce_horizon=False)
    if score is None or score.return_time <= instance.horizon + EPSILON:
        return score
    fastest = tuple(Visit(visit.customer, Mode.FAST) for visit in route)
    if evaluate_route(instance, fastest) is None:
        return None
    return score


def insertion_scorer(instance: Instance, standard_mu: float | None):
    """根据实验口径选择插入评估器。"""
    if standard_mu is None:
        return lambda route: score_standard_insertion(instance, route)
    return lambda route: evaluate_route(instance, route, standard_mu=standard_mu)


def greedy_fleet_routes(instance: Instance, *, standard_mu: float | None = None) -> tuple[Route, ...]:
    """按论文 §5.1 的思路逐条构造可行路线，路线数即为车队上限。"""
    score_insertion = insertion_scorer(instance, standard_mu)
    single_routes = []
    for index, customer in enumerate(instance.customers):
        route = (Visit(index, Mode.STANDARD),)
        score = score_insertion(route)
        if score is None:
            raise ValueError(f"客户 {customer.number} 按参考规则单独配送也无法满足容量或返仓时限")
        single_routes.append((route, score))

    depot = len(instance.customers)
    pending = list(range(depot))
    routes = []
    while pending:
        # 用尚未服务且离仓库最远的客户开始一条新路线。
        seed = max(pending, key=lambda index: instance.distances[depot][index])
        pending.remove(seed)
        route, score = single_routes[seed]
        while pending:
            best = None
            best_cost = inf
            # 当前路线固定，每次比较所有待安排客户的插入位置。
            # 新路线的行驶距离与延误之和越小，插入引起的目标增量就越小。
            for index in pending:
                if score.load + instance.customers[index].demand > instance.capacity + EPSILON:
                    continue
                single_customer_route, _ = single_routes[index]
                for position in range(len(route) + 1):
                    trial = route[:position] + single_customer_route + route[position:]
                    trial_score = score_insertion(trial)
                    if trial_score is None:
                        continue
                    cost = trial_score.distance + trial_score.delay
                    if cost < best_cost:
                        best = index, trial, trial_score
                        best_cost = cost
            # 当前路线没有可行的插入位置时，将它封存，再开始下一条路线。
            if best is None:
                break
            index, route, score = best
            pending.remove(index)
        if standard_mu is None:
            optimized = optimize_fixed_route(instance, tuple(visit.customer for visit in route))
            if optimized is None:
                raise RuntimeError("参考路线无法在固定顺序下完成生产排程")
            route = optimized
        routes.append(route)
    return tuple(routes)


def describe_fleet(instance: Instance) -> str:
    """显示车辆上限（文件给定）、参考车队条数以及两者是否一致。"""
    cap = instance.vehicles
    reference = instance.reference_vehicles
    note = "" if reference <= cap else f"，超出上限 {reference - cap} 辆（口径不同，不采用）"
    return (f"数据 μ={instance.file_mu}，车辆上限 {cap} 辆（文件给定），"
            f"按标准工时构造的参考车队 {reference} 辆{note}")


def random_destroy(routes: tuple[Route, ...], count: int, rng: Random) -> tuple[tuple[Route, ...], list[int]]:
    """把整份解的客户汇在一起，无放回抽取 count 个作为待修复客户。"""
    removed = rng.sample([visit.customer for route in routes for visit in route], count)
    removed_set = set(removed)
    partial = tuple(tuple(visit for visit in route if visit.customer not in removed_set) for route in routes)
    return partial, removed


def geo_destroy(instance: Instance, routes: tuple[Route, ...], count: int,
                rng: Random) -> tuple[tuple[Route, ...], list[int]]:
    """移除一个随机种子客户，以及离它最近的 count-1 个客户。

    对应论文 §4.1.2 的 Geo Removal（Shaw removal 的地理版本）。与随机移除相比，
    它能把一个地理簇整块打碎重排，对聚集型算例更有效。
    """
    assigned = [visit.customer for route in routes for visit in route]
    if count >= len(assigned):
        removed = list(assigned)
    else:
        seed = rng.choice(assigned)
        ranked = sorted((index for index in assigned if index != seed),
                        key=lambda index: instance.distances[seed][index])
        removed = [seed] + ranked[:count - 1]
    removed_set = set(removed)
    partial = tuple(tuple(visit for visit in route if visit.customer not in removed_set) for route in routes)
    return partial, removed



def random_repair(instance: Instance, partial: tuple[Route, ...], pending: list[int],
                  rng: Random, *, shuffle_customers: bool = True,
                  standard_mu: float | None = None) -> Solution | None:
    """用标准模式插入全部订单。双速实验随后在固定路线上优化生产模式。"""
    score_insertion = insertion_scorer(instance, standard_mu)
    routes = [tuple(Visit(visit.customer, Mode.STANDARD) for visit in route) for route in partial]
    scores = []
    for route in routes:
        score = score_insertion(route)
        if score is None:
            return None
        scores.append(score)
    if shuffle_customers:
        rng.shuffle(pending)
    for customer in pending:
        demand = instance.customers[customer].demand
        # 先按剩余载量缩小候选范围。插入后重新计算整条路线，因为后续订单的打印和服务时间也会变化。
        # 空路线保留一个插入位置，因此仍可启用尚未使用的车辆。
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
            score = score_insertion(trial)
            if score is not None:
                routes[vehicle], scores[vehicle] = trial, score
                break
        else:
            # 当前插法无法把所有客户放回时，整轮候选作废。
            return None
    if standard_mu is not None:
        return Solution(tuple(routes), sum(score.objective for score in scores))
    optimized_routes = []
    cost = 0.0
    for route in routes:
        optimized = optimize_fixed_route(instance, tuple(visit.customer for visit in route))
        if optimized is None:
            return None
        score = evaluate_route(instance, optimized)
        if score is None:
            return None
        optimized_routes.append(optimized)
        cost += score.objective
    return Solution(tuple(optimized_routes), cost)


def prepare_initial(instance: Instance, rng: Random,
                    restarts: int = DEFAULT_RESTARTS) -> tuple[Solution | None, str]:
    """先用必要条件检查不可行，再为搜索准备一份完整的初始解。"""
    demand = sum(c.demand for c in instance.customers)
    if demand > instance.vehicles * instance.capacity + EPSILON:
        return None, "总需求超出车队容量"
    if demand * instance.production.fast_time > instance.vehicles * instance.horizon + EPSILON:
        return None, "全部使用快速模式时的打印工时仍超出车队可用时间"
    ids = list(range(len(instance.customers)))
    for index in ids:
        if evaluate_route(instance, (Visit(index, Mode.FAST),)) is None:
            return None, f"客户 {instance.customers[index].number} 单独配送也无法按时返仓或满足容量"

    if instance.vehicles == 1:
        ordered = sorted(ids, key=lambda i: (instance.customers[i].due, instance.customers[i].ready))
        route = optimize_fixed_route(instance, tuple(ordered))
        if route is not None:
            score = evaluate_route(instance, route)
            if score is not None:
                return Solution((route,), score.objective), "可行"
    empty = ((),) * instance.vehicles
    for _ in range(restarts):
        solution = random_repair(instance, empty, ids.copy(), rng)
        if solution is not None:
            return solution, "可行"
    # 最后优先放入开窗晚、需求大的客户，给这些订单留出返仓余量。
    late_first = sorted(ids, key=lambda i: (-instance.customers[i].ready, -instance.customers[i].demand))
    for _ in range(restarts):
        solution = random_repair(instance, empty, late_first, rng, shuffle_customers=False)
        if solution is not None:
            return solution, "可行"

    # 最后用参考车队兜底：它按标准工时构造，路线条数可能超过文件给定的车辆上限，
    # 超过时不可使用（否则等于偷偷放宽了算例的车辆上限）。
    if instance.reference_vehicles and instance.reference_vehicles <= instance.vehicles:
        routes = instance.fleet_routes + ((),) * (instance.vehicles - instance.reference_vehicles)
        objective = 0.0
        for route in routes:
            score = evaluate_route(instance, route)
            if score is None:
                raise RuntimeError("参考车队路线不满足约束")
            objective += score.objective
        return Solution(routes, objective), "可行，沿用参考车队路线"
    return None, (f"在车辆上限 {instance.vehicles} 辆下未找到可行初始解"
                  f"（参考车队按标准工时构造需要 {instance.reference_vehicles} 辆）")


def removal_counts(customer_count: int, percentages: tuple[int, int]) -> tuple[int, int]:
    """论文 §4.1.2 使用算例总客户数，两个百分比端点都向下取整。"""
    lower, upper = percentages
    if not 0 < lower <= upper <= 100:
        raise ValueError("移除比例须满足 0 < 下限 ≤ 上限 ≤ 100")
    # 例如 50 客户的 25%–50% 换算为 12–25 个，两个整数端点均可抽到。
    return max(1, customer_count * lower // 100), max(1, customer_count * upper // 100)


# 移除算子的自适应权重（Ropke & Pisinger 2006）：
# 三个得分档分别是"刷新历史最优 / 优于当前解 / 被接受但更差"。
DESTROY_SCORES = (33.0, 9.0, 13.0)
WEIGHT_DECAY = 0.9          # 每段更新时的历史权重衰减系数
WEIGHT_SEGMENT = 100        # 每 100 轮更新一次权重
WEIGHT_FLOOR = 0.05         # 权重下限，避免算子被永久淘汰


def run_alns(instance: Instance, initial: Solution, rng: Random,
             *, iterations: int, t_percent: float, removal_percent: tuple[int, int],
             standard_mu: float | None = None, use_adaptive: bool = True,
             on_best_cost: Callable[[float], None] | None = None) -> Solution:
    """带自适应算子权重的 ALNS，返回历史最优可行解。

    移除算子有两个：随机移除与地理移除。``use_adaptive=True`` 时每轮按自适应权重做
    轮盘赌选择，每 WEIGHT_SEGMENT 轮按本轮得分更新权重；``use_adaptive=False`` 时始终
    只用随机移除，且不消耗额外的随机数，因此可用来复现"单算子"版本做对照。
    接受判据始终为论文算法 1 的阈值接受：相对于历史最优解，阈值随轮数线性降到 0。
    """
    if iterations < 0 or not isfinite(t_percent) or t_percent < 0:
        raise ValueError("迭代次数和初始阈值必须是非负数")
    lower, upper = removal_counts(len(instance.customers), removal_percent)
    weights = [1.0, 1.0]              # [随机移除, 地理移除]
    segment_score = [0.0, 0.0]
    segment_used = [0, 0]
    current = best = initial
    for step in range(iterations):
        # 按算法 1，首轮使用完整的 T_initial，每轮结束后递减。
        # step 从 0 开始，修复失败也消耗一轮，因此下一轮的阈值仍会降低。
        threshold = t_percent / 100 * (1 - step / iterations)
        # 按自适应权重轮盘赌选择移除算子。关闭自适应时不抽这一笔随机数，
        # 保证随机流与"只有随机移除"的版本完全一致。
        if use_adaptive:
            chosen = 0 if rng.random() * (weights[0] + weights[1]) < weights[0] else 1
        else:
            chosen = 0
        # λ1、λ2 控制每轮抽多少客户。T 与移除数量是两类不同的参数。
        count = rng.randint(lower, upper)
        if chosen == 0:
            partial, removed = random_destroy(current.routes, count, rng)
        else:
            partial, removed = geo_destroy(instance, current.routes, count, rng)
        candidate = random_repair(instance, partial, removed, rng, standard_mu=standard_mu)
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
        if use_adaptive:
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


def print_solution(instance: Instance, best: Solution, details: bool) -> None:
    """打印目标值构成、两种模式的订单数和可选的逐车排程。"""
    scores = []
    assigned = sorted(visit.customer for route in best.routes for visit in route)
    if len(best.routes) != instance.vehicles or assigned != list(range(len(instance.customers))):
        raise RuntimeError("求解结果中的客户分配有误")
    for vehicle, route in enumerate(best.routes, 1):
        if route:
            score = evaluate_route(instance, route, details)
            if score is None:
                raise RuntimeError(f"车辆 {vehicle} 的方案违反硬约束")
            scores.append((vehicle, score))
    distance = sum(score.distance for _, score in scores)
    delay = sum(score.delay for _, score in scores)
    premium = sum(score.premium for _, score in scores)
    print(f"  目标值 {best.objective:.2f}，行驶距离 {distance:.2f}，总延误 {delay:.2f}，快速生产附加费 {premium:.2f}")
    for mode in MODES:
        numbers = sorted(instance.customers[v.customer].number for route in best.routes for v in route if v.mode is mode)
        customers = "，客户编号 " + "、".join(map(str, numbers)) if details and numbers else ""
        print(f"  {mode.value}模式 {len(numbers)} 单{customers}")
    print(f"  使用车辆 {len(scores)}/{instance.vehicles}，最晚返仓 {max(s.return_time for _, s in scores):.2f}")
    if details:
        for vehicle, score in scores:
            print(f"  车辆 {vehicle}，载量 {score.load:g}，返仓 {score.return_time:.2f}")
            print("  客户  生产模式   开始打印   打印完成   车辆到达   开始服务   离开客户   延误")
            for stop in score.stops:
                print(f"  {stop.customer:4}  {stop.mode.value}" + "".join(f"{value:11.2f}" for value in stop[2:]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--file", type=Path, default=DEFAULT_FILE, help="算例文件")
    add_production_arguments(parser)
    parser.add_argument("--t", type=float, default=DEFAULT_T, help="初始接受阈值，例如 10 表示 10%%")
    parser.add_argument("--destroy-percent", type=int, nargs=2, default=DEFAULT_REMOVAL, metavar=("下限", "上限"),
                        help="每轮随机移除比例的两个端点")
    parser.add_argument("--iterations", type=int, default=10000, help="迭代轮数")
    parser.add_argument("--seed", type=int, default=11, help="随机种子")
    parser.add_argument("--operator-set", choices=("adaptive", "random"), default="adaptive",
                        help="移除算子集合：adaptive=随机+地理并启用自适应权重；random=仅随机移除")
    parser.add_argument("--details", action="store_true", help="显示逐车、逐单排程")
    args = parser.parse_args()
    if args.iterations < 0 or not isfinite(args.t) or args.t < 0:
        parser.error("迭代次数和接受阈值应为非负有限数")
    try:
        production = production_from_args(args)
        instance = read_instance(args.file, production)
        percentages = tuple(args.destroy_percent)
        lower, upper = removal_counts(len(instance.customers), percentages)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"{args.file.name}，{describe_fleet(instance)}，种子 {args.seed}，"
          f"T={args.t:g}%，每轮移除 {lower}–{upper} 个客户")
    print(production.describe())
    rng = Random(args.seed)
    started = perf_counter()
    initial, status = prepare_initial(instance, rng)
    if initial is None:
        print(f"  {status}")
        return 1
    best = run_alns(instance, initial, rng, iterations=args.iterations,
                    t_percent=args.t, removal_percent=percentages,
                    use_adaptive=args.operator_set == "adaptive")
    print_solution(instance, best, args.details)
    print(f"  耗时 {perf_counter() - started:.3f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
