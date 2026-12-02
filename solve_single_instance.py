"""求解器入口。

重构后本文件是**兼容层**：真正的实现已迁到 `vrp_alns_dp` 包，这里保留原来的
函数名与签名，让 5 个实验脚本无需任何改动即可继续运行。

新的调用方式（推荐给后续实验）::

    from vrp_alns_dp import (Policy, Problem, Production, SolverSettings,
                             evaluate_route, run_alns, initial_solution)

    problem = Problem(instance, Policy.dual(Production()), cap=instance.file_vehicles)
    initial, status = initial_solution(problem, rng, restarts=150)
    best = run_alns(problem, initial, rng, SolverSettings(10000, 2.5, (5, 30)))

各层职责见 `vrp_alns_dp/__init__.py`。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from math import isfinite
from pathlib import Path
from random import Random
from time import perf_counter

from mprp_config import SETTINGS
from vrp_alns_dp import alns as _alns
from vrp_alns_dp import construction as _construction
from vrp_alns_dp import evaluation as _evaluation
from vrp_alns_dp import operators as _operators
from vrp_alns_dp.evaluation import (
    EPSILON,
    Objective,
    RouteResult,
    Solution,
    Stop,
    evaluate_route as _evaluate_route,
    optimize_fixed_route as _optimize_fixed_route,
)
from vrp_alns_dp.model import MODES, Customer, Mode, Route, Visit
from vrp_alns_dp.model import Instance as CoreInstance
from vrp_alns_dp.problem import CapRule, Policy, Problem, Production

# ---------------------------------------------------------------- 兼容别名

RouteObjective = Objective
DEFAULT_PRODUCTION = Production(SETTINGS.standard_mu, SETTINGS.fast_mu, SETTINGS.premium_rate)

DATASETS = Path(__file__).resolve().parent / "datasets"
DATASET_MU = SETTINGS.dataset_mu
DATASET_DIR = DATASETS / SETTINGS.dataset_dir
DEFAULT_FILE = DATASET_DIR / SETTINGS.case

DEFAULT_T = SETTINGS.t_percent
DEFAULT_REMOVAL = SETTINGS.removal_percent
DEFAULT_ITERATIONS = SETTINGS.iterations
DEFAULT_RESTARTS = SETTINGS.restarts


# ---------------------------------------------------------------- 兼容数据视图


@dataclass(frozen=True)
class Instance:
    """旧版算例视图：题目的纯数据 + 本次生产参数 + 参考车队。

    新代码应直接使用 `vrp_alns_dp.model.Instance` 与 `vrp_alns_dp.problem.Problem`；
    这里保留是为了兼容已冻结的脚本层（它们会读 `instance.production` / `.fleet_routes`）。
    """

    core: CoreInstance
    production: Production = DEFAULT_PRODUCTION
    fleet_routes: tuple[Route, ...] = field(default=())

    @property
    def customers(self) -> tuple[Customer, ...]:
        return self.core.customers

    @property
    def distances(self) -> tuple[tuple[float, ...], ...]:
        return self.core.distances

    @property
    def capacity(self) -> float:
        return self.core.capacity

    @property
    def horizon(self) -> float:
        return self.core.horizon

    @property
    def file_mu(self) -> int:
        return self.core.file_mu

    @property
    def file_vehicles(self) -> int:
        return self.core.file_vehicles

    @property
    def depot(self) -> int:
        return self.core.depot

    @property
    def vehicles(self) -> int:
        """车辆上限：算例文件给定的最大车辆数（论文 §5.1 的口径）。"""
        return self.core.file_vehicles

    @property
    def reference_vehicles(self) -> int:
        """按本次标准工时构造的参考车队条数，仅用于对照与兜底。"""
        return len(self.fleet_routes)


def _problem(instance: Instance, standard_mu: float | None = None,
             cap: int | None = None, production: Production | None = None) -> Problem:
    """把旧视图翻译成新口径对象。"""
    prod = production or instance.production
    policy = Policy.dual(prod) if standard_mu is None else Policy.uniform(prod, standard_mu)
    return Problem(instance.core, policy, instance.vehicles if cap is None else cap, CapRule.FILE)


# ---------------------------------------------------------------- 读取


def read_instance_data(path: Path, production: Production = DEFAULT_PRODUCTION) -> Instance:
    """只读数据、不构造参考车队。"""
    from vrp_alns_dp.io_instances import read_instance_data as _read

    return Instance(_read(path, SETTINGS.dataset_mu), production)


def read_instance(path: Path, production: Production = DEFAULT_PRODUCTION) -> Instance:
    """读取算例并尝试构造参考车队（失败不影响上限，参考车队仅作兜底）。"""
    instance = read_instance_data(path, production)
    try:
        fleet = _construction.reference_fleet(_problem(instance))
    except (ValueError, RuntimeError):
        fleet = ()
    return replace(instance, fleet_routes=fleet)


# ---------------------------------------------------------------- 评价与排产


def evaluate_route(instance: Instance, route: Route, details: bool = False, *,
                   enforce_horizon: bool = True,
                   standard_mu: float | None = None) -> RouteResult | None:
    problem = _problem(instance, standard_mu)
    return _evaluate_route(problem, route, details, enforce_horizon=enforce_horizon)


def optimize_fixed_route(instance: Instance, order: tuple[int, ...],
                         objective: RouteObjective = RouteObjective.TOTAL) -> Route | None:
    return _optimize_fixed_route(_problem(instance), order, objective)


# ---------------------------------------------------------------- 构造与算子


def score_standard_insertion(instance: Instance, route: Route) -> RouteResult | None:
    from vrp_alns_dp.construction import _score_with_fast_fallback

    return _score_with_fast_fallback(_problem(instance), route)


def insertion_scorer(instance: Instance, standard_mu: float | None):
    problem = _problem(instance, standard_mu)
    return lambda route: _construction.insertion_score(problem, route)


def greedy_fleet_routes(instance: Instance, *, standard_mu: float | None = None) -> tuple[Route, ...]:
    return _construction.reference_fleet(_problem(instance, standard_mu))


def random_destroy(routes: tuple[Route, ...], count: int, rng: Random):
    return _operators.random_destroy(None, routes, count, rng)


def geo_destroy(instance: Instance, routes: tuple[Route, ...], count: int, rng: Random):
    return _operators.geo_destroy(_problem(instance), routes, count, rng)


def random_repair(instance: Instance, partial: tuple[Route, ...], pending: list[int],
                  rng: Random, *, shuffle_customers: bool = True,
                  standard_mu: float | None = None) -> Solution | None:
    return _operators.random_repair(_problem(instance, standard_mu), partial, pending, rng,
                                    shuffle_customers=shuffle_customers)


def prepare_initial(instance: Instance, rng: Random,
                    restarts: int = DEFAULT_RESTARTS) -> tuple[Solution | None, str]:
    return _construction.initial_solution(_problem(instance), rng, restarts,
                                          reference=instance.fleet_routes)


def removal_counts(customer_count: int, percentages: tuple[int, int]) -> tuple[int, int]:
    return _alns.removal_counts(customer_count, percentages)


def run_alns(instance: Instance, initial: Solution, rng: Random,
             *, iterations: int, t_percent: float, removal_percent: tuple[int, int],
             standard_mu: float | None = None, use_adaptive: bool = True,
             on_best_cost=None) -> Solution:
    settings = _alns.SolverSettings(iterations, t_percent, removal_percent)
    destroy = ("random", "geo") if use_adaptive else ("random",)
    return _alns.run_alns(_problem(instance, standard_mu), initial, rng, settings,
                          destroy=destroy, on_best_cost=on_best_cost)


# ---------------------------------------------------------------- 文本输出


def describe_fleet(instance: Instance) -> str:
    """显示车辆上限（文件给定）、参考车队条数以及两者是否一致。"""
    cap = instance.vehicles
    reference = instance.reference_vehicles
    note = "" if reference <= cap else f"，超出上限 {reference - cap} 辆（口径不同，不采用）"
    return (f"数据 μ={instance.file_mu}，车辆上限 {cap} 辆（文件给定），"
            f"按标准工时构造的参考车队 {reference} 辆{note}")


def print_solution(instance: Instance, best: Solution, details: bool) -> None:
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
        numbers = sorted(instance.customers[v.customer].number for route in best.routes
                         for v in route if v.mode is mode)
        customers = "，客户编号 " + "、".join(map(str, numbers)) if details and numbers else ""
        print(f"  {mode.value}模式 {len(numbers)} 单{customers}")
    print(f"  使用车辆 {len(scores)}/{instance.vehicles}，最晚返仓 {max(s.return_time for _, s in scores):.2f}")
    if details:
        for vehicle, score in scores:
            print(f"  车辆 {vehicle}，载量 {score.load:g}，返仓 {score.return_time:.2f}")
            print("  客户  生产模式   开始打印   打印完成   车辆到达   开始服务   离开客户   延误")
            for stop in score.stops:
                print(f"  {stop.customer:4}  {stop.mode.value}" + "".join(f"{value:11.2f}" for value in stop[2:]))


# ---------------------------------------------------------------- 命令行


def add_production_arguments(parser: argparse.ArgumentParser) -> None:
    """求解与调参共用参数定义，保证两种入口采用相同的工时和费用口径。"""
    parser.add_argument("--mu", type=float, default=DEFAULT_PRODUCTION.mu,
                        help=f"标准模式单位打印工时，默认 {DEFAULT_PRODUCTION.mu:g}")
    fast = parser.add_mutually_exclusive_group()
    fast.add_argument("--fast-mu", type=float, default=DEFAULT_PRODUCTION.fast_time,
                      help=f"快速模式单位打印工时，默认 {DEFAULT_PRODUCTION.fast_time:g}")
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--file", type=Path, default=DEFAULT_FILE, help="算例文件")
    add_production_arguments(parser)
    parser.add_argument("--t", type=float, default=DEFAULT_T, help="初始接受阈值，例如 10 表示 10%%")
    parser.add_argument("--destroy-percent", type=int, nargs=2, default=DEFAULT_REMOVAL,
                        metavar=("下限", "上限"), help="每轮随机移除比例的两个端点")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS, help="迭代轮数")
    parser.add_argument("--seed", type=int, default=SETTINGS.seed, help="随机种子")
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
