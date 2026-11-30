"""固定 C101 的生产工时和车队上限，逐档求解并绘制加速附加费的影响。"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import partial
from math import ceil, floor, isclose, isfinite, log10
from os import cpu_count, environ
from pathlib import Path
from random import Random
from time import perf_counter

from solve_single_instance import (
    DATASET_DIR, DEFAULT_REMOVAL, DEFAULT_T, Instance, Mode, Production, Solution,
    evaluate_route, optimize_fixed_route, read_instance_data, removal_counts, run_alns,
)
from plot_single_speed_cost_vs_mu import COEFFICIENTS, solve_at_coefficient


DATA_FILE = DATASET_DIR / "C101.dat"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "独立运行" / "加速费" / "C101加速费用敏感性折线.png"
STANDARD_MU = 5.0
FAST_MU = 3.0
REFERENCE_FEE = Production(mu=STANDARD_MU, fast_time=FAST_MU).fast_fee
DEFAULT_FEES = (0.25, 0.50, 0.75, 1, 1.5, 2, *range(3, 17), 18, 20)

RouteOrders = tuple[tuple[int, ...], ...]


def route_orders(solution: Solution) -> RouteOrders:
    """提取客户访问顺序。同规格车辆交换路线后视为同一方案。"""
    return tuple(sorted(tuple(visit.customer for visit in route) for route in solution.routes))


def build_starting_plans(instance: Instance, iterations: int, seed: int,
                         workers: int, *, t_percent: float = DEFAULT_T,
                         removal_percent: tuple[int, int] = DEFAULT_REMOVAL) -> dict[RouteOrders, str]:
    """复用单速实验的搜索方法，只取客户访问顺序作为所有费率共用的起点。"""
    jobs = [(instance, mu, iterations, seed) for mu in COEFFICIENTS]
    solve = partial(solve_at_coefficient, t_percent=t_percent, removal_percent=removal_percent)
    if workers == 1:
        solutions = list(map(solve, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            solutions = list(pool.map(solve, jobs))

    plans = {}
    for mu, solution in zip(COEFFICIENTS, solutions, strict=True):
        if solution is not None:
            plans.setdefault(route_orders(solution), f"single_speed_mu_{mu:g}")
    if not plans:
        raise ValueError("未找到能满足原文件车辆上限的起始路线")
    return plans


def with_fee(instance: Instance, fee: float) -> Instance:
    # 求解器的 premium_rate 按标准工时计费，实验横轴直接使用单位需求附加费。
    return replace(instance, production=Production(mu=STANDARD_MU, fast_time=FAST_MU,
                                                    premium_rate=fee / STANDARD_MU))


def fast_demand(instance: Instance, solution: Solution) -> float:
    return sum(instance.customers[visit.customer].demand for route in solution.routes
               for visit in route if visit.mode is Mode.FAST)


def reprice_plan(instance: Instance, orders: RouteOrders) -> Solution:
    """在当前费率下重新优化每条路线的生产模式。"""
    routes = []
    cost = 0.0
    for order in orders:
        route = optimize_fixed_route(instance, order)
        if route is None:
            raise RuntimeError("候选路线的生产排程违反硬约束")
        score = evaluate_route(instance, route)
        if score is None:
            raise RuntimeError("重新排产后的路线违反硬约束")
        routes.append(route)
        cost += score.objective
    return Solution(tuple(routes), cost)


def best_priced_plan(instance: Instance, candidates: dict[RouteOrders, str]) -> tuple[Solution, str]:
    return min(
        ((reprice_plan(instance, orders), source) for orders, source in candidates.items()),
        key=lambda plan: (plan[0].objective, fast_demand(instance, plan[0])),
    )


def solve_at_fee(instance: Instance, fee: float, starting_plans: dict[RouteOrders, str],
                 iterations: int, seed: int, *, t_percent: float = DEFAULT_T,
                 removal_percent: tuple[int, int] = DEFAULT_REMOVAL) -> tuple[Solution, float]:
    started = perf_counter()
    priced = with_fee(instance, fee)
    initial, _ = best_priced_plan(priced, starting_plans)
    best = run_alns(priced, initial, Random(seed), iterations=iterations,
                    t_percent=t_percent, removal_percent=removal_percent)
    return best, perf_counter() - started


def summarize_fee(instance: Instance, fee: float, plan: Solution, source: str,
                  direct: Solution, runtime: float) -> dict:
    assigned = sorted(visit.customer for route in plan.routes for visit in route)
    if len(plan.routes) != instance.file_vehicles or assigned != list(range(len(instance.customers))):
        raise RuntimeError("实验结果使用的车辆槽位或客户覆盖有误")

    routes = []
    distance = delay = surcharge = 0.0
    for route in plan.routes:
        if not route:
            continue
        score = evaluate_route(instance, route)
        if score is None:
            raise RuntimeError("选中的配送路线违反容量或返仓约束")
        distance += score.distance
        delay += score.delay
        surcharge += score.premium
        routes.append({
            "customer_sequence": [instance.customers[visit.customer].number for visit in route],
            "fast_customers": [instance.customers[visit.customer].number for visit in route
                               if visit.mode is Mode.FAST],
            "load": score.load,
            "return_time": score.return_time,
        })

    demand = fast_demand(instance, plan)
    if (not isclose(surcharge, fee * demand, abs_tol=1e-8)
            or not isclose(plan.objective, distance + delay + surcharge, abs_tol=1e-8)):
        raise RuntimeError("逐车费用与实验总成本不一致")

    return {
        "fee_per_demand_unit": fee,
        "total_cost": plan.objective,
        "distance": distance,
        "delay": delay,
        "fast_surcharge": surcharge,
        "fast_orders": sum(len(route["fast_customers"]) for route in routes),
        "fast_demand": demand,
        "vehicles_used": len(routes),
        "routes": routes,
        "route_source": source,
        "direct_search_cost": direct.objective,
        "search_seconds": runtime,
    }


def axis_step(span: float) -> float:
    target = span / 5
    magnitude = 10 ** floor(log10(target))
    return next(tick * magnitude for tick in (1, 2, 2.5, 5, 10) if tick * magnitude >= target)


def write_chart(path: Path, instance: Instance, points: list[dict]) -> None:
    from pypdfium2 import PdfDocument
    from reportlab.graphics import renderPDF
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing, Line, Rect, String
    from reportlab.graphics.widgets.markers import makeMarker
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    fonts = Path(environ.get("WINDIR", "C:/Windows")) / "Fonts"
    chinese = (fonts / "msyh.ttc").is_file() and (fonts / "msyhbd.ttc").is_file()
    regular, bold = "Helvetica", "Helvetica-Bold"
    if chinese:
        regular, bold = "MicrosoftYaHei", "MicrosoftYaHeiBold"
        pdfmetrics.registerFont(TTFont(regular, fonts / "msyh.ttc"))
        pdfmetrics.registerFont(TTFont(bold, fonts / "msyhbd.ttc"))

    drawing = Drawing(760, 520)
    white, ink, muted, grid, blue, teal, reference = map(HexColor, (
        "#FFFFFF", "#152B42", "#496075", "#E2EAF1", "#245DA2", "#00816E", "#6E8093",
    ))
    drawing.add(Rect(0, 0, drawing.width, drawing.height, fillColor=white, strokeColor=None))
    title = "加速生产附加费敏感性分析" if chinese else "Fast production surcharge sensitivity"
    subtitle = (f"C101  ·  {len(instance.customers)} 名客户  ·  车辆上限 {instance.file_vehicles}"
                f"  ·  标准 μ={STANDARD_MU:g}  ·  快速 μ={FAST_MU:g}" if chinese else
                f"C101  ·  {len(instance.customers)} customers  ·  Fleet limit {instance.file_vehicles}"
                f"  ·  Standard µ={STANDARD_MU:g}  ·  Fast µ={FAST_MU:g}")
    drawing.add(String(40, 480, title, fontName=bold, fontSize=22, fillColor=ink))
    drawing.add(String(40, 453, subtitle, fontName=regular, fontSize=11.5, fillColor=muted))

    fees = [point["fee_per_demand_unit"] for point in points]
    fee_span = max(fees[-1] - fees[0], fees[0] * 0.1, 0.01)
    x_step = axis_step(fee_span)
    x_min = max(0, floor((fees[0] - fee_span * 0.06) / x_step) * x_step)
    last_tick = ceil(fees[-1] / x_step) * x_step
    x_max = max(last_tick, fees[-1] + fee_span * 0.02)
    x_ticks = [x_min + i * x_step for i in range(round((last_tick - x_min) / x_step) + 1)]

    panels = (
        ("total_cost", "总成本" if chinese else "Total cost", blue, 274),
        ("fast_demand", "加速需求量" if chinese else "Demand produced in fast mode", teal, 59),
    )
    for key, label, color, y in panels:
        values = [point[key] for point in points]
        lower = 0 if key == "fast_demand" else min(values)
        upper = max(values)
        y_span = max(upper - lower, upper * 0.06, 1.0)
        y_step = axis_step(y_span)
        if key == "fast_demand":
            y_step = max(1, y_step)
        y_min = max(0, floor((lower - 0.06 * y_span) / y_step) * y_step)
        y_max = ceil((upper + 0.1 * y_span) / y_step) * y_step
        chart = LinePlot()
        chart.x, chart.y, chart.width, chart.height = 82, y, 622, 128
        chart.data = [list(zip(fees, values, strict=True))]
        chart.xValueAxis.valueMin, chart.xValueAxis.valueMax = x_min, x_max
        chart.xValueAxis.valueSteps = x_ticks
        chart.xValueAxis.labelTextFormat = "%g"
        chart.xValueAxis.visibleLabels = key == "fast_demand"
        chart.yValueAxis.valueMin, chart.yValueAxis.valueMax = y_min, y_max
        chart.yValueAxis.valueStep = y_step
        chart.yValueAxis.labelTextFormat = "%g"
        for axis in (chart.xValueAxis, chart.yValueAxis):
            axis.strokeColor = grid
            axis.labels.fontName = "Helvetica"
            axis.labels.fontSize = 10
            axis.labels.fillColor = muted
        chart.xValueAxis.labels.dy = -7
        chart.yValueAxis.visibleGrid = True
        chart.yValueAxis.gridStrokeColor = grid
        chart.lines[0].strokeColor = color
        chart.lines[0].strokeWidth = 2.25
        marker = makeMarker("FilledCircle")
        marker.fillColor, marker.strokeColor, marker.size = color, white, 5.2
        chart.lines[0].symbol = marker

        drawing.add(String(40, y + 151, label, fontName=bold, fontSize=13, fillColor=color))
        if x_min <= REFERENCE_FEE <= x_max:
            x = chart.x + chart.width * (REFERENCE_FEE - x_min) / (x_max - x_min)
            drawing.add(Line(x, y, x, y + chart.height, strokeColor=reference,
                             strokeWidth=1, strokeDashArray=[3, 3]))
            if key == "total_cost":
                default_label = f"默认费率 {REFERENCE_FEE:g}" if chinese else f"Default fee {REFERENCE_FEE:g}"
                drawing.add(String(705, y + 151, default_label, fontName=regular,
                                   fontSize=10, fillColor=muted, textAnchor="end"))
                dash_end = 698 - pdfmetrics.stringWidth(default_label, regular, 10)
                drawing.add(Line(dash_end - 14, y + 155, dash_end, y + 155,
                                 strokeColor=reference, strokeWidth=1, strokeDashArray=[3, 3]))
        if key == "fast_demand" and values[0] > 0 and 0 in values:
            first_zero = fees[values.index(0)]
            note = (f"首次无加速的采样费率 {first_zero:g}" if chinese else
                    f"First sampled fee with no acceleration {first_zero:g}")
            drawing.add(String(705, y + 151, note, fontName=regular, fontSize=10,
                               fillColor=muted, textAnchor="end"))
        drawing.add(chart)

    x_label = "每单位需求的加速附加费" if chinese else "Fast production surcharge per unit of demand"
    drawing.add(String(393, 17, x_label, textAnchor="middle", fontName=regular, fontSize=12, fillColor=ink))
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfDocument(renderPDF.drawToString(drawing)) as document:
        document[0].render(scale=2).to_pil().save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fees", type=float, nargs="+", default=DEFAULT_FEES,
                        help="每单位需求的加速附加费列表，默认扫描 0.25 至 20，包含 0.75")
    parser.add_argument("--iterations", type=int, default=10_000, help="每档费率的 ALNS 轮数")
    parser.add_argument("--seed", type=int, default=11, help="每档费率共用的随机种子")
    parser.add_argument("--t", type=float, default=DEFAULT_T, help="初始接受阈值百分数")
    parser.add_argument("--destroy-percent", type=int, nargs=2, default=DEFAULT_REMOVAL,
                        metavar=("下限", "上限"), help="每轮随机移除比例")
    parser.add_argument("--workers", type=int, default=min(6, cpu_count() or 1), help="并行进程数")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="PNG 图表路径")
    args = parser.parse_args()
    fees = sorted(set(args.fees))
    if len(fees) < 2 or any(not isfinite(fee) or fee <= 0 for fee in fees):
        parser.error("请提供至少两档不同的正有限费率")
    if args.iterations < 1 or args.workers < 1 or args.output.suffix.lower() != ".png":
        parser.error("迭代次数和进程数须为正整数，图表路径须使用 .png 扩展名")
    if not isfinite(args.t) or args.t < 0:
        parser.error("初始接受阈值须为非负有限数")

    try:
        instance = read_instance_data(DATA_FILE)
        removal = tuple(args.destroy_percent)
        removal_counts(len(instance.customers), removal)
        print("Preparing common route orders from the single-speed search", flush=True)
        starting_plans = build_starting_plans(instance, args.iterations, args.seed, args.workers,
                                             t_percent=args.t, removal_percent=removal)
        solve = partial(solve_at_fee, t_percent=args.t, removal_percent=removal)
        print(f"C101 | {len(instance.customers)} customers | fleet limit {instance.file_vehicles} | "
              f"{len(fees)} fees | {args.iterations} iterations per fee", flush=True)
        searches = {}
        if args.workers == 1:
            for fee in fees:
                searches[fee] = solve(instance, fee, starting_plans, args.iterations, args.seed)
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(fees))) as pool:
                jobs = {pool.submit(solve, instance, fee, starting_plans,
                                    args.iterations, args.seed): fee for fee in fees}
                for job in as_completed(jobs):
                    fee = jobs[job]
                    solution, runtime = searches[fee] = job.result()
                    print(f"[{len(searches)}/{len(fees)}] fee={fee:g}  search_cost={solution.objective:.2f}  "
                          f"time={runtime:.2f}s", flush=True)

        # 同一批可行路线给每个费率公平比较，保留按当前费率重新排产后的最低成本。
        candidates = starting_plans.copy()
        for fee in fees:
            candidates.setdefault(route_orders(searches[fee][0]), f"fee_{fee:g}")
        points = []
        for fee in fees:
            priced = with_fee(instance, fee)
            plan, source = best_priced_plan(priced, candidates)
            points.append(summarize_fee(priced, fee, plan, source, *searches[fee]))

        write_chart(args.output, instance, points)
        data = {
            "instance": DATA_FILE.stem,
            "customer_count": len(instance.customers),
            "vehicle_limit": instance.file_vehicles,
            "capacity": instance.capacity,
            "return_deadline": instance.horizon,
            "total_demand": sum(customer.demand for customer in instance.customers),
            "standard_mu": STANDARD_MU,
            "fast_mu": FAST_MU,
            "reference_fee_per_demand_unit": REFERENCE_FEE,
            "iterations_per_fee": args.iterations,
            "seed": args.seed,
            "initial_threshold_percent": args.t,
            "removal_percent": removal,
            "starting_plan_count": len(starting_plans),
            "candidate_plan_count": len(candidates),
            "points": points,
        }
        args.output.with_suffix(".json").write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
        )
    except ImportError:
        parser.error("绘图需要 reportlab 和 pypdfium2")
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    for point in points:
        print(f"fee={point['fee_per_demand_unit']:g}  total_cost={point['total_cost']:.2f}  "
              f"fast_demand={point['fast_demand']:g}  fast_orders={point['fast_orders']}")
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
