"""对同一个完整算例逐档求解，绘制标准生产系数 μ=3 到 μ=5 的成本折线。"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import ceil, floor, inf, isfinite, log10
from os import cpu_count
from pathlib import Path
from random import Random

from solve_single_instance import (
    DATASET_DIR, DEFAULT_REMOVAL, DEFAULT_RESTARTS, DEFAULT_T, Instance, Route, Solution,
    evaluate_route, greedy_fleet_routes, random_repair, read_instance_data, removal_counts, run_alns,
)


DEFAULT_FILE = DATASET_DIR / "C101.dat"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "独立运行" / "单速工时" / "完整算例标准生产成本折线.png"
DEFAULT_ITERATIONS = 10_000
DEFAULT_SEED = 11
COEFFICIENTS = tuple(step / 10 for step in range(30, 51))


def solve_at_coefficient(job: tuple[Instance, float, int, int], *, t_percent: float = DEFAULT_T,
                         removal_percent: tuple[int, int] = DEFAULT_REMOVAL) -> Solution | None:
    instance, mu, iterations, seed = job
    rng = Random(seed)
    # 车队上限来自同一份原始数据文件；空路线表示尚未使用的车辆。
    vehicles = instance.file_vehicles
    try:
        greedy = greedy_fleet_routes(instance, standard_mu=mu)
    except ValueError:
        return None
    if len(greedy) <= vehicles:
        routes = greedy + ((),) * (vehicles - len(greedy))
        scores = tuple(evaluate_route(instance, route, standard_mu=mu) for route in routes)
        if any(score is None for score in scores):
            raise RuntimeError("标准生产初始路线未通过可行性检查")
        initial = Solution(routes, sum(score.objective for score in scores if score is not None))
    else:
        empty = ((),) * vehicles
        customers = list(range(len(instance.customers)))
        initial = None
        for _ in range(DEFAULT_RESTARTS):
            initial = random_repair(instance, empty, customers.copy(), rng, standard_mu=mu)
            if initial is not None:
                break
        if initial is None:
            return None
    return run_alns(instance, initial, rng, iterations=iterations,
                    t_percent=t_percent, removal_percent=removal_percent, standard_mu=mu)


def rescore_plans(instance: Instance, plans: dict[tuple[Route, ...], float], mu: float) -> dict:
    """按当前标准工时比较同一批配送方案，并保留可行的最低成本方案。"""
    lowest_cost = inf
    result = {"mu": mu, "status": "no_solution", "total_cost": None}
    for routes, source_mu in plans.items():
        scores = tuple(evaluate_route(instance, route, standard_mu=mu) for route in routes)
        if any(score is None for score in scores):
            continue
        distance = sum(score.distance for score in scores if score is not None)
        delay = sum(score.delay for score in scores if score is not None)
        if distance + delay >= lowest_cost:
            continue
        lowest_cost = distance + delay
        result = {
            "mu": mu, "status": "solved", "total_cost": lowest_cost, "distance": distance,
            "delay": delay, "source_mu": source_mu,
            "routes": [
                [instance.customers[visit.customer].number for visit in route]
                for route in routes if route
            ],
        }
    return result


def write_chart(path: Path, case: str, customers: int, vehicles: int,
                results: tuple[tuple[float, float | None], ...]) -> None:
    from pypdfium2 import PdfDocument
    from reportlab.graphics import renderPDF
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing, Rect, String
    from reportlab.graphics.widgets.markers import makeMarker
    from reportlab.lib.colors import HexColor

    points = [(mu, cost) for mu, cost in results if cost is not None]
    low, high = min(cost for _, cost in points), max(cost for _, cost in points)
    span = max(high - low, high * 0.06, 1.0)
    scale = 10 ** floor(log10(span / 5))
    step = ceil(span / (5 * scale)) * scale
    y_min = max(0, floor((low - span * 0.10) / step) * step)
    y_max = ceil((high + span * 0.19) / step) * step

    width, height = 690, 420
    drawing = Drawing(width, height)
    white, ink, muted, grid, blue = (HexColor(value) for value in
                                    ("#FFFFFF", "#14283F", "#53667B", "#DCE5EE", "#2D659E"))
    drawing.add(Rect(0, 0, width, height, fillColor=white, strokeColor=None))
    drawing.add(String(26, 384, "Cost by standard production coefficient",
                       fontName="Helvetica-Bold", fontSize=21, fillColor=ink))
    subtitle = f"{case}   |   {customers} customers   |   Fleet limit {vehicles}   |   Standard production only"
    drawing.add(String(27, 361, subtitle, fontName="Helvetica", fontSize=11, fillColor=muted))
    drawing.add(String(27, 326, "Total cost", fontName="Helvetica-Bold", fontSize=10, fillColor=muted))

    chart = LinePlot()
    chart.x, chart.y, chart.width, chart.height = 64, 78, 566, 224
    chart.data = [points]
    chart.xValueAxis.valueMin, chart.xValueAxis.valueMax = 3, 5
    chart.xValueAxis.valueSteps = [3, 3.5, 4, 4.5, 5]
    chart.xValueAxis.labelTextFormat = "%.1f"
    chart.yValueAxis.valueMin, chart.yValueAxis.valueMax = y_min, y_max
    chart.yValueAxis.valueStep = step
    for axis in (chart.xValueAxis, chart.yValueAxis):
        axis.strokeColor = grid
        axis.labels.fontName = "Helvetica"
        axis.labels.fontSize = 10
        axis.labels.fillColor = muted
    chart.xValueAxis.labels.dy = -7
    chart.yValueAxis.visibleGrid = True
    chart.yValueAxis.gridStrokeColor = grid
    chart.lines[0].strokeColor = blue
    chart.lines[0].strokeWidth = 2.2
    marker = makeMarker("FilledCircle")
    marker.fillColor, marker.strokeColor, marker.size = blue, white, 4
    chart.lines[0].symbol = marker
    drawing.add(chart)

    for mu, cost in points:
        if mu not in (3, 4, 5):
            continue
        x = chart.x + chart.width * (mu - 3) / 2
        y = chart.y + chart.height * (cost - y_min) / (y_max - y_min) + 11
        anchor = "middle"
        if mu == 3:
            x, anchor = x + 9, "start"
        drawing.add(String(x, y, f"{cost:.2f}", textAnchor=anchor,
                           fontName="Helvetica-Bold", fontSize=11, fillColor=ink))
    drawing.add(String(chart.x + chart.width / 2, 43, "Production coefficient (µ)",
                       textAnchor="middle", fontName="Helvetica", fontSize=11, fillColor=ink))
    if len(points) < len(results):
        drawing.add(String(27, 17, f"Feasible solution found through µ = {points[-1][0]:.1f}",
                           fontName="Helvetica", fontSize=9, fillColor=muted))

    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfDocument(renderPDF.drawToString(drawing)) as document:
        document[0].render(scale=2).to_pil().save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--file", type=Path, default=DEFAULT_FILE, help="算例文件")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="PNG 图表输出路径")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS, help="每档系数的 ALNS 轮数")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="每档系数使用的随机种子")
    parser.add_argument("--t", type=float, default=DEFAULT_T, help="初始接受阈值百分数")
    parser.add_argument("--destroy-percent", type=int, nargs=2, default=DEFAULT_REMOVAL,
                        metavar=("下限", "上限"), help="每轮随机移除比例")
    parser.add_argument("--workers", type=int, default=min(6, cpu_count() or 1), help="并行进程数")
    args = parser.parse_args()
    if args.iterations < 1 or args.workers < 1:
        parser.error("迭代次数和进程数须为正整数")
    if not isfinite(args.t) or args.t < 0:
        parser.error("初始接受阈值须为非负有限数")

    try:
        instance = read_instance_data(args.file)
        removal = tuple(args.destroy_percent)
        removal_counts(len(instance.customers), removal)
        solve = partial(solve_at_coefficient, t_percent=args.t, removal_percent=removal)
        jobs = [(instance, mu, args.iterations, args.seed) for mu in COEFFICIENTS]
        print(f"{args.file.stem} | {len(instance.customers)} customers | fleet limit {instance.file_vehicles}"
              f" | {args.iterations} iterations per coefficient", flush=True)
        workers = min(args.workers, len(jobs))
        if workers == 1:
            solutions = [solve(job) for job in jobs]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                solutions = list(pool.map(solve, jobs))
        plans = {}
        for mu, solution in zip(COEFFICIENTS, solutions, strict=True):
            if solution is not None:
                plans.setdefault(solution.routes, mu)
        if not plans:
            raise ValueError("本次搜索在 μ=3 到 μ=5 的标准生产下未找到满足约束的完整路线方案")
        points = [rescore_plans(instance, plans, mu) for mu in COEFFICIENTS]
        results = tuple((point["mu"], point["total_cost"]) for point in points)
        write_chart(args.output, args.file.stem, len(instance.customers), instance.file_vehicles, results)
        data = {
            "instance": args.file.stem, "customer_count": len(instance.customers),
            "vehicle_limit": instance.file_vehicles, "capacity": instance.capacity, "return_deadline": instance.horizon,
            "iterations_per_coefficient": args.iterations, "seed": args.seed, "standard_only": True,
            "initial_threshold_percent": args.t, "removal_percent": removal, "candidate_plan_count": len(plans),
            "points": points,
        }
        args.output.with_suffix(".json").write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
        )
    except ImportError:
        parser.error("绘图需要 reportlab 和 pypdfium2")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for mu, cost in results:
        print(f"mu={mu:.1f}  total_cost={cost:.4f}" if cost is not None else f"mu={mu:.1f}  no solution found")
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
