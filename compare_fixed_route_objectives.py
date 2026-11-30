"""比较同一条闭合配送路线的三种打印优化目标。"""

from __future__ import annotations

import argparse
from math import ceil, floor, log10
from pathlib import Path
from typing import NamedTuple

from solve_single_instance import (
    DATASET_DIR, EPSILON, Instance, Mode, Route, RouteObjective, RouteResult,
    add_production_arguments, evaluate_route, optimize_fixed_route, production_from_args, read_instance,
)


DEFAULT_CASE = DATASET_DIR / "C101.dat"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "独立运行" / "固定路线" / "固定路线三目标对比.png"
DISPLAY_ORDER = (RouteObjective.DELAY, RouteObjective.TOTAL, RouteObjective.PRODUCTION)


class Comparison(NamedTuple):
    objective: RouteObjective
    route: Route
    score: RouteResult


def compare(instance: Instance, order: tuple[int, ...]) -> tuple[Comparison, ...]:
    results = []
    for objective in DISPLAY_ORDER:
        route = optimize_fixed_route(instance, order, objective)
        if route is None:
            raise ValueError("这条路线无法在容量和返仓限制下完成配送")
        score = evaluate_route(instance, route)
        if score is None:
            raise RuntimeError("打印排程无法通过路线可行性检查")
        results.append(Comparison(objective, route, score))
    return tuple(results)


def find_example(instance: Instance) -> tuple[Comparison, ...]:
    """从参考路线及其前缀中选取一个可展示目标差异的闭合路径。"""
    best = ()
    best_key = (-1, False, -1.0)
    for route in instance.fleet_routes:
        order = tuple(visit.customer for visit in route)
        for size in range(min(2, len(order)), len(order) + 1):
            results = compare(instance, order[:size])
            totals = tuple(result.score.objective for result in results)
            distinction = len(set(round(value, 2) for value in totals))
            production = next(result.score for result in results if result.objective is RouteObjective.PRODUCTION)
            production_free = production.premium <= EPSILON
            separation = min(abs(a - b) for i, a in enumerate(totals) for b in totals[i + 1:])
            key = distinction, production_free, separation
            if key > best_key:
                best, best_key = results, key
    return best


def write_chart(path: Path, case: str, route_label: str, results: tuple[Comparison, ...]) -> None:
    from pypdfium2 import PdfDocument
    from reportlab.graphics import renderPDF
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.shapes import Drawing, Rect, String
    from reportlab.lib.colors import HexColor

    width, height = 690, 420
    drawing = Drawing(width, height)
    ink, muted, grid = (HexColor(value) for value in ("#14283F", "#53667B", "#DCE5EE"))
    palette = tuple(HexColor(value) for value in ("#4076AE", "#E7B557", "#AD5570"))
    drawing.add(Rect(0, 0, width, height, fillColor=HexColor("#FFFFFF"), strokeColor=None))
    drawing.add(String(26, 384, "Production strategies on a fixed route",
                       fontName="Helvetica-Bold", fontSize=22, fillColor=ink))
    drawing.add(String(27, 361, f"{case}   |   {route_label}", fontSize=11, fillColor=muted))
    drawing.add(String(27, 324, "Total cost", fontName="Helvetica-Bold", fontSize=10, fillColor=muted))

    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 62, 89, 594, 220
    chart.data = [[getattr(result.score, field) for result in results]
                  for field in ("distance", "delay", "premium")]
    chart.categoryAxis.categoryNames = [result.objective.value for result in results]
    chart.categoryAxis.style = "stacked"
    chart.categoryAxis.labels.fontSize = 11
    chart.categoryAxis.labels.fillColor = ink
    chart.categoryAxis.labels.dy = -8
    chart.categoryAxis.strokeColor = grid
    chart.valueAxis.labels.fontSize = 9
    chart.valueAxis.labels.fillColor = muted
    chart.valueAxis.visibleGrid = True
    chart.valueAxis.gridStrokeColor = grid
    chart.valueAxis.strokeColor = grid
    chart.valueAxis.valueMin = 0
    maximum = max(result.score.objective for result in results)
    scale = 10 ** floor(log10(max(maximum, 1.0) / 5))
    step = ceil(maximum / (5 * scale)) * scale or 1
    chart.valueAxis.valueStep = step
    chart.valueAxis.valueMax = ceil(1.13 * maximum / step) * step or step
    chart.barWidth = 26
    chart.groupSpacing = 30
    for index, color in enumerate(palette):
        chart.bars[index].fillColor = color
        chart.bars[index].strokeColor = None
    drawing.add(chart)

    for index, result in enumerate(results):
        x = chart.x + chart.width * (index + 0.5) / len(results)
        y = chart.y + chart.height * result.score.objective / chart.valueAxis.valueMax + 8
        drawing.add(String(x, y, f"{result.score.objective:,.2f}", textAnchor="middle",
                           fontName="Helvetica-Bold", fontSize=12, fillColor=ink))

    legend = ("Travel distance", "Delay penalty", "Fast production surcharge")
    for x, label, color in zip((129, 273, 408), legend, palette, strict=True):
        drawing.add(Rect(x, 28, 11, 11, fillColor=color, strokeColor=None))
        drawing.add(String(x + 17, 29, label, fontSize=10, fillColor=muted))
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfDocument(renderPDF.drawToString(drawing)) as document:
        document[0].render(scale=2).to_pil().save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--file", type=Path, default=DEFAULT_CASE, help="算例文件")
    parser.add_argument("--customers", type=int, nargs="+",
                        help="按访问顺序给出客户编号，路线自动从仓库出发并返仓")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="PNG 图表输出路径")
    add_production_arguments(parser)
    args = parser.parse_args()
    try:
        instance = read_instance(args.file, production_from_args(args))
        if args.customers:
            if len(set(args.customers)) != len(args.customers):
                raise ValueError("路线中的客户编号不能重复")
            indices = {customer.number: index for index, customer in enumerate(instance.customers)}
            try:
                order = tuple(indices[number] for number in args.customers)
            except KeyError as error:
                raise ValueError(f"找不到客户 {error.args[0]}") from error
            results = compare(instance, order)
        else:
            results = find_example(instance)
        numbers = tuple(str(instance.customers[visit.customer].number) for visit in results[0].route)
        route_label = " - ".join(("Depot", *numbers, "Depot"))
        write_chart(args.output, args.file.stem, route_label, results)
    except ImportError:
        parser.error("绘图需要 reportlab 和 pypdfium2，请先安装这两个库")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"{args.file.stem} | {route_label}")
    for result in results:
        score = result.score
        fast = [str(instance.customers[v.customer].number) for v in result.route if v.mode is Mode.FAST]
        print(f"{result.objective.value:16s}  total={score.objective:8.2f}"
              f"  distance={score.distance:7.2f}  delay={score.delay:7.2f}"
              f"  production={score.premium:7.2f}  fast customers={', '.join(fast) or '-'}")
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
