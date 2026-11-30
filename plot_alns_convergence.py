"""运行一个双速算例并记录历史最低总成本，生成 ALNS 收敛阶梯图。"""

from __future__ import annotations

import argparse
import json
from math import ceil, floor, isfinite, log10
from os import environ
from pathlib import Path
from random import Random
from time import perf_counter

from solve_single_instance import (
    DATASET_DIR, DEFAULT_REMOVAL, DEFAULT_T, add_production_arguments, prepare_initial,
    production_from_args, read_instance, removal_counts, run_alns,
)


DEFAULT_FILE = DATASET_DIR / "C101.dat"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "独立运行" / "收敛实验"
DEFAULT_ITERATIONS = 50_000
DEFAULT_TIMING_INTERVAL = 2_000


def write_chart(path: Path, data: dict) -> None:
    from pypdfium2 import PdfDocument
    from reportlab.graphics import renderPDF
    from reportlab.graphics.shapes import Circle, Drawing, Line, Path as PlotPath, Rect, String
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    fonts = Path(environ.get("WINDIR", "C:/Windows")) / "Fonts"
    chinese = all((fonts / filename).is_file() for filename in ("msyh.ttc", "msyhbd.ttc"))
    regular, bold = "Helvetica", "Helvetica-Bold"
    if chinese:
        regular, bold = "MicrosoftYaHei", "MicrosoftYaHeiBold"
        pdfmetrics.registerFont(TTFont(regular, fonts / "msyh.ttc"))
        pdfmetrics.registerFont(TTFont(bold, fonts / "msyhbd.ttc"))

    drawing = Drawing(760, 476)
    white, ink, muted, grid, blue, teal, pale = map(HexColor, (
        "#FFFFFF", "#183247", "#4D6174", "#DCE6EE", "#285D99", "#087269", "#EAF5F2",
    ))
    drawing.add(Rect(0, 0, drawing.width, drawing.height, fillColor=white, strokeColor=None))

    def label(x, y, text, *, size=11, font=regular, color=ink, anchor="start"):
        drawing.add(String(x, y, text, fontSize=size, fontName=font, fillColor=color, textAnchor=anchor))

    n = data["iterations"]
    initial, final = data["initial_cost"], data["final_best_cost"]
    last = data["best_iteration"]
    lo, hi = data["removal_percent"]
    setting = f"T={data['initial_threshold_percent']:g}%  ·  {lo}%–{hi}%"
    caption = (f"{data['instance']}  ·  {data['customer_count']} 个客户  ·  {n:,} 轮  ·  种子 {data['seed']}  ·  {setting}" if chinese else
               f"{data['instance']}  ·  {data['customer_count']} customers  ·  {n:,} iterations  ·  Seed {data['seed']}  ·  {setting}")
    label(38, 437, "ALNS 搜索过程中的历史最低成本" if chinese else "Best cost during ALNS search",
          size=23, font=bold)
    label(39, 414, caption, color=muted)
    metrics = (
        ("初始总成本" if chinese else "Initial cost", f"{initial:,.2f}"),
        ("最终历史最低总成本" if chinese else "Final best cost", f"{final:,.2f}"),
        ("累计降幅" if chinese else "Cost reduction", f"{data['reduction_percent']:.2f}%"),
    )
    for x, (name, value) in zip((39, 273, 507), metrics, strict=True):
        drawing.add(Line(x, 394, x + 212, 394, strokeColor=grid, strokeWidth=0.8))
        label(x, 368, value, size=20, font=bold, color=teal if x == 507 else ink)
        label(x, 347, name, size=10.5, color=muted)

    left, right, bottom, top = 94, 719, 91, 305
    # 留出约五个间距的整数刻度，同时允许自定义算例的成本全程不变。
    span = max(initial - final, initial * 0.04, 1.0)
    target = span / 5
    scale = 10 ** floor(log10(target))
    tick = next(r * scale for r in (1, 2, 2.5, 5, 10) if r * scale >= target)
    low = max(0, floor((final - 0.10 * span) / tick) * tick)
    high = ceil((initial + 0.10 * span) / tick) * tick

    def position(iteration, value):
        return left + (right - left) * iteration / n, bottom + (top - bottom) * (value - low) / (high - low)

    last_x, last_y = position(last, final)
    if 0 < last < n:
        drawing.add(Rect(last_x, bottom, right - last_x, top - bottom, fillColor=pale, strokeColor=None))
    label(39, 323, "历史最低总成本" if chinese else "Best total cost so far", font=bold, color=blue)
    for i in range(round((high - low) / tick) + 1):
        value = low + i * tick
        _, y = position(0, value)
        drawing.add(Line(left, y, right, y, strokeColor=grid, strokeWidth=0.65))
        label(left - 11, y - 3.5, f"{value:,.0f}" if tick >= 1 else f"{value:,.2f}", size=9.4,
              color=muted, anchor="end")
    checkpoints = data["timing_checkpoints"]
    plot_ticks = [checkpoints[0]]
    # 轮数自定义时按空间选择刻度，逐次计时仍完整保存在 JSON 中。
    min_gap = n / 11
    for point in checkpoints[1:-1]:
        k = point["iteration"]
        if k - plot_ticks[-1]["iteration"] >= min_gap and n - k >= min_gap:
            plot_ticks.append(point)
    plot_ticks.append(checkpoints[-1])
    for point in plot_ticks:
        k = point["iteration"]
        x, _ = position(k, low)
        drawing.add(Line(x, bottom, x, bottom - 5, strokeColor=grid))
        label(x, bottom - 19, f"{k:,}", size=9.4, color=muted, anchor="middle")
        label(x, bottom - 34, f"{point['elapsed_seconds']:.2f} s", size=8.9, color=teal, anchor="middle")
    if 0 < last < n:
        drawing.add(Line(last_x, bottom, last_x, top, strokeColor=teal, strokeWidth=0.75, strokeDashArray=[3, 3]))

    line = PlotPath(strokeColor=blue, strokeWidth=2.3, fillColor=None)
    line.moveTo(*position(0, initial))
    previous = initial
    # 用水平段表示沿用上一轮的最低成本，下降发生在找到新纪录的那一轮。
    for point in data["improvements"]:
        i, value = point["iteration"], point["best_cost"]
        line.lineTo(*position(i, previous))
        line.lineTo(*position(i, value))
        previous = value
    line.lineTo(*position(n, final))
    drawing.add(line)
    drawing.add(Circle(last_x, last_y, 3.8, fillColor=teal, strokeColor=white, strokeWidth=0.9))
    x_label = ("迭代轮数（上） · 累计搜索用时（下）" if chinese else
               "Iterations (above) · Cumulative search time (below)")
    label((left + right) / 2, 35, x_label, anchor="middle", color=muted)
    note = (f"最低成本首次出现在第 {last:,} 轮，之后 {n - last:,} 轮保持这一纪录。" if chinese else
            f"Final best first found at iteration {last:,}; it stayed unchanged for {n - last:,} further iterations.")
    label(39, 13, note, size=9.6, color=muted)

    with PdfDocument(renderPDF.drawToString(drawing)) as chart:
        chart[0].render(scale=2).to_pil().save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--file", type=Path, default=DEFAULT_FILE, help="算例文件，默认 C101.dat")
    add_production_arguments(parser)
    parser.add_argument("--t", type=float, default=DEFAULT_T, help="初始接受阈值百分数")
    parser.add_argument("--destroy-percent", type=int, nargs=2, default=DEFAULT_REMOVAL,
                        metavar=("下限", "上限"), help="每轮随机移除比例的两个端点")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS,
                        help=f"迭代轮数，默认 {DEFAULT_ITERATIONS}")
    parser.add_argument("--timing-interval", type=int, default=DEFAULT_TIMING_INTERVAL,
                        help=f"每隔多少轮记录用时，默认 {DEFAULT_TIMING_INTERVAL}")
    parser.add_argument("--seed", type=int, default=11, help="随机种子，默认 11")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="图和逐轮记录的输出目录")
    args = parser.parse_args()
    if args.iterations < 1 or args.timing_interval < 1:
        parser.error("迭代轮数和计时间隔须为正整数")
    if not isfinite(args.t) or args.t < 0:
        parser.error("初始接受阈值须为非负有限数")
    try:
        instance = read_instance(args.file, production_from_args(args))
        removal = tuple(args.destroy_percent)
        removal_counts(len(instance.customers), removal)
        rng = Random(args.seed)
        initial, status = prepare_initial(instance, rng)
        if initial is None:
            parser.error(status)

        history = [initial.objective]
        checkpoints = [{"iteration": 0, "best_cost": initial.objective,
                        "elapsed_seconds": 0.0, "segment_seconds": 0.0}]

        def record(best_cost: float) -> None:
            iteration = len(history)
            history.append(best_cost)
            if iteration % args.timing_interval == 0 or iteration == args.iterations:
                elapsed = perf_counter() - started
                checkpoints.append({
                    "iteration": iteration,
                    "best_cost": best_cost,
                    "elapsed_seconds": elapsed,
                    "segment_seconds": elapsed - checkpoints[-1]["elapsed_seconds"],
                })

        started = perf_counter()
        best = run_alns(instance, initial, rng, iterations=args.iterations, t_percent=args.t,
                        removal_percent=removal, on_best_cost=record)
        elapsed = checkpoints[-1]["elapsed_seconds"]
        improvements = [{"iteration": i, "best_cost": value}
                        for i, (previous, value) in enumerate(zip(history, history[1:]), 1) if value < previous]
        last = improvements[-1]["iteration"] if improvements else 0
        drop = initial.objective - best.objective
        data = {
            "instance": args.file.stem,
            "customer_count": len(instance.customers),
            "vehicle_limit": instance.vehicles,
            "standard_mu": instance.production.mu,
            "fast_mu": instance.production.fast_time,
            "fast_fee_per_demand_unit": instance.production.fast_fee,
            "seed": args.seed,
            "iterations": args.iterations,
            "initial_threshold_percent": args.t,
            "removal_percent": removal,
            "search_seconds": elapsed,
            "timing_interval": args.timing_interval,
            "timing_checkpoints": checkpoints,
            "initial_cost": initial.objective,
            "final_best_cost": best.objective,
            "reduction_percent": drop / initial.objective * 100 if initial.objective else 0.0,
            "best_iteration": last,
            "improvements": improvements,
            "best_cost_by_iteration": history,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_name = f"{args.file.stem}_ALNS_{args.iterations}轮_种子{args.seed}"
        image = args.output_dir / f"{run_name}.png"
        graph_data = args.output_dir / f"{run_name}.json"
        write_chart(image, data)
        graph_data.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except ImportError:
        parser.error("绘图需要 reportlab 和 pypdfium2")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"{data['instance']}，{args.iterations:,} 轮搜索，耗时 {elapsed:.2f} 秒")
    print(f"总成本 {initial.objective:,.2f} → {best.objective:,.2f}，下降 {data['reduction_percent']:.2f}%")
    print(f"共刷新 {len(improvements)} 次，最后一次在第 {last:,} 轮")
    print("迭代轮数 | 本段用时（秒） | 累计用时（秒） | 历史最低成本")
    for point in checkpoints:
        print(f"{point['iteration']:>8,} | {point['segment_seconds']:>13.3f} | "
              f"{point['elapsed_seconds']:>13.3f} | {point['best_cost']:>12,.2f}")
    print(image.resolve())
    print(graph_data.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
