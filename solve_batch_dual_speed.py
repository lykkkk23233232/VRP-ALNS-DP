"""用快速 μ=3、标准 μ=5 批量求解 50 客户算例。"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from html import escape
from math import isclose, isfinite
from os import cpu_count
from pathlib import Path
from random import Random
from time import perf_counter

from solve_single_instance import (
    DATASET_DIR, DEFAULT_REMOVAL, DEFAULT_T, Mode, Production,
    evaluate_route, prepare_initial, read_instance, removal_counts, run_alns,
)


DEFAULT_ITERATIONS = 10_000
DEFAULT_SEED = 11
PRODUCTION = Production(mu=5.0, fast_time=3.0)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "独立运行" / "全算例双速求解"


def solve_case(path: Path, iterations: int, seed: int, *, t_percent: float = DEFAULT_T,
               removal_percent: tuple[int, int] = DEFAULT_REMOVAL) -> dict:
    started = perf_counter()
    instance = read_instance(path, PRODUCTION)
    data = {
        "instance": path.stem,
        "input_file": str(path.resolve()),
        "customer_count": len(instance.customers),
        "printers_per_vehicle": 1,
        "dataset_mu": instance.file_mu,
        "dataset_vehicle_limit": instance.file_vehicles,
        "vehicle_limit": instance.vehicles,
        "capacity": instance.capacity,
        "return_deadline": instance.horizon,
        "total_demand": sum(customer.demand for customer in instance.customers),
    }
    rng = Random(seed)
    initial, status = prepare_initial(instance, rng)
    if initial is None:
        return {**data, "status": "unsolved", "message": status,
                "runtime_seconds": perf_counter() - started}
    best = run_alns(instance, initial, rng, iterations=iterations,
                    t_percent=t_percent, removal_percent=removal_percent)
    runtime = perf_counter() - started

    if (len(best.routes) != instance.vehicles
            or sorted(visit.customer for route in best.routes for visit in route)
            != list(range(len(instance.customers)))):
        raise RuntimeError(f"{path.name} 的输出未正确覆盖所有客户")

    routes = []
    for vehicle, route in enumerate(best.routes, 1):
        if not route:
            continue
        score = evaluate_route(instance, route, details=True)
        if score is None:
            raise RuntimeError(f"{path.name} 的车辆 {vehicle} 违反容量或返仓约束")
        stops = []
        for position, (visit, stop) in enumerate(zip(route, score.stops, strict=True), 1):
            order = instance.customers[visit.customer]
            stops.append({
                "position": position, "customer": order.number, "x": order.x, "y": order.y,
                "demand": order.demand, "ready": order.ready, "due": order.due,
                "service_time": order.service, "mode": "fast" if visit.mode is Mode.FAST else "standard",
                "print_start": stop.print_start, "print_end": stop.print_end,
                "arrival": stop.arrival, "service_start": stop.service_start,
                "departure": stop.departure, "delay": stop.delay,
            })
        routes.append({
            "vehicle": vehicle,
            "customer_sequence": [stop["customer"] for stop in stops],
            "load": score.load, "return_time": score.return_time,
            "distance": score.distance, "delay": score.delay, "fast_surcharge": score.premium,
            "total_cost": score.objective, "stops": stops,
        })

    totals = {field: sum(route[field] for route in routes)
              for field in ("distance", "delay", "fast_surcharge", "total_cost")}
    if not isclose(totals["total_cost"], best.objective, rel_tol=1e-10, abs_tol=1e-8):
        raise RuntimeError(f"{path.name} 的逐车成本无法与总成本核对")
    fast_orders = sum(stop["mode"] == "fast" for route in routes for stop in route["stops"])
    return {
        **data, "status": "solved", "runtime_seconds": runtime, **totals,
        "vehicles_used": len(routes), "fast_orders": fast_orders,
        "standard_orders": len(instance.customers) - fast_orders, "routes": routes,
    }


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>全算例双速求解结果</title>
<style>
body {margin: 0; padding: 32px; font: 15px/1.6 system-ui, sans-serif; color: #182b41; background: #f2f6fa}
main {max-width: 1250px; margin: auto}
h1 {margin: 0 0 6px; font-size: 30px}
h2 {margin-top: 32px; font-size: 21px}
p {color: #4b6177; margin: 6px 0 16px}
a {color: #245e95}
.scroll {overflow-x: auto}
table {border-collapse: collapse; width: 100%; background: white; font-variant-numeric: tabular-nums}
th, td {padding: 8px 10px; border-bottom: 1px solid #dce5ee; text-align: right; white-space: nowrap}
th {background: #e5eef6; font-weight: 650}
td:first-child, th:first-child {text-align: left}
tbody tr:nth-child(even) {background: #f8fafc}
details {background: white; border: 1px solid #dce5ee; border-radius: 6px; margin: 8px 0; padding: 8px 12px}
summary {cursor: pointer; font-weight: 650}
.route {text-align: left; white-space: normal; min-width: 200px}
@media (max-width: 620px) {body {padding: 15px}}
</style></head><body><main>
"""


def build_report(batch: dict) -> str:
    cases = batch["cases"]
    config = batch["config"]
    totals = []
    details = []
    for case in cases:
        name = escape(case["instance"])
        common = (
            f"<tr><td><a href='#case-{name}'>{name}</a></td><td>{case['customer_count']}</td>"
            f"<td>{case['total_demand']:g}</td><td>{case['capacity']:g}</td>"
            f"<td>{case['return_deadline']:g}</td><td>{case['dataset_vehicle_limit']}</td>"
            f"<td>{case['vehicle_limit']}</td><td>{case['runtime_seconds']:.3f}</td>"
        )
        if case["status"] != "solved":
            totals.append(common + "<td colspan='6'>求解未完成</td></tr>")
            details.append(f"<details id='case-{name}'><summary>{name}</summary>"
                           f"<p>{escape(case['message'])}</p></details>")
            continue
        totals.append(
            common + f"<td>{case['vehicles_used']}</td><td>{case['fast_orders']}</td>"
            f"<td>{case['distance']:.2f}</td><td>{case['delay']:.2f}</td>"
            f"<td>{case['fast_surcharge']:.2f}</td><td><strong>{case['total_cost']:.2f}</strong></td></tr>"
        )
        vehicles = []
        for route in case["routes"]:
            sequence = " → ".join(["仓库", *map(str, route["customer_sequence"]), "仓库"])
            fast = "、".join(str(stop["customer"]) for stop in route["stops"] if stop["mode"] == "fast") or "无"
            vehicles.append(
                f"<tr><td>{route['vehicle']}</td><td class='route'>{sequence}</td>"
                f"<td class='route'>{fast}</td><td>{route['load']:g}</td>"
                f"<td>{route['return_time']:.2f}</td><td>{route['total_cost']:.2f}</td></tr>"
            )
        details.append(
            f"<details id='case-{name}'><summary>{name} · {case['vehicles_used']} 辆车</summary>"
            "<div class='scroll'><table><thead><tr><th>车辆</th><th class='route'>客户访问顺序</th>"
            "<th class='route'>快速打印客户</th><th>载量</th><th>返仓时刻</th><th>Total Cost</th>"
            "</tr></thead><tbody>" + "".join(vehicles) + "</tbody></table></div></details>"
        )
    low, high = config["removal_percent"]
    return (
        PAGE + "<h1>全算例双速求解结果</h1>"
        f"<p>{batch['solved_count']} / {len(cases)} 个算例完成，每车一台打印机。"
        f"快速 μ = {config['fast_mu']:g}，标准 μ = {config['standard_mu']:g}，"
        f"每例 {config['iterations']:,} 轮，种子 {config['seed']}，初始阈值 {config['t_percent']:g}%，"
        f"移除比例 {low}–{high}%。全批次耗时 {batch['elapsed_seconds']:.2f} 秒。</p>"
        "<p>各算例的运行时间包含读取、构造参考车队、初始化和求解。"
        "Total Cost 为行驶距离、延误和快速附加费之和。"
        "<a href='完整求解结果.json'>完整数据与逐单排程（JSON）</a></p>"
        "<div class='scroll'><table><thead><tr><th>算例</th><th>客户数</th><th>总需求</th><th>单车容量</th>"
        "<th>返仓时限</th><th>原车数</th><th>车辆上限</th><th>运行秒数</th><th>用车</th><th>快速单</th>"
        "<th>行驶距离</th><th>延误</th><th>快速附加费</th><th>Total Cost</th></tr></thead><tbody>"
        + "".join(totals) + "</tbody></table></div>"
        "<h2>逐车路线</h2>" + "".join(details) + "</main></body></html>"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATASET_DIR, help="包含 .dat 算例的目录")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="结果输出目录")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS, help="每个算例的 ALNS 轮数")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="每个算例使用的随机种子")
    parser.add_argument("--t", type=float, default=DEFAULT_T, help="初始接受阈值百分数")
    parser.add_argument("--destroy-percent", type=int, nargs=2, default=DEFAULT_REMOVAL,
                        metavar=("下限", "上限"), help="每轮随机移除比例")
    parser.add_argument("--workers", type=int, default=min(6, cpu_count() or 1), help="并行进程数")
    args = parser.parse_args()
    if args.iterations < 1 or args.workers < 1:
        parser.error("迭代次数和进程数须为正整数")
    if not isfinite(args.t) or args.t < 0:
        parser.error("初始接受阈值须为非负有限数")
    removal = tuple(args.destroy_percent)
    try:
        removal_counts(50, removal)
    except ValueError as error:
        parser.error(str(error))
    paths = sorted(args.data_dir.resolve().glob("*.dat"))
    if not paths:
        parser.error(f"在 {args.data_dir} 中找不到 .dat 算例")

    started = perf_counter()
    workers = min(args.workers, len(paths))
    cases = []

    def record(case: dict) -> None:
        cases.append(case)
        cost = f"{case['total_cost']:.2f}" if case["status"] == "solved" else "unsolved"
        print(f"[{len(cases)}/{len(paths)}] {case['instance']}  cost={cost}  "
              f"time={case['runtime_seconds']:.2f}s", flush=True)

    if workers == 1:
        for path in paths:
            record(solve_case(path, args.iterations, args.seed, t_percent=args.t, removal_percent=removal))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(solve_case, path, args.iterations, args.seed,
                                t_percent=args.t, removal_percent=removal) for path in paths]
            for job in as_completed(jobs):
                record(job.result())

    batch = {
        "config": {
            "fast_mu": PRODUCTION.fast_time, "standard_mu": PRODUCTION.mu,
            "premium_rate": PRODUCTION.premium_rate, "iterations": args.iterations,
            "seed": args.seed, "t_percent": args.t, "removal_percent": removal,
            "workers": workers,
        },
        "elapsed_seconds": perf_counter() - started,
        "solved_count": sum(case["status"] == "solved" for case in cases),
        "cases": sorted(cases, key=lambda case: case["instance"]),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "完整求解结果.json": json.dumps(batch, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        "全算例结果.html": build_report(batch),
    }
    for name, contents in artifacts.items():
        path = args.output_dir / name
        staged = path.with_suffix(path.suffix + ".tmp")
        staged.write_text(contents, encoding="utf-8")
        staged.replace(path)
    print(f"{batch['solved_count']}/{len(cases)} solved, {batch['elapsed_seconds']:.2f}s"
          f" | {args.output_dir.resolve()}")
    return int(batch["solved_count"] != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
