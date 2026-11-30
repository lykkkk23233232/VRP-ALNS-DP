"""交叉测试 12 个初始 T 与 25 个移除区间，输出 CSV、折线图和耗时报告。"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from os import cpu_count
from pathlib import Path
from random import Random
from statistics import mean
from subprocess import run
from sys import executable
from time import perf_counter, process_time

from solve_single_instance import (
    DATASET_DIR, DEFAULT_PRODUCTION, Instance, Production, add_production_arguments,
    describe_fleet, prepare_initial, production_from_args, read_instance, removal_counts, run_alns,
)


# 采用论文表 1 的 12 个候选初始接受阈值，单位为百分数。
T_VALUES = (1, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 30, 40, 50)
# 表 3 的 5 个下限与 5 个上限交叉组合，保持论文的列顺序。
LOWERS = (5, 10, 15, 20, 25)
UPPERS = (50, 45, 40, 35, 30)
REMOVAL_RANGES = tuple(product(LOWERS, UPPERS))
# 从 56 个算例中固定选取 10 个，覆盖聚集型、随机型、混合型及两类编号组。
# 每个参数组合都使用这批不同的算例。默认用同一个种子，每个算例只跑一次。
DEFAULT_INSTANCES = tuple(
    DATASET_DIR / f"{name}.dat"
    for name in ("C101", "C105", "C201", "R101", "R105", "R201", "R205", "RC101", "RC105", "RC201")
)
DEFAULT_SEEDS = (11,)
DEFAULT_ITERATIONS = 10_000
SETTINGS_PER_TASK = 5


@dataclass(frozen=True)
class Setting:
    threshold: float
    removal: tuple[int, int]


@dataclass(frozen=True)
class Row:
    setting: Setting
    feasible: int
    mean_cost: float | None
    mean_gap: float | None


@dataclass(frozen=True)
class Study:
    rows: list[Row]
    repeats: int
    workers: int
    seconds: float
    cpu_seconds: float


def run_seed(job: tuple) -> tuple[int, list[float], float]:
    """每个任务对应一个算例与一个种子，用同一随机起点比较所有配置。"""
    case, instance, seed, settings, iterations = job
    started = process_time()
    rng = Random(seed)
    initial, _ = prepare_initial(instance, rng)
    objectives = []
    if initial is not None:
        # 每个配置都从同一个可行解和同一随机数位置出发。
        # 路线是不可变元组，某个配置的搜索过程不会改写其他配置的起点。
        starting_state = rng.getstate()
        for setting in settings:
            rng.setstate(starting_state)
            best = run_alns(instance, initial, rng, iterations=iterations,
                            t_percent=setting.threshold, removal_percent=setting.removal)
            objectives.append(best.objective)
    return case, objectives, process_time() - started


def run_study(instances: list[Instance], args: argparse.Namespace, checkpoint: Path, signature: str) -> Study:
    """分批测试参数，完成一批就保存，以便长时间实验中断后继续。"""
    settings = tuple(Setting(t, interval) for t, interval in product(T_VALUES, REMOVAL_RANGES))
    seeds = tuple(dict.fromkeys(args.seeds))
    offset_steps = range(0, len(settings), SETTINGS_PER_TASK)
    jobs = {
        f"{case}:{seed}:{offset}": (case, instance, seed, settings[offset:offset + SETTINGS_PER_TASK], args.iterations)
        for offset in offset_steps
        for case, instance in enumerate(instances)
        for seed in seeds
    }
    state = {"signature": signature, "batches": {}}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["signature"] != signature:
            raise ValueError("已有调参进度与本次配置不同，请使用新的 --output-dir")
    done = state["batches"]
    for key, (case, values, _) in done.items():
        if key not in jobs or case != jobs[key][0] or len(values) not in (0, len(jobs[key][3])):
            raise ValueError(f"调参进度中有无效的任务结果 {key}")

    total = len(settings) * len(instances) * len(seeds)
    completed = sum(len(jobs[key][3]) for key in done)
    workers = min(args.workers, len(jobs), 61)
    print(f"交叉测试 {len(settings)} 组参数，每次 {args.iterations:,} 轮，{total:,} 次试验，"
          f"{workers} 个进程，已完成 {completed:,} 次", flush=True)

    def save_result(key: str, result: tuple[int, list[float], float]) -> None:
        nonlocal completed
        done[key] = result
        completed += len(jobs[key][3])
        temporary = checkpoint.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, allow_nan=False), encoding="utf-8")
        temporary.replace(checkpoint)
        print(f"调参进度 {completed:,}/{total:,}，最近完成 {args.instances[jobs[key][0]].stem}", flush=True)

    started = perf_counter()
    remaining = {key: job for key, job in jobs.items() if key not in done}
    if workers == 1:
        for key, job in remaining.items():
            save_result(key, run_seed(job))
    elif remaining:
        # Windows 子进程只调用文件顶层的 run_seed。脚本入口保护在文件末尾。
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_seed, job): key for key, job in remaining.items()}
            for future in as_completed(futures):
                save_result(futures[future], future.result())
    seconds = perf_counter() - started
    by_setting = [[] for _ in settings]
    for key in jobs:
        case, values, _ = done[key]
        offset = int(key.rsplit(":", 1)[-1])
        for index, value in enumerate(values, offset):
            by_setting[index].append((case, value))

    # 每个算例用本轮所有参数和种子中找到的最低目标值作为相对差距的基准。
    references = {}
    for objectives in by_setting:
        for case, value in objectives:
            references[case] = min(references.get(case, value), value)
    rows = []
    for setting, objectives in zip(settings, by_setting, strict=True):
        # 相对差距等于 100 ×（本次目标值 − 该算例的基准）/ 该算例的基准。
        # 目标值都为零时记为零差距。分母为零而目标值非零时没有可定义的百分比。
        gaps = [100 * (value - references[case]) / references[case] if references[case] > 0 else 0.0
                for case, value in objectives if references[case] > 0 or value == 0]
        rows.append(Row(setting, len(objectives), mean(value for _, value in objectives) if objectives else None,
                        mean(gaps) if gaps else None))
    return Study(rows, len(instances) * len(seeds), workers, seconds, sum(cpu for _, _, cpu in done.values()))


def best_row(study: Study, *, threshold: float | None = None) -> Row | None:
    """优先选可行次数最多的配置，再选平均差距最小的配置。"""
    available = [row for row in study.rows if row.mean_gap is not None
                 and (threshold is None or row.setting.threshold == threshold)]
    return min(available, key=lambda row: (-row.feasible, row.mean_gap, row.setting.threshold,
                                          row.setting.removal)) if available else None


def describe_result(row: Row | None) -> str:
    """报告和终端共用一套最优组合的显示格式。"""
    if row is None:
        return "未找到可用于比较的可行结果"
    lower, upper = row.setting.removal
    return (f"最优组合为 T={row.setting.threshold:g}%，移除区间 {lower}%–{upper}%，"
            f"平均相对差距 {row.mean_gap:.4f}%")


def write_csv(path: Path, study: Study) -> None:
    """同时输出比例和换算后的整数端点，便于核对实际抽样范围。"""
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("初始T(%)", "移除下限(%)", "移除上限(%)", "最少移除客户", "最多移除客户",
                         "平均目标值", "平均相对差距(%)", "可行次数", "试验次数"))
        for row in study.rows:
            bounds = row.setting.removal
            writer.writerow((row.setting.threshold, *bounds, *removal_counts(50, bounds),
                             row.mean_cost, row.mean_gap, row.feasible, study.repeats))


# 折线图全部由浏览器在本地绘制。横坐标使用实际百分数，缺失结果以断点表示。
CHART = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>交叉调参折线图</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0;background:#f4f7fb;color:#182b43;font:15px/1.6 'Microsoft YaHei',system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:24px 16px}h1,h2{margin:0}p{margin:5px 0 12px;color:#43566e}
section{background:white;border:1px solid #d9e4ef;border-radius:10px;margin:16px 0;padding:16px}
canvas{display:block;width:100%;height:auto}
.legend-item{display:inline-flex;align-items:center;gap:8px;white-space:nowrap}
.swatch{flex:0 0 28px;height:3px}
.legend{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px}
.legend-actions{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 8px}
button{font:inherit;color:inherit;border:1px solid #cbd8e7;border-radius:5px;background:#fff;padding:4px 8px;cursor:pointer}
button:hover{border-color:#617c9d}
button:focus-visible{outline:2px solid #3559aa;outline-offset:1px}
button[aria-pressed="true"]{background:#f4f7fb}
button[aria-pressed="false"] .swatch{opacity:.35}
@media(max-width:650px){.legend{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:435px){.legend{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
<main>
  <h1>交叉调参折线图</h1>
  <p>__PRODUCTION__</p>
  <p>纵轴是平均相对差距，越低越好。每个算例以全部组合和种子中找到的最佳值作基准。</p>
  <section>
    <h2>25 个移除区间</h2>
    <p>点击图例开关对应的曲线。</p>
    <canvas width="960" height="430" role="img" aria-label="25 个移除区间的平均相对差距随初始 T 的变化"></canvas>
    <div class="legend-actions">
      <button type="button" id="show-all">显示全部</button>
      <button type="button" id="hide-all">隐藏全部</button>
    </div>
    <div id="legend" class="legend" role="group" aria-label="移除区间图例"></div>
  </section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
// Python 已完成统计。网页从 HTML 内嵌数据中读取每个区间的曲线，无须联网。
const graph = JSON.parse(document.getElementById('data').textContent);
const legend = document.getElementById('legend');
const canvas = document.querySelector('canvas');
const ctx = canvas.getContext('2d');
const box = {left:69, right:926, top:19, bottom:canvas.height-57};
const values = graph.lines.flatMap(line => line.y.filter(value => value !== null));
// 纵轴以全部数据确定范围。选择或隐藏曲线后，仍可在相同尺度下作比较。
const step = Math.max(1, Math.ceil(Math.max(0, ...values)/5));
const x = value => box.left + (box.right-box.left)*(value-graph.x[0])/(graph.x.at(-1)-graph.x[0]);
const y = value => box.bottom - (box.bottom-box.top)*value/(5*step);

const palette = ['#086874','#3559aa','#b15b14','#804692','#647385'];
const dashPatterns = [[], [9,4], [2,4], [9,3,2,3], [4,3]];
// 图例采用和曲线相同的颜色及虚线节奏，便于区分同一移除下限的五条线。
function swatchBackground(color, dash) {
  if (dash.length === 0) return color;
  let end = 0;
  const stops = dash.map((length, index) => {
    const start = end;
    end += length;
    return `${index % 2 === 0 ? color : 'transparent'} ${start}px ${end}px`;
  });
  return `repeating-linear-gradient(90deg, ${stops.join(', ')})`;
}

const series = graph.lines.map(line => {
  const color = palette[line.colorGroup];
  const dash = dashPatterns[line.dashPattern];
  const key = document.createElement('button');
  key.type = 'button';
  key.className = 'legend-item';
  key.setAttribute('aria-pressed', 'true');
  const swatch = document.createElement('span');
  swatch.className = 'swatch';
  swatch.setAttribute('aria-hidden', 'true');
  swatch.style.background = swatchBackground(color, dash);
  key.append(swatch, line.name);
  legend.append(key);
  key.addEventListener('click', () => {
    key.setAttribute('aria-pressed', String(key.getAttribute('aria-pressed') === 'false'));
    draw();
  });
  return {line, color, dash, key};
});

function text(label, px, py, align='center') {
  ctx.fillStyle='#344a62'; ctx.font='14px Microsoft YaHei,sans-serif'; ctx.textAlign=align;
  ctx.fillText(label,px,py);
}

function segment(x1,y1,x2,y2) {
  ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
}

function draw() {
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.lineWidth=1; ctx.setLineDash([]); ctx.strokeStyle='#e0e8f1';
  for (let i=0; i<=5; i++) {
    const tick=i*step;
    segment(box.left,y(tick),box.right,y(tick));
    text(tick,box.left-10,y(tick)+5,'right');
  }
  ctx.strokeStyle='#8da1b7'; segment(box.left,box.top,box.left,box.bottom);
  segment(box.left,box.bottom,box.right,box.bottom);
  for (const tick of graph.x) text(tick,x(tick),box.bottom+20);
  text('初始 T (%)',(box.left+box.right)/2,canvas.height-7);
  ctx.save(); ctx.translate(17,(box.top+box.bottom)/2); ctx.rotate(-Math.PI/2);
  text('平均相对差距 (%)',0,0); ctx.restore();
  for (const {line, color, dash, key} of series) {
    if (key.getAttribute('aria-pressed') === 'false') continue;
    ctx.strokeStyle=color; ctx.lineWidth=1.7;
    ctx.setLineDash(dash); ctx.beginPath();
    let previous=false;
    line.y.forEach((gap,i)=>{
      // 无可行数据的位置留空，并在下一处有数据的位置重新开始画线。
      if (gap===null) { previous=false; return; }
      if (previous) ctx.lineTo(x(graph.x[i]),y(gap)); else ctx.moveTo(x(graph.x[i]),y(gap));
      previous=true;
    });
    ctx.stroke(); ctx.fillStyle=color;
    line.y.forEach((gap,i)=>{
      if (gap!==null) {
        ctx.beginPath();
        ctx.arc(x(graph.x[i]),y(gap),2.1,0,2*Math.PI);
        ctx.fill();
      }
    });
  }
}

for (const [id, pressed] of [['show-all', 'true'], ['hide-all', 'false']]) {
  document.getElementById(id).addEventListener('click', () => {
    series.forEach(({key}) => key.setAttribute('aria-pressed', pressed));
    draw();
  });
}
draw();
</script></html>"""


def write_joint_chart(path: Path, study: Study, production: Production) -> None:
    """把 25 个移除区间放在同一张图上，每条线连接 12 个初始 T 的结果。"""
    gaps = {row.setting: row.mean_gap for row in study.rows}
    lines = []
    # 颜色区分移除下限，线型区分移除上限。图例按下限、上限依次递增排列。
    for color, lower in enumerate(LOWERS):
        for dash, upper in enumerate(sorted(UPPERS)):
            interval = lower, upper
            lines.append({"name": f"{lower}%–{upper}%", "colorGroup": color, "dashPattern": dash,
                          "y": [gaps[Setting(t, interval)] for t in T_VALUES]})
    data = json.dumps({"x": T_VALUES, "lines": lines}, ensure_ascii=False, allow_nan=False)
    chart = CHART.replace("__PRODUCTION__", production.describe()).replace("__DATA__", data)
    path.write_text(chart, encoding="utf-8")


def write_runtime(path: Path, started: float, args: argparse.Namespace, instance_paths: list[Path],
                  instances: list[Instance], production: Production, study: Study) -> None:
    """记录实际等待时间、各进程累计 CPU 时间及复现实验所需的输入。"""
    elapsed = perf_counter() - started
    seeds = tuple(dict.fromkeys(args.seeds))
    settings = len(study.rows)
    planned = settings * study.repeats
    feasible = sum(row.feasible for row in study.rows)
    thresholds = "、".join(f"{value:g}%" for value in T_VALUES)
    lower_bounds = "、".join(f"{value}%" for value in LOWERS)
    upper_bounds = "、".join(f"{value}%" for value in sorted(UPPERS))

    lines = ["ALNS 调参运行报告", "", f"使用的客户算例（{len(instances)} 个）"]
    for path_item, instance in zip(instance_paths, instances):
        lines.append(f"  {path_item.name}，{len(instance.customers)} 个客户，{describe_fleet(instance)}")
        lines.append(f"    文件 {path_item}")

    lines.extend([
        "  车辆上限由参考路线数确定。插入阶段按标准工时排定客户顺序，固定路线后优化打印模式。",
        "", "生产系数", f"  {production.describe()}",
        "", "调参设计",
        f"  复现实验可用 --mu {production.mu!r} --fast-mu {production.fast_time!r}"
        f" --premium {production.premium_rate!r}。",
        f"  {len(T_VALUES)} 个初始 T × {len(REMOVAL_RANGES)} 个移除区间，共 {settings} 组参数。",
        f"  初始 T 取 {thresholds}。移除下限取 {lower_bounds}，上限取 {upper_bounds}。",
        f"  所有参数组共用这 {len(instances)} 个不同的算例，所用随机种子为 {'、'.join(map(str, seeds))}。",
        f"  每个算例运行 {len(seeds)} 次。每组共 {study.repeats} 次，每次 {args.iterations} 轮，共 {planned:,} 次试验。",
        "", "运行时间",
        f"  总耗时 {elapsed:.3f} 秒，使用 {study.workers} 个进程。",
        f"  本次启动的交叉测试耗时 {study.seconds:.3f} 秒，全部试验累计 CPU 时间 {study.cpu_seconds:.3f} 秒。",
        "", "调参结果",
        f"  可行试验 {feasible:,}/{planned:,} 次。",
        "  相对差距以各算例在本轮全部参数组和种子中取得的最低目标值为基准。",
        f"  全部组合中，{describe_result(best_row(study))}。",
    ])
    for threshold in T_VALUES:
        row = best_row(study, threshold=threshold)
        if row is not None:
            lines.append(f"  固定此初始阈值时，{describe_result(row)}。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def main() -> int:
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    add_production_arguments(parser)
    parser.add_argument("--instances", nargs="+", type=Path, default=DEFAULT_INSTANCES, help="算例文件")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS, help="随机种子")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS, help="每次求解的迭代数")
    parser.add_argument("--workers", type=int, default=min(6, cpu_count() or 1), help="并行进程数")
    parser.add_argument("--output-dir", type=Path, help="CSV、折线图及报告的输出目录")
    parser.add_argument("--run-convergence", action="store_true",
                        help="调参完成后用胜出组合重跑 C101 收敛实验")
    args = parser.parse_args()
    if min(args.workers, args.iterations) < 1:
        parser.error("进程数和迭代数须为正数")
    try:
        production = production_from_args(args)
        instance_paths = list(dict.fromkeys(path.resolve() for path in args.instances))
        # 每个算例的车辆上限只在读取时构造一次。所有种子和调参配置共用该车队。
        instances = [read_instance(path, production) for path in instance_paths]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    destination = args.output_dir or Path(__file__).resolve().parent / "results" / "独立运行" / "交叉调参" / f"T与移除区间交叉测试_{args.iterations}轮"
    if args.output_dir is None and production != DEFAULT_PRODUCTION:
        destination = destination / f"标准μ={production.mu}_快速μ={production.fast_time}_费用系数={production.premium_rate}"
    destination.mkdir(parents=True, exist_ok=True)
    print(production.describe())
    for path, instance in zip(instance_paths, instances):
        print(f"{path.name}，{describe_fleet(instance)}")
    configuration = {
        "input_files": [(str(path), sha256(path.read_bytes()).hexdigest()) for path in instance_paths],
        "seeds": tuple(dict.fromkeys(args.seeds)), "iterations": args.iterations,
        "production": (production.mu, production.fast_time, production.premium_rate),
        "thresholds": T_VALUES, "removal_ranges": REMOVAL_RANGES, "chunk_size": SETTINGS_PER_TASK,
        "solver_sha256": sha256(Path(__file__).with_name("solve_single_instance.py").read_bytes()).hexdigest(),
    }
    signature = sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    args.instances = instance_paths
    try:
        study = run_study(instances, args, destination / "调参进度.json", signature)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    write_csv(destination / "组合对照.csv", study)
    write_joint_chart(destination / "交叉调参折线图.html", study, production)
    write_runtime(destination / "运行时间报告.txt", started, args, instance_paths, instances, production, study)
    best = best_row(study)
    print(describe_result(best), flush=True)
    print(destination.resolve(), flush=True)
    if best is None:
        return 1
    lower, upper = best.setting.removal
    (destination / "最优参数.json").write_text(json.dumps({
        **configuration, "initial_threshold_percent": best.setting.threshold, "removal_percent": [lower, upper],
        "mean_relative_gap_percent": best.mean_gap, "mean_cost": best.mean_cost,
        "feasible_trials": best.feasible, "planned_trials": study.repeats,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.run_convergence:
        script = Path(__file__).resolve().with_name("plot_alns_convergence.py")
        return run([executable, "-B", str(script), "--t", str(best.setting.threshold),
                    "--destroy-percent", str(lower), str(upper), "--seed", str(args.seeds[0]),
                    "--mu", str(production.mu), "--fast-mu", str(production.fast_time),
                    "--premium", str(production.premium_rate), "--iterations", "50000",
                    "--timing-interval", "2000", "--output-dir", str(destination / "最优参数收敛实验")]).returncode
    return 0


if __name__ == "__main__":
    # Windows 启动子进程时会重新加载模块，入口保护避免子进程重复启动整套实验。
    raise SystemExit(main())
