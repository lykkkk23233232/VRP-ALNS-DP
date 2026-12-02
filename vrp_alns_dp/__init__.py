"""vrp_alns_dp —— 移动生产配送（双速打印）的库层。

分层对应求解流程：
    model     ① 题目账：算例数据，不含实验参数
    problem   ② 口径账：题目 + 本次实验的 Policy 与车辆上限
    evaluation ⑤ 评价与排产：给定路线算成本、固定顺序下定打印模式（精确 DP）
    construction ③ 初始解：参考车队、插入打分、随机插回
    operators    ④ 算子：移除与修复
    alns         ④ 主循环：阈值接受 + 自适应算子权重
    io_instances 算例读取
    config       配置注入（config.toml）

脚本层不应再直接实现上述任何一件事，只负责解析参数、调用本包、写出结果。
"""

from .alns import DESTROY_SCORES, SolverSettings, removal_counts, run_alns
from .config import SETTINGS, Settings, load_raw
from .construction import (
    DEFAULT_RESTARTS,
    initial_solution,
    insertion_score,
    optimize_solution,
    reference_fleet,
)
from .evaluation import (
    EPSILON,
    CostBreakdown,
    Objective,
    RouteResult,
    Solution,
    Stop,
    evaluate_route,
    optimize_fixed_route,
)
from .io_instances import read_instance_data
from .model import MODES, Customer, Instance, Mode, Route, Visit
from .operators import DESTROY_OPERATORS, geo_destroy, random_destroy, random_repair
from .problem import CapRule, Policy, Problem, Production

__all__ = [
    "MODES", "CapRule", "CostBreakdown", "Customer", "DESTROY_OPERATORS", "DESTROY_SCORES",
    "DEFAULT_RESTARTS", "EPSILON", "Instance", "Mode", "Objective", "Policy", "Problem",
    "Production", "Route", "RouteResult", "SETTINGS", "Settings", "Solution",
    "SolverSettings", "Stop", "Visit", "evaluate_route", "geo_destroy", "initial_solution",
    "insertion_score", "load_raw", "optimize_fixed_route", "optimize_solution",
    "random_destroy", "random_repair", "read_instance_data", "reference_fleet",
    "removal_counts", "run_alns",
]
