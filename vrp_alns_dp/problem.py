"""口径账：题目 + 本次实验怎么解它。

这里解决原来 `standard_mu: float | None` 被穿线 34 次的问题：
评价口径收进 `Policy`，车辆上限收进 `Problem.cap`，两者都只构造一次。

`Production` 的字段名沿用重构前的 `mu / fast_time / premium_rate`，
以免冻结的脚本层需要改动。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite

from .model import Customer, Instance, Mode


@dataclass(frozen=True)
class Production:
    """生产与定价参数。快印附加费 = mu × premium_rate。"""

    mu: float = 5.0                 # 标准模式单位打印工时
    fast_time: float = 3.0          # 快速模式单位打印工时
    premium_rate: float = 0.15      # 附加费系数

    def __post_init__(self) -> None:
        if not isfinite(self.mu) or self.mu <= 0:
            raise ValueError("标准单位工时 μ 须为正且有限")
        if not 0 < self.fast_time < self.mu:
            raise ValueError("快速单位工时须大于 0 且小于标准单位工时")
        if not isfinite(self.premium_rate) or self.premium_rate <= 0:
            raise ValueError("快速附加费系数须为正且有限")

    @property
    def fast_fee(self) -> float:
        fee = self.mu * self.premium_rate
        if not isfinite(fee) or fee <= 0:
            raise ValueError("每单位需求的快速附加费超出数值范围")
        return fee

    def describe(self) -> str:
        return (f"生产系数 μ = {self.fast_time:g}、{self.mu:g}，"
                "分别为快速和标准生产每单位需求的打印工时。"
                f"每单位需求附加费为标准 0、快速 {self.fast_fee:g}"
                f"（系数 {self.premium_rate:g}）。")


@dataclass(frozen=True)
class Policy:
    """"这一单打多久、收多少钱"的唯一出口。

    standard_mu 为 None 时用 production.mu（双速口径）；
    指定数值时用它替换标准分支的工时（单速实验口径），快速分支保持不变——
    与重构前的 `evaluate_route(..., standard_mu=...)` 行为完全一致。
    """

    production: Production
    standard_mu: float | None = None

    @classmethod
    def dual(cls, production: Production) -> "Policy":
        return cls(production)

    @classmethod
    def uniform(cls, production: Production, mu: float) -> "Policy":
        return cls(production, mu)

    @property
    def resolved_standard_mu(self) -> float:
        return self.production.mu if self.standard_mu is None else self.standard_mu

    def duration(self, customer: Customer, mode: Mode) -> float:
        if mode is Mode.FAST:
            return customer.demand * self.production.fast_time
        return customer.demand * self.resolved_standard_mu

    def fee(self, customer: Customer, mode: Mode) -> float:
        if mode is Mode.FAST:
            return customer.demand * self.production.fast_fee
        return 0.0


class CapRule(Enum):
    """车辆上限的取法。"""

    FILE = "file"            # 论文口径：算例文件给定的最大车辆数
    REFERENCE = "reference"  # 旧口径：按标准工时重建的参考车队条数（仅供对照）


@dataclass(frozen=True)
class Problem:
    """一道题 + 本次怎么解它。"""

    instance: Instance
    policy: Policy
    cap: int
    cap_rule: CapRule = CapRule.FILE

    def __post_init__(self) -> None:
        if self.cap < 1:
            raise ValueError("车辆上限必须为正整数")

    @property
    def vehicles(self) -> int:
        return self.cap
