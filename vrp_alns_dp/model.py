"""题目账：只由算例文件决定的纯数据，不含任何实验参数。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple


class Mode(Enum):
    """每位客户的订单只在这两种生产模式中选择。"""

    STANDARD = "标准"
    FAST = "快速"


MODES = tuple(Mode)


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
    """一道题。这里不出现 μ、附加费、车队规模等"怎么解"的东西。"""

    customers: tuple[Customer, ...]
    distances: tuple[tuple[float, ...], ...]
    capacity: float
    horizon: float              # 最迟返仓时刻
    file_mu: int                # 算例文件末行的 μ，仅用于校验数据版本
    file_vehicles: int          # 算例文件第 3 个数 = 该算例允许的最大车辆数

    @property
    def depot(self) -> int:
        """仓库在距离矩阵中的下标（排在所有客户之后）。"""
        return len(self.customers)


class Visit(NamedTuple):
    """路线上的一个站：（客户下标，生产模式）。"""

    customer: int
    mode: Mode


Route = tuple[Visit, ...]
