"""算例读取：把 .dat 文件解析成 `model.Instance`，并做格式校验。"""

from __future__ import annotations

from math import hypot, isfinite
from pathlib import Path

from .model import Customer, Instance


def read_instance_data(path: Path, expected_mu: int | None = None) -> Instance:
    """读取算例数据和距离矩阵。

    文件格式：五项表头（客户数 / 每车打印机数 / 车辆数 / 容量 / 最迟返仓）、
    每位客户一行（id x y demand TW1 TW2 service）、若干行同坐标仓库记录、末行 μ。
    """
    rows = [line.split() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(rows) < 8 or any(len(row) != 1 for row in rows[:5] + rows[-1:]):
        raise ValueError("数据格式有误，需要五项表头及末行工时系数")
    n, printers, file_vehicles = (int(row[0]) for row in rows[:3])
    capacity, horizon = (float(row[0]) for row in rows[3:5])
    file_mu = float(rows[-1][0])
    if (n, printers) != (50, 1):
        raise ValueError("请选择 50 客户、每车一台打印机的算例")
    if expected_mu is not None and file_mu != expected_mu:
        raise ValueError(f"请选择文件 μ={expected_mu} 的算例，当前为 μ={file_mu:g}")
    if file_vehicles < 1 or any(not isfinite(value) or value <= 0 for value in (capacity, horizon)):
        raise ValueError("车辆数、容量和返仓时限必须为正数")

    nodes = rows[5:-1]
    if len(nodes) != n + file_vehicles or any(len(row) != 7 for row in nodes):
        raise ValueError("客户或仓库行数有误，每行应有七个字段")
    points = tuple(Customer(int(row[0]), *map(float, row[1:])) for row in nodes)
    customers, depots = points[:n], points[n:]
    depot = depots[0]
    if len({customer.number for customer in customers}) != n:
        raise ValueError("客户编号有重复")
    for customer in customers:
        data = (customer.x, customer.y, customer.demand, customer.ready, customer.due, customer.service)
        if (not all(map(isfinite, data)) or customer.demand <= 0
                or not 0 <= customer.ready <= customer.due or customer.service < 0):
            raise ValueError(f"客户 {customer.number} 的坐标、需求、时间窗或服务时长有误")
    if (not all(map(isfinite, (depot.x, depot.y))) or
            any((p.x, p.y, p.demand, p.service) != (depot.x, depot.y, 0, 0) for p in depots)):
        raise ValueError("仓库行应使用相同坐标，且需求和服务时长为零")

    # 仓库在文件中重复写出。距离矩阵只存一份仓库，将其放在客户之后。
    locations = customers + (depot,)
    distances = tuple(tuple(hypot(a.x - b.x, a.y - b.y) for b in locations) for a in locations)
    return Instance(customers, distances, capacity, horizon, int(file_mu), file_vehicles)
