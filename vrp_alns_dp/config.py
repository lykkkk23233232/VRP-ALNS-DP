"""实验配置：从 config.toml 注入，缺文件时回落到内置默认值。

优先级（高 → 低）：
    命令行参数 > MPRP_CONFIG 指向的配置文件 > 仓库根的 config.toml > 内置 BUILTIN
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONFIG_ENV = "MPRP_CONFIG"
REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config.toml"

BUILTIN: dict[str, Any] = {
    "dataset": {"mu": 3, "dir": "MPRP_c++_50_1_3", "case": "R101.dat"},
    "production": {"standard_mu": 5.0, "fast_mu": 3.0, "premium_rate": 0.15},
    "solver": {"seed": 11, "t_percent": 2.5, "removal_percent": [5, 30],
               "iterations": 10000, "restarts": 150},
    "experiments": {
        "tune": {
            "t_values": [1, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 30, 40, 50],
            "lowers": [5, 10, 15, 20, 25],
            "uppers": [50, 45, 40, 35, 30],
            "iterations": 10000,
            "seeds": [11],
            "instances": ["C101", "C105", "C201", "R101", "R105",
                          "R201", "R205", "RC101", "RC105", "RC201"],
        },
        "convergence": {"case": "C101.dat", "iterations": 50000, "timing_interval": 2000},
        "mu_scan": {"case": "C101.dat", "start": 3.0, "stop": 5.0, "step": 0.1,
                    "iterations": 10000},
        "fee_scan": {"case": "C101.dat", "iterations": 10000,
                     "fees": [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                              11, 12, 13, 14, 15, 16, 18, 20]},
        "fixed_route": {"case": "C101.dat", "customers": [34, 23, 41, 24]},
    },
}


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    from_env = os.environ.get(CONFIG_ENV)
    return Path(from_env) if from_env else CONFIG_PATH


def load_raw(path: Path | None = None) -> tuple[dict, Path | None]:
    candidate = resolve_path(path)
    if candidate.is_file():
        with candidate.open("rb") as handle:
            return _merge(BUILTIN, tomllib.load(handle)), candidate
    return _merge(BUILTIN, {}), None


@dataclass(frozen=True)
class Settings:
    source: Path | None
    dataset_mu: int
    dataset_dir: str
    case: str
    standard_mu: float
    fast_mu: float
    premium_rate: float
    seed: int
    t_percent: float
    removal_percent: tuple[int, int]
    iterations: int
    restarts: int
    experiments: dict

    def experiment(self, name: str) -> dict:
        section = self.experiments.get(name)
        if section is None:
            raise KeyError(f"配置中缺少 [experiments.{name}] 一节")
        return dict(section)

    @property
    def dataset_path(self) -> Path:
        return REPO_ROOT / "datasets" / self.dataset_dir


def _build(config: dict, source: Path | None) -> Settings:
    dataset = config["dataset"]
    production = config["production"]
    solver = config["solver"]
    return Settings(
        source=source,
        dataset_mu=int(dataset["mu"]),
        dataset_dir=str(dataset["dir"]),
        case=str(dataset["case"]),
        standard_mu=float(production["standard_mu"]),
        fast_mu=float(production["fast_mu"]),
        premium_rate=float(production["premium_rate"]),
        seed=int(solver["seed"]),
        t_percent=float(solver["t_percent"]),
        removal_percent=tuple(int(value) for value in solver["removal_percent"]),
        iterations=int(solver["iterations"]),
        restarts=int(solver["restarts"]),
        experiments=config["experiments"],
    )


SETTINGS = _build(*load_raw())
