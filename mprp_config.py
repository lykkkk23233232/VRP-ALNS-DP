"""兼容层：配置加载的实现已迁到 `vrp_alns_dp.config`。

保留这个文件名，是为了让 `from mprp_config import SETTINGS` 这类旧写法继续可用。
新代码请直接 `from vrp_alns_dp.config import SETTINGS`。
"""

from __future__ import annotations

from vrp_alns_dp.config import (
    BUILTIN,
    CONFIG_ENV,
    CONFIG_PATH,
    REPO_ROOT,
    SETTINGS,
    Settings,
    load_raw,
    resolve_path,
)

__all__ = ["BUILTIN", "CONFIG_ENV", "CONFIG_PATH", "REPO_ROOT", "SETTINGS", "Settings",
           "load_raw", "resolve_path", "main"]


def main() -> int:
    """打印当前生效的配置（等价于 `python -m vrp_alns_dp.config` 的旧入口）。"""
    settings = SETTINGS
    origin = settings.source if settings.source else "未找到配置文件，使用内置默认值"
    print(f"配置来源：{origin}\n")
    print("[dataset]")
    print(f"  μ = {settings.dataset_mu}   目录 = {settings.dataset_dir}   默认算例 = {settings.case}")
    print("[production]")
    print(f"  标准 {settings.standard_mu} / 快速 {settings.fast_mu}"
          f"   附加费系数 {settings.premium_rate} → {settings.standard_mu * settings.premium_rate:g}/单位需求")
    print("[solver]")
    print(f"  种子 {settings.seed}   阈值 {settings.t_percent:g}%"
          f"   移除 {settings.removal_percent[0]}%–{settings.removal_percent[1]}%"
          f"   轮数 {settings.iterations}   初始解重试 {settings.restarts}")
    print("[experiments]")
    for name, section in settings.experiments.items():
        preview = ", ".join(f"{key}={value}" for key, value in section.items())
        print(f"  {name}: {preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
