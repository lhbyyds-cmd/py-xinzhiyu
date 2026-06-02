# -*- coding: utf-8 -*-
"""
Py 芯智语 - 自动扩容监控脚本
当 CPU 使用率超过 80% 时自动增加 Gunicorn Worker 数量

使用方式（crontab 每分钟执行）:
    * * * * * cd /path/to/py_ai_chat && python scripts/auto_scale.py
"""

import os
import sys
import json
import time
import psutil
import logging
import subprocess
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

# 阈值配置
CPU_HIGH_THRESHOLD = 80.0    # CPU > 80% 触发扩容
CPU_LOW_THRESHOLD = 30.0     # CPU < 30% 触发缩容
MAX_WORKERS = 8              # 最大 Worker 数
MIN_WORKERS = 2              # 最小 Worker 数
CHECK_INTERVAL = 3           # 连续检查次数
GUNICORN_PID_FILE = "/tmp/gunicorn_py_ai_chat.pid"

# Gunicorn 重载命令
RELOAD_CMD = "kill -HUP $(cat {})".format(GUNICORN_PID_FILE)


def get_cpu_usage(interval: float = 1.0) -> float:
    """获取当前 CPU 使用率（百分比）"""
    return psutil.cpu_percent(interval=interval)


def get_current_workers() -> int:
    """获取当前 Gunicorn Worker 数量"""
    # 从环境变量或配置文件读取
    return int(os.environ.get("GUNICORN_WORKERS", 4))


def get_active_connections() -> int:
    """获取当前活跃连接数（通过 Redis 或端口估算）"""
    # 简化实现：通过 Flask 健康检查接口获取
    try:
        import urllib.request
        port = os.environ.get("PORT", "5000")
        url = f"http://127.0.0.1:{port}/api/health"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            return data.get("active_sessions", 0)
    except Exception:
        return 0


def reload_gunicorn(new_workers: int):
    """更新环境变量并重载 Gunicorn

    注意：需要修改 gunicorn_config.py 中的 workers 值并发送 HUP 信号
    """
    logger.info(f"[AutoScale] 调整 Worker 数量: → {new_workers}")

    os.environ["GUNICORN_WORKERS"] = str(new_workers)

    # 发送 HUP 信号优雅重载
    if os.path.exists(GUNICORN_PID_FILE):
        try:
            subprocess.run(["kill", "-HUP", f"$(cat {GUNICORN_PID_FILE})"],
                           shell=True, check=True)
            logger.info("[AutoScale] Gunicorn 重载信号已发送")
        except subprocess.CalledProcessError as e:
            logger.error(f"[AutoScale] 重载失败: {e}")
    else:
        logger.warning(f"[AutoScale] PID 文件不存在: {GUNICORN_PID_FILE}")


def run_scaling_check():
    """执行扩容/缩容检查"""
    # 连续采样
    cpu_samples = []
    for i in range(CHECK_INTERVAL):
        cpu = get_cpu_usage(interval=1.0)
        cpu_samples.append(cpu)
        time.sleep(0.5)

    avg_cpu = sum(cpu_samples) / len(cpu_samples)
    current_workers = get_current_workers()
    active_conns = get_active_connections()

    logger.info(
        f"[AutoScale] CPU: {avg_cpu:.1f}%, "
        f"Workers: {current_workers}, "
        f"Active: {active_conns}"
    )

    # 扩容判断
    if avg_cpu > CPU_HIGH_THRESHOLD and current_workers < MAX_WORKERS:
        new_workers = min(current_workers + 2, MAX_WORKERS)
        logger.warning(
            f"[AutoScale] 🔺 CPU {avg_cpu:.1f}% > {CPU_HIGH_THRESHOLD}%, "
            f"扩容: {current_workers} → {new_workers}"
        )
        reload_gunicorn(new_workers)

    # 缩容判断
    elif avg_cpu < CPU_LOW_THRESHOLD and current_workers > MIN_WORKERS:
        new_workers = max(current_workers - 1, MIN_WORKERS)
        logger.info(
            f"[AutoScale] 🔻 CPU {avg_cpu:.1f}% < {CPU_LOW_THRESHOLD}%, "
            f"缩容: {current_workers} → {new_workers}"
        )
        reload_gunicorn(new_workers)

    else:
        logger.info(f"[AutoScale] ✅ 当前配置合适，无需调整")


def main():
    logger.info("=" * 40)
    logger.info("Py 芯智语 - 自动扩容检查")
    logger.info("=" * 40)

    try:
        run_scaling_check()
    except Exception as e:
        logger.exception(f"[AutoScale] 检查异常: {e}")


if __name__ == "__main__":
    main()
