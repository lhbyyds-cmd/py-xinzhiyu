# -*- coding: utf-8 -*-
"""
Py 芯智语 - Gunicorn 配置文件

使用方式:
    gunicorn -c gunicorn_config.py run:app

生产环境推荐: 2核4G → workers=4
"""

import os
import multiprocessing

# 绑定地址和端口
bind = f"{os.environ.get('HOST', '0.0.0.0')}:{os.environ.get('PORT', '5000')}"

# Worker 数量（2核4G建议4个）
workers = int(os.environ.get("GUNICORN_WORKERS", 4))

# Worker 类型（sync/gevent）
worker_class = "gevent"

# 每个 worker 的线程数
threads = 2

# 请求超时（秒）
timeout = int(os.environ.get("GUNICORN_TIMEOUT", 120))

# 最大请求数（超过后重启 worker，防止内存泄漏）
max_requests = 1000
max_requests_jitter = 50

# 日志
accesslog = os.environ.get("GUNICORN_ACCESS_LOG", "-")
errorlog = os.environ.get("GUNICORN_ERROR_LOG", "-")
loglevel = os.environ.get("GUNICORN_LOG_LEVEL", "info")

# 优雅重启
graceful_timeout = 30

# 预加载应用（节省内存）
preload_app = True

# Daemon 模式
daemon = os.environ.get("GUNICORN_DAEMON", "false").lower() == "true"
