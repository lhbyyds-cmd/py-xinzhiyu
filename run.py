# -*- coding: utf-8 -*-
"""
Py 芯智语 - 应用启动入口

开发环境:
    python run.py

生产环境 (Gunicorn):
    gunicorn -c gunicorn_config.py run:app

访问:
    http://localhost:5000
"""

import os
import sys
from pathlib import Path

# 确保项目根目录在 Python 路径中
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from app import create_app

# 创建应用实例（供 gunicorn 使用）
app = create_app()


def main():
    """开发服务器启动"""
    from app.config import config

    host = config.HOST
    port = config.PORT
    debug = config.DEBUG

    print("=" * 50)
    print("  🐍 Py 芯智语 - 校园 AI 对话系统")
    print("=" * 50)
    print(f"  访问地址: http://{host}:{port}")
    print(f"  调试模式: {'开启' if debug else '关闭'}")
    print("=" * 50)

    app.run(
        host=host,
        port=port,
        debug=debug,
        threaded=True,
    )


if __name__ == "__main__":
    main()
