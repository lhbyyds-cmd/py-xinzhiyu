# -*- coding: utf-8 -*-
"""
Py 芯智语 - 校园专属 AI 对话系统
Flask Application Factory
"""
from flask import Flask, render_template


def create_app(config_name="default"):
    """创建 Flask 应用实例（工厂模式）"""
    app = Flask(
        __name__,
        template_folder="../frontend",
        static_folder="../frontend",
        static_url_path="",
    )

    # 加载配置
    from app.config import config
    app.config.from_object(config)

    # ==================== 首页路由 ====================
    @app.route("/")
    def index():
        return render_template("index.html")

    # 注册蓝图
    from app.api.routes import api_bp
    app.register_blueprint(api_bp, url_prefix="/api")

    # 初始化数据库
    from app.database.db_manager import init_db
    init_db(app)

    # CORS 支持（开发环境）
    @app.after_request
    def add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
        response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
        return response

    return app
