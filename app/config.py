# -*- coding: utf-8 -*-
"""
Py 芯智语 - 全局配置
包含数据库、模型路径、端口、Redis 等所有配置项
"""
import os


class Config:
    """基础配置"""

    # ==================== 项目根路径 ====================
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # ==================== Flask 配置 ====================
    SECRET_KEY = os.environ.get("SECRET_KEY", "py-ai-chat-secret-key-2024")
    DEBUG = os.environ.get("DEBUG", "True").lower() == "true"
    HOST = os.environ.get("HOST", "0.0.0.0")
    PORT = int(os.environ.get("PORT", 5000))

    # ==================== MySQL 数据库配置 ====================
    MYSQL_HOST = os.environ.get("MYSQL_HOST", "127.0.0.1")
    MYSQL_PORT = int(os.environ.get("MYSQL_PORT", 3306))
    MYSQL_USER = os.environ.get("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "lhbyyds123!")
    MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "py_ai_chat")

    # ==================== Redis 配置 ====================
    REDIS_HOST = os.environ.get("REDIS_HOST", "127.0.0.1")
    REDIS_PORT = int(os.environ.get("REDIS_PORT", 6379))
    REDIS_DB = int(os.environ.get("REDIS_DB", 0))
    REDIS_PASSWORD = os.environ.get("REDIS_PASSWORD", None)
    # 高频答案缓存过期时间（秒）
    REDIS_CACHE_TTL = int(os.environ.get("REDIS_CACHE_TTL", 3600))

    # ==================== BERT 模型配置 ====================
    MODEL_NAME = "bert-base-chinese"
    MODEL_DIR = os.path.join(BASE_DIR, "data", "model", "bert_finetuned")
    MODEL_MAX_LEN = 128
    MODEL_BATCH_SIZE = 16
    MODEL_LEARNING_RATE = 3e-5
    MODEL_EPOCHS = 5
    MODEL_DROPOUT = 0.2
    MODEL_CONFIDENCE_THRESHOLD = 0.65  # 低于此阈值降级到知识库匹配

    # ==================== 知识图谱配置 ====================
    KG_ENTITY_EMBEDDING_DIM = 100  # 实体嵌入维度
    KG_RELATION_TYPES = [
        "属于",     # 课程属于院系
        "开设",     # 院系开设课程
        "要求",     # 课程要求先修课
        "授课",     # 教师授课
        "所属",     # 教师所属院系
        "位于",     # 地点位于校区
        "适用",     # 政策适用群体
        "发布",     # 院系发布政策
    ]
    KG_ENTITY_TYPES = ["院系", "课程", "教师", "政策", "地点"]

    # ==================== 对话配置 ====================
    MAX_CONTEXT_ROUNDS = 5       # 多轮对话最大上下文轮数
    DIALOG_STATE_SLOTS = ["院系", "课程", "教师", "地点", "指代"]
    SENSITIVE_WORDS = []          # 敏感词列表（按需填充）
    CAMPUS_KEYWORDS = [           # 校园相关关键词，用于过滤非校园问题
        # === 通用关键词 ===
        "招生", "课程", "学籍", "奖助", "奖学金", "助学金",
        "宿舍", "食堂", "图书馆", "选课", "成绩", "考试",
        "毕业", "学位", "辅导员", "院系", "专业", "教师",
        "学分", "补考", "重修", "转专业", "学费", "报到",
        "校园", "校区", "教学楼", "实验室", "实习", "社团",
        # === 👇 南京工业职业技术大学 特色关键词 ===
        "南京工业职业技术大学", "南工", "南工院", "仙林校区", "天堂校区",
        "羊山北路", "敬业乐群", "黄炎培", "机械工程学院", "电气工程学院",
        "航空工程学院", "计算机与软件学院", "经济管理学院", "商务贸易学院",
        "艺术设计学院", "国际教育学院", "梧桐苑", "机械电子", "自动化",
        "智能制造", "软件工程", "无人机", "飞行器", "新能源汽车", "专转本",
    ]

    # ==================== Gunicorn 配置 ====================
    GUNICORN_WORKERS = int(os.environ.get("GUNICORN_WORKERS", 4))
    GUNICORN_TIMEOUT = int(os.environ.get("GUNICORN_TIMEOUT", 120))

    # ==================== 爬虫配置 ====================
    CRAWL_DELAY = 1.0             # 爬虫请求间隔（秒），遵守 robots.txt
    CRAWL_USER_AGENT = (
        "Mozilla/5.0 (compatible; PyXinZhiYu/1.0; Educational use only)"
    )


class DevelopmentConfig(Config):
    """开发环境配置"""
    DEBUG = True


class ProductionConfig(Config):
    """生产环境配置"""
    DEBUG = False


class TestingConfig(Config):
    """测试环境配置"""
    TESTING = True
    MYSQL_DATABASE = "py_ai_chat_test"


# 配置字典
config_dict = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
    "default": DevelopmentConfig,
}

# 默认导出
config = DevelopmentConfig()
