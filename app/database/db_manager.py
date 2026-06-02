# -*- coding: utf-8 -*-
"""
Py 芯智语 - 数据库管理模块
MySQL 连接、表结构定义、CRUD 操作
"""

import pymysql
import pymysql.cursors
from contextlib import contextmanager
from flask import current_app


class DatabaseManager:
    """MySQL 数据库管理器"""

    def __init__(self, app=None):
        self._connection = None
        if app is not None:
            self.init_app(app)

    def init_app(self, app):
        """从 Flask app 配置初始化"""
        self._config = {
            "host": app.config.get("MYSQL_HOST", "127.0.0.1"),
            "port": app.config.get("MYSQL_PORT", 3306),
            "user": app.config.get("MYSQL_USER", "root"),
            "password": app.config.get("MYSQL_PASSWORD", "root"),
            "database": app.config.get("MYSQL_DATABASE", "py_ai_chat"),
            "charset": "utf8mb4",
            "cursorclass": pymysql.cursors.DictCursor,
        }

    def get_connection(self):
        """获取数据库连接"""
        try:
            conn = pymysql.connect(**self._config)
            return conn
        except pymysql.Error as e:
            raise RuntimeError(f"数据库连接失败: {e}")

    @contextmanager
    def get_cursor(self):
        """上下文管理器：自动提交/回滚并关闭连接"""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            yield cursor
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()
            conn.close()

    # ==================== 表结构创建 ====================

    def create_tables(self):
        """创建 conversations 和 knowledge_base 两张表"""
        sql_conversations = """
        CREATE TABLE IF NOT EXISTS conversations (
            id              BIGINT AUTO_INCREMENT PRIMARY KEY,
            session_id      VARCHAR(64)  NOT NULL COMMENT '会话ID',
            user_question   TEXT         NOT NULL COMMENT '用户问题',
            bot_answer      TEXT         NOT NULL COMMENT 'AI回答',
            intent          VARCHAR(32)  DEFAULT '' COMMENT '意图分类',
            confidence      FLOAT        DEFAULT 0.0 COMMENT '模型置信度',
            timestamp       DATETIME     DEFAULT CURRENT_TIMESTAMP COMMENT '记录时间',
            feedback        TINYINT      DEFAULT 0 COMMENT '反馈：0无 1点赞 2点踩',
            INDEX idx_session (session_id),
            INDEX idx_timestamp (timestamp)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='对话记录表';
        """

        sql_knowledge = """
        CREATE TABLE IF NOT EXISTS knowledge_base (
            id              BIGINT AUTO_INCREMENT PRIMARY KEY,
            question        VARCHAR(512) NOT NULL COMMENT '标准问题',
            answer          TEXT         NOT NULL COMMENT '标准答案',
            intent          VARCHAR(32)  DEFAULT 'general' COMMENT '意图',
            frequency       INT          DEFAULT 0 COMMENT '命中次数',
            created_at      DATETIME     DEFAULT CURRENT_TIMESTAMP,
            updated_at      DATETIME     DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            INDEX idx_question (question(128)),
            INDEX idx_intent (intent)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='知识库表';
        """

        with self.get_cursor() as cursor:
            cursor.execute(sql_conversations)
            cursor.execute(sql_knowledge)

    # ==================== conversations 表 CRUD ====================

    def save_conversation(self, session_id, question, answer, intent="", confidence=0.0):
        """保存一条对话记录"""
        sql = """
        INSERT INTO conversations (session_id, user_question, bot_answer, intent, confidence)
        VALUES (%s, %s, %s, %s, %s)
        """
        with self.get_cursor() as cursor:
            cursor.execute(sql, (session_id, question, answer, intent, confidence))
            return cursor.lastrowid

    def get_history(self, session_id, limit=50):
        """按 session_id 获取对话历史，最近的在前面"""
        sql = """
        SELECT id, user_question, bot_answer, intent, confidence, timestamp, feedback
        FROM conversations
        WHERE session_id = %s
        ORDER BY timestamp DESC
        LIMIT %s
        """
        with self.get_cursor() as cursor:
            cursor.execute(sql, (session_id, limit))
            return cursor.fetchall()

    def update_feedback(self, conversation_id, feedback):
        """更新用户反馈（点赞/点踩）"""
        sql = "UPDATE conversations SET feedback = %s WHERE id = %s"
        with self.get_cursor() as cursor:
            cursor.execute(sql, (feedback, conversation_id))
            return cursor.rowcount

    # ==================== knowledge_base 表 CRUD ====================

    def search_knowledge(self, query, top_k=5):
        """模糊搜索知识库 - 双向关键词匹配"""
        # 方法一: 数据库问题包含用户查询
        sql = """
        SELECT id, question, answer, intent, frequency
        FROM knowledge_base
        WHERE question LIKE %s
        ORDER BY frequency DESC
        LIMIT %s
        """
        with self.get_cursor() as cursor:
            cursor.execute(sql, (f"%{query}%", top_k))
            results = cursor.fetchall()

        if results:
            return results

        # 方法二: 提取用户查询中的关键词进行匹配
        # 按字符切分成2-4字词组逐词匹配
        keywords = []
        for i in range(len(query)):
            for j in range(2, 5):
                if i + j <= len(query):
                    keywords.append(query[i:i + j])
        # 去重并按长度降序（长词优先）
        keywords = sorted(set(keywords), key=len, reverse=True)
        # 取前8个关键词
        keywords = keywords[:8]

        if not keywords:
            return []

        conditions = " OR ".join(["question LIKE %s"] * len(keywords))
        sql = f"""
        SELECT id, question, answer, intent, frequency,
               ({" + ".join([f"CASE WHEN question LIKE %s THEN 1 ELSE 0 END"] * len(keywords))}) AS score
        FROM knowledge_base
        WHERE {conditions}
        ORDER BY score DESC, frequency DESC
        LIMIT %s
        """
        params = [f"%{kw}%" for kw in keywords]
        # params repeated twice: once for WHERE, once for SELECT scoring
        params = params + params + [top_k]
        with self.get_cursor() as cursor:
            cursor.execute(sql, params)
            return cursor.fetchall()

    def get_all_knowledge(self):
        """获取全部知识库条目"""
        sql = "SELECT id, question, answer, intent FROM knowledge_base"
        with self.get_cursor() as cursor:
            cursor.execute(sql)
            return cursor.fetchall()

    def insert_knowledge(self, question, answer, intent="general"):
        """插入知识库条目"""
        sql = """
        INSERT INTO knowledge_base (question, answer, intent)
        VALUES (%s, %s, %s)
        """
        with self.get_cursor() as cursor:
            cursor.execute(sql, (question, answer, intent))
            return cursor.lastrowid

    def increment_knowledge_frequency(self, knowledge_id):
        """知识库条目命中次数+1"""
        sql = "UPDATE knowledge_base SET frequency = frequency + 1 WHERE id = %s"
        with self.get_cursor() as cursor:
            cursor.execute(sql, (knowledge_id,))

    def batch_insert_knowledge(self, records):
        """批量插入知识库"""
        sql = "INSERT INTO knowledge_base (question, answer, intent) VALUES (%s, %s, %s)"
        with self.get_cursor() as cursor:
            cursor.executemany(sql, records)


# 全局单例
db_manager = DatabaseManager()


def init_db(app):
    """初始化数据库：设置配置 + 建表"""
    db_manager.init_app(app)
    try:
        db_manager.create_tables()
        app.logger.info("[DB] 数据库表初始化成功")
    except Exception as e:
        app.logger.error(f"[DB] 数据库表初始化失败: {e}")
