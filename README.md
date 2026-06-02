# 🐍 Py 芯智语 - 校园专属 AI 对话系统

> **Python 芯智语**：基于 BERT + Flask + MySQL 的校园智能问答系统，7×24 小时在线，覆盖招生政策、课程查询、校园生活三大场景。

---

## 📋 目录

- [项目简介](#项目简介)
- [技术栈](#技术栈)
- [项目结构](#项目结构)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [数据准备](#数据准备)
- [模型训练](#模型训练)
- [启动服务](#启动服务)
- [API 接口](#api-接口)
- [数据库设计](#数据库设计)
- [部署配置](#部署配置)
- [测试](#测试)

---

## 项目简介

校园师生查询招生政策、课程安排、学籍、奖助、校园生活等信息分散、效率低；通用 AI 准确率低。

本项目开发校园专属 AI 对话系统，核心指标：

| 指标 | 目标 |
|------|------|
| 回答准确率 | ≥ 85% |
| 并发支持 | 50 人 |
| 平均响应 | < 1.2 秒 |
| 覆盖场景 | 招生政策、课程查询、校园生活 |

---

## 技术栈

| 层级 | 技术 |
|------|------|
| **后端** | Python、Flask、Gunicorn、Nginx |
| **模型** | BERT-base-chinese、PyTorch、Transformers、spaCy |
| **数据** | Scrapy 爬虫、正则清洗、TFRecord、JSON |
| **数据库** | MySQL（conversations、knowledge_base） |
| **前端** | HTML、CSS、JavaScript（原生） |
| **部署** | 云服务器（2 核 4G 起步）、Redis 缓存 |

---

## 项目结构

```
py_ai_chat/
├── app/
│   ├── __init__.py          # Flask 应用工厂
│   ├── config.py            # 全局配置
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py        # Flask 路由：/chat、/history、/feedback
│   ├── models/
│   │   ├── __init__.py
│   │   ├── bert_model.py    # BERT 加载、推理、问答
│   │   └── knowledge_graph.py  # 校园知识图谱（5实体+8关系）
│   ├── database/
│   │   ├── __init__.py
│   │   └── db_manager.py    # MySQL 连接、表结构、CRUD
│   └── utils/
│       ├── __init__.py
│       ├── text_cleaner.py  # 正则清洗、去噪
│       ├── tokenizer.py     # spaCy 分词/词性标注
│       ├── entity_extractor.py  # 校园实体识别
│       └── dialog_state.py  # 对话状态跟踪
├── data/
│   ├── raw/                 # 爬虫原始数据
│   ├── processed/           # 清洗后 JSON、TFRecord
│   ├── knowledge_graph/     # 知识图谱数据
│   └── model/               # 微调后 BERT 模型
├── frontend/
│   ├── index.html           # 对话界面
│   ├── style.css            # 样式（含深色模式）
│   └── app.js               # 交互逻辑
├── scripts/
│   ├── crawl.py             # 校园数据爬虫
│   ├── preprocess.py        # 数据预处理
│   └── train_bert.py        # BERT 微调训练
├── run.py                   # 应用启动入口
├── requirements.txt         # Python 依赖
├── gunicorn_config.py       # Gunicorn 配置
├── nginx.conf               # Nginx 反向代理配置
└── README.md
```

---

## 环境要求

- **Python**: 3.8+
- **MySQL**: 8.0+
- **Redis**: 6.0+（可选，用于缓存）
- **操作系统**: Linux / Windows / macOS

---

## 快速开始

### 1. 克隆项目

```bash
cd py_ai_chat
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 安装 spaCy 中文模型

```bash
python -m spacy download zh_core_web_sm
```

### 4. 配置 MySQL 数据库

```sql
CREATE DATABASE IF NOT EXISTS py_ai_chat CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

修改 `app/config.py` 中的数据库连接信息，或通过环境变量配置：

```bash
export MYSQL_HOST=127.0.0.1
export MYSQL_PORT=3306
export MYSQL_USER=root
export MYSQL_PASSWORD=your_password
export MYSQL_DATABASE=py_ai_chat
```

### 5. 启动开发服务器

```bash
python run.py
```

浏览器访问：**http://localhost:5000**

---

## 数据准备

### 生成演示数据

```bash
python scripts/crawl.py --demo
```

这将生成 `data/raw/demo_qa_pairs.json`，包含 30+ 条校园问答样例。

### 数据预处理

```bash
python scripts/preprocess.py
```

处理流程：清洗 → 分词 → 实体识别 → JSON → TFRecord(JSONL)

输出：
- `data/processed/processed_data.json`
- `data/processed/train.jsonl`

---

## 模型训练

### 完整训练（MLM + 多任务微调）

```bash
python scripts/train_bert.py --mode full --epochs 5 --batch_size 16
```

### 仅领域自适应预训练

```bash
python scripts/train_bert.py --mode mlm --epochs 2
```

### 仅多任务微调

```bash
python scripts/train_bert.py --mode finetune --epochs 5
```

### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode` | `full` | `mlm`/`finetune`/`full`/`augment` |
| `--model_name` | `bert-base-chinese` | 预训练模型 |
| `--epochs` | `5` | 训练轮数 |
| `--batch_size` | `16` | 批次大小 |
| `--max_len` | `128` | 最大序列长度 |
| `--lr` | `3e-5` | 学习率 |
| `--dropout` | `0.2` | Dropout 比例 |

模型保存路径：`data/model/bert_finetuned/`

---

## 启动服务

### 开发环境

```bash
python run.py
```

### 生产环境（Gunicorn）

```bash
gunicorn -c gunicorn_config.py run:app
```

### Nginx 反向代理

```bash
# 复制配置
sudo cp nginx.conf /etc/nginx/sites-available/py_ai_chat

# 修改域名和路径
sudo vim /etc/nginx/sites-available/py_ai_chat

# 启用站点
sudo ln -s /etc/nginx/sites-available/py_ai_chat /etc/nginx/sites-enabled/

# 测试并重启
sudo nginx -t
sudo systemctl restart nginx
```

---

## API 接口

### POST /api/chat — 对话接口

**请求**:
```json
{
    "question": "计算机学院有哪些课程？",
    "session_id": "user-session-123"
}
```

**响应**:
```json
{
    "answer": "计算机学院开设的核心课程包括程序设计基础...",
    "intent": "课程查询",
    "confidence": 0.8532,
    "session_id": "user-session-123",
    "entities": {
        "院系": ["计算机学院"],
        "课程": [],
        "教师": [],
        "政策": [],
        "地点": []
    }
}
```

### GET /api/history?session_id=xxx — 历史记录

### POST /api/feedback — 用户反馈

```json
{
    "conversation_id": 123,
    "feedback": 1
}
```

### GET /api/health — 健康检查

---

## 数据库设计

### conversations 表

| 字段 | 类型 | 说明 |
|------|------|------|
| id | BIGINT | 主键 |
| session_id | VARCHAR(64) | 会话ID |
| user_question | TEXT | 用户问题 |
| bot_answer | TEXT | AI 回答 |
| intent | VARCHAR(32) | 意图分类 |
| confidence | FLOAT | 置信度 |
| timestamp | DATETIME | 记录时间 |
| feedback | TINYINT | 0无/1点赞/2点踩 |

### knowledge_base 表

| 字段 | 类型 | 说明 |
|------|------|------|
| id | BIGINT | 主键 |
| question | VARCHAR(512) | 标准问题 |
| answer | TEXT | 标准答案 |
| intent | VARCHAR(32) | 意图 |
| frequency | INT | 命中次数 |

---

## 部署配置

### 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MYSQL_HOST` | `127.0.0.1` | MySQL 主机 |
| `MYSQL_PORT` | `3306` | MySQL 端口 |
| `MYSQL_USER` | `root` | MySQL 用户 |
| `MYSQL_PASSWORD` | `root` | MySQL 密码 |
| `MYSQL_DATABASE` | `py_ai_chat` | 数据库名 |
| `REDIS_HOST` | `127.0.0.1` | Redis 主机 |
| `REDIS_PORT` | `6379` | Redis 端口 |
| `GUNICORN_WORKERS` | `4` | Worker 数量 |
| `PORT` | `5000` | 服务端口 |
| `DEBUG` | `True` | 调试模式 |

---

## 测试

### 功能测试

```bash
# 启动服务后，使用 curl 测试
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "计算机学院有哪些课程？", "session_id": "test-001"}'
```

### 并发测试（ab）

```bash
ab -n 500 -c 50 -p post_data.json -T application/json \
  http://localhost:5000/api/chat
```

---

## 核心特性

- ✅ **BERT 多任务学习**：同时预测答案位置 + 意图分类
- ✅ **知识图谱融合**：5 类实体、8 类关系，实体嵌入与 BERT 拼接
- ✅ **多轮对话**：上下文跟踪、指代消解、反问澄清
- ✅ **降级策略**：模型置信度低时自动匹配知识库
- ✅ **安全过滤**：敏感词过滤、非校园问题拒绝
- ✅ **移动端适配**：响应式设计，支持深色模式
- ✅ **生产就绪**：Gunicorn + Nginx + Redis 缓存
