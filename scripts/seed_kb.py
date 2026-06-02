# -*- coding: utf-8 -*-
"""导入演示数据到 MySQL knowledge_base 表"""
import json, sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.database.db_manager import db_manager
from app.config import config

class FakeApp:
    config = {k: getattr(config, k) for k in dir(config) if k.isupper()}

db_manager.init_app(FakeApp())
db_manager.create_tables()
print("[OK] 数据库表已就绪")

data_file = BASE_DIR / "data" / "raw" / "demo_qa_pairs.json"
with open(data_file, "r", encoding="utf-8") as f:
    qa_pairs = json.load(f)

records = [(q, a, intent) for q, a, intent in qa_pairs]
db_manager.batch_insert_knowledge(records)
print(f"[OK] 已导入 {len(records)} 条知识库数据")

all_data = db_manager.get_all_knowledge()
print(f"[OK] 知识库共 {len(all_data)} 条记录")
