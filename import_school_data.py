# -*- coding: utf-8 -*-
"""
Py 芯智语 — 自定义学校数据导入工具

用法:
    # 导入新数据（保留原有数据）
    python import_school_data.py

    # 导入并清空旧数据
    python import_school_data.py --clear

    # 指定数据文件
    python import_school_data.py --file data/raw/my_school_data.json

数据文件格式（JSON 数组）:
    [["问题1", "答案1", "意图分类"], ["问题2", "答案2", "意图分类"], ...]
"""
import json
import sys
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from app.database.db_manager import db_manager
from app.config import config


class FakeApp:
    config = {k: getattr(config, k) for k in dir(config) if k.isupper()}


def import_data(filepath: str, clear_old: bool = False):
    """核心导入逻辑"""

    # 1. 连接数据库
    db_manager.init_app(FakeApp())
    db_manager.create_tables()

    # 2. 清理旧数据（可选）
    if clear_old:
        with db_manager.get_cursor() as cursor:
            cursor.execute("DELETE FROM knowledge_base")
        print("[OK] 已清空旧知识库数据")

    # 3. 读取数据文件
    data_path = Path(filepath)
    if not data_path.is_absolute():
        data_path = BASE_DIR / data_path

    if not data_path.exists():
        print(f"[ERROR] 文件不存在: {data_path}")
        print("提示: 请先编辑 data/raw/my_school_data.json 填入你的学校数据")
        return

    with open(data_path, "r", encoding="utf-8") as f:
        qa_pairs = json.load(f)

    if not qa_pairs:
        print("[ERROR] 数据文件为空，请先填入数据")
        return

    # 4. 校验数据格式
    valid_records = []
    skipped = 0
    for item in qa_pairs:
        if isinstance(item, list) and len(item) >= 2:
            question = str(item[0]).strip()
            answer = str(item[1]).strip()
            intent = str(item[2]).strip() if len(item) >= 3 else "general"
            if question and answer:
                valid_records.append((question, answer, intent))
            else:
                skipped += 1
        else:
            skipped += 1

    if not valid_records:
        print("[ERROR] 没有有效的数据条目")
        return

    # 5. 批量导入
    db_manager.batch_insert_knowledge(valid_records)
    print(f"[OK] 成功导入 {len(valid_records)} 条数据" + (f"（跳过 {skipped} 条）" if skipped else ""))

    # 6. 按意图统计
    intent_count = {}
    for _, _, intent in valid_records:
        intent_count[intent] = intent_count.get(intent, 0) + 1

    print("\n📊 导入统计:")
    for intent, count in sorted(intent_count.items(), key=lambda x: -x[1]):
        print(f"   {intent}: {count} 条")

    # 7. 确认总数
    all_data = db_manager.get_all_knowledge()
    print(f"\n✅ 知识库总计: {len(all_data)} 条记录")


def main():
    clear_old = "--clear" in sys.argv
    filepath = "data/raw/my_school_data.json"

    # 解析 --file 参数
    for i, arg in enumerate(sys.argv):
        if arg == "--file" and i + 1 < len(sys.argv):
            filepath = sys.argv[i + 1]

    print("=" * 50)
    print("  🐍 Py 芯智语 — 学校数据导入工具")
    print("=" * 50)
    print(f"  数据文件: {filepath}")
    print(f"  清空旧数据: {'是' if clear_old else '否'}")
    print("=" * 50)

    import_data(filepath, clear_old)


if __name__ == "__main__":
    main()
