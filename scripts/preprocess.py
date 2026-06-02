# -*- coding: utf-8 -*-
"""
Py 芯智语 - 数据预处理脚本
正则清洗 → spaCy 分词/词性/实体识别 → JSON → TFRecord
"""

import os
import sys
import json
import re
import logging
import argparse
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# 添加项目路径
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.utils.text_cleaner import TextCleaner
from app.utils.entity_extractor import EntityExtractor


class DataPreprocessor:
    """数据预处理器

    流程: 原始文本 → 正则清洗 → spaCy标注 → JSON → TFRecord
    """

    def __init__(self, raw_dir: str, processed_dir: str):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # 统计
        self.stats = {"total_raw": 0, "total_cleaned": 0, "with_entities": 0}

    def clean_text(self, text: str) -> str:
        """正则清洗"""
        text = TextCleaner.clean(text)
        text = TextCleaner.normalize_chinese_punctuation(text)
        return text

    def extract_labels(self, text: str) -> dict:
        """提取实体和意图标签"""
        entities = EntityExtractor.extract_entities(text)
        intent = EntityExtractor.get_intent(text, entities)
        return {
            "entities": entities,
            "intent": intent,
        }

    def process_qa_pairs(self, qa_pairs: list) -> list:
        """处理问答对数据

        Args:
            qa_pairs: [("question", "answer", "intent"), ...]

        Returns:
            处理后的数据列表
        """
        processed = []

        for item in qa_pairs:
            if isinstance(item, (list, tuple)):
                question, answer = item[0], item[1]
                intent = item[2] if len(item) > 2 else "general"
            else:
                continue

            # 清洗
            clean_q = self.clean_text(question)
            clean_a = self.clean_text(answer)

            # 实体和意图
            labels_q = self.extract_labels(clean_q)

            record = {
                "question": clean_q,
                "answer": clean_a,
                "intent": labels_q["intent"] or intent,
                "entities": labels_q["entities"],
            }

            processed.append(record)

            if any(labels_q["entities"].values()):
                self.stats["with_entities"] += 1

        self.stats["total_raw"] += len(qa_pairs)
        self.stats["total_cleaned"] += len(processed)

        return processed

    def process_documents(self, documents: list) -> list:
        """处理文档（长文本分段）"""
        processed = []

        for doc in documents:
            if isinstance(doc, str):
                text = doc
            elif isinstance(doc, dict):
                text = doc.get("content", doc.get("text", ""))
            else:
                continue

            # 按句号分句
            sentences = re.split(r"[。！？\n]", text)
            for sent in sentences:
                sent = sent.strip()
                if len(sent) < 10:
                    continue

                clean_sent = self.clean_text(sent)
                labels = self.extract_labels(clean_sent)

                processed.append({
                    "text": clean_sent,
                    "intent": labels["intent"],
                    "entities": labels["entities"],
                })

        self.stats["total_raw"] += len(documents)
        self.stats["total_cleaned"] += len(processed)

        return processed

    def convert_to_tfrecord(self, processed_data: list, output_name: str = "train"):
        """转换为 TFRecord 格式（简化版：JSON Lines）

        实际 TFRecord 需 tensorflow 支持，这里使用 JSON Lines 作为等效格式
        """
        output_path = self.processed_dir / f"{output_name}.jsonl"

        with open(output_path, "w", encoding="utf-8") as f:
            for record in processed_data:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        logger.info(f"[Preprocess] TFRecord(JSONL) 保存: {output_path}")
        return str(output_path)

    def save_json(self, processed_data: list, filename: str = "processed_data.json"):
        """保存处理后的 JSON"""
        output_path = self.processed_dir / filename
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(processed_data, f, ensure_ascii=False, indent=2)

        logger.info(f"[Preprocess] JSON 保存: {output_path}")
        return str(output_path)

    def run(self, input_file: str = None):
        """执行完整预处理流程"""
        if input_file:
            # 从指定文件加载
            input_path = Path(input_file)
        else:
            # 默认加载 raw 目录中的 demo_qa_pairs.json
            input_path = self.raw_dir / "demo_qa_pairs.json"

        if not input_path.exists():
            logger.error(f"[Preprocess] 输入文件不存在: {input_path}")
            logger.info("请先运行: python scripts/crawl.py --demo")
            return

        logger.info(f"[Preprocess] 加载数据: {input_path}")

        with open(input_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # 处理
        processed = self.process_qa_pairs(raw_data)

        # 保存
        self.save_json(processed)
        self.convert_to_tfrecord(processed, "train")

        # 打印统计
        logger.info("=" * 50)
        logger.info("预处理完成! 统计信息:")
        logger.info(f"  原始数据:   {self.stats['total_raw']} 条")
        logger.info(f"  清洗后:     {self.stats['total_cleaned']} 条")
        logger.info(f"  含实体:     {self.stats['with_entities']} 条")
        logger.info("=" * 50)


def main():
    parser = argparse.ArgumentParser(description="Py 芯智语 - 数据预处理")
    parser.add_argument("--input", type=str, default=None, help="输入文件路径")
    parser.add_argument("--raw-dir", type=str, default=None, help="原始数据目录")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录")

    args = parser.parse_args()

    raw_dir = args.raw_dir or str(BASE_DIR / "data" / "raw")
    processed_dir = args.output_dir or str(BASE_DIR / "data" / "processed")

    preprocessor = DataPreprocessor(raw_dir, processed_dir)
    preprocessor.run(input_file=args.input)


if __name__ == "__main__":
    main()
