# -*- coding: utf-8 -*-
"""
Py 芯智语 - BERT 微调训练脚本

微调三策略:
1. 领域自适应预训练（MLM）：校园文本 50 万字, 2 epoch
2. 知识图谱融合：实体嵌入拼接文本表示
3. 多任务学习：同时预测答案位置 + 意图分类

参数: batch=16, lr=3e-5, max_len=128, epoch=5, AdamW, dropout=0.2
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    BertTokenizer,
    BertForMaskedLM,
    get_linear_schedule_with_warmup,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# 添加项目路径
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.models.bert_model import CampusBertQA
from app.config import config


# ==================== 数据集 ====================

class CampusQADataset(Dataset):
    """校园问答数据集

    每条数据: (question, answer, intent)
    输入格式: [CLS] question [SEP]
    标签: answer 的起止位置 + intent 类别
    """

    INTENT_LABELS = [
        "general", "招生咨询", "课程查询", "校园生活",
        "奖助学金", "学籍管理", "政策咨询",
    ]

    def __init__(
        self,
        data_path: str,
        tokenizer: BertTokenizer,
        max_len: int = 128,
    ):
        self.tokenizer = tokenizer
        self.max_len = max_len

        # 加载数据
        with open(data_path, "r", encoding="utf-8") as f:
            if data_path.endswith(".jsonl"):
                self.data = [json.loads(line) for line in f]
            else:
                self.data = json.load(f)

        self.intent2id = {label: i for i, label in enumerate(self.INTENT_LABELS)}
        logger.info(f"[Dataset] 加载 {len(self.data)} 条数据")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        question = item.get("question", item.get("text", ""))
        answer = item.get("answer", "")
        intent_str = item.get("intent", "general")

        # Tokenize 问题
        encoding = self.tokenizer(
            question,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # 查找 answer 在 question 中的起止位置
        if answer and answer in question:
            # Tokenize 完整文本去找 answer tokens
            full_encoding = self.tokenizer(
                question,
                max_length=self.max_len,
                truncation=True,
                return_offsets_mapping=True,
            )
            offsets = full_encoding["offset_mapping"]

            # 找到 answer 的字符起止
            char_start = question.index(answer)
            char_end = char_start + len(answer)

            # 找到对应的 token 位置
            token_start = 0
            token_end = 0
            for i, (offset_start, offset_end) in enumerate(offsets):
                if offset_start <= char_start < offset_end:
                    token_start = i
                if offset_start < char_end <= offset_end:
                    token_end = i
                    break
        else:
            token_start = 0
            token_end = 0

        # Intent 标签
        intent_id = self.intent2id.get(intent_str, 0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "start_positions": torch.tensor(min(token_start, self.max_len - 1), dtype=torch.long),
            "end_positions": torch.tensor(min(token_end, self.max_len - 1), dtype=torch.long),
            "intent_labels": torch.tensor(intent_id, dtype=torch.long),
        }


# ==================== 策略1: 领域自适应预训练 (MLM) ====================

def domain_pretraining(
    model_name: str = "bert-base-chinese",
    corpus_path: str = None,
    output_dir: str = None,
    epochs: int = 2,
    batch_size: int = 8,
    max_len: int = 128,
    lr: float = 3e-5,
):
    """
    领域自适应预训练：在校园文本上进行 Masked Language Model 训练

    目标: 让 BERT 适应校园领域词汇和表达
    """
    logger.info("=" * 50)
    logger.info("策略1: 领域自适应预训练 (MLM)")
    logger.info("=" * 50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"设备: {device}")

    # 加载模型和 tokenizer
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForMaskedLM.from_pretrained(model_name)
    model.to(device)

    # 加载校园文本语料
    if corpus_path and os.path.exists(corpus_path):
        with open(corpus_path, "r", encoding="utf-8") as f:
            if corpus_path.endswith(".jsonl"):
                corpus = [json.loads(line) for line in f]
            else:
                corpus = json.load(f)

        texts = []
        for item in corpus:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                texts.append(item.get("text", item.get("question", "")))
    else:
        # Fallback: 使用演示数据
        demo_path = BASE_DIR / "data" / "raw" / "demo_qa_pairs.json"
        if demo_path.exists():
            with open(demo_path, "r", encoding="utf-8") as f:
                qa_pairs = json.load(f)
            texts = [f"{q} {a}" for q, a, _ in qa_pairs]
        else:
            logger.error("[MLM] 未找到训练语料")
            return

    logger.info(f"[MLM] 语料总量: {len(texts)} 文本片段")

    # 数据加载器
    class MLMDataset(Dataset):
        def __init__(self, texts, tokenizer, max_len):
            self.encodings = []
            for text in texts:
                enc = tokenizer(
                    text, max_length=max_len, truncation=True,
                    padding="max_length", return_tensors="pt",
                )
                self.encodings.append(enc)

        def __len__(self):
            return len(self.encodings)

        def __getitem__(self, idx):
            enc = self.encodings[idx]
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
            }

    dataset = MLMDataset(texts, tokenizer, max_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 训练
    optimizer = AdamW(model.parameters(), lr=lr)
    model.train()

    global_step = 0
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,  # MLM: 使用 input_ids 作为 labels
            )

            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            global_step += 1

            if global_step % 50 == 0:
                logger.info(
                    f"[MLM] Epoch {epoch+1}/{epochs}, "
                    f"Step {global_step}, Loss: {loss.item():.4f}"
                )

        avg_loss = total_loss / len(dataloader)
        logger.info(f"[MLM] Epoch {epoch+1} 完成, 平均 Loss: {avg_loss:.4f}")

    # 保存
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"[MLM] 模型已保存到: {output_dir}")

    return model, tokenizer


# ==================== 策略2 & 3: 多任务微调 + 知识图谱融合 ====================

def multitask_finetuning(
    model_name: str = "bert-base-chinese",
    data_path: str = None,
    output_dir: str = None,
    epochs: int = 5,
    batch_size: int = 16,
    max_len: int = 128,
    lr: float = 3e-5,
    dropout: float = 0.2,
    warmup_ratio: float = 0.1,
):
    """
    多任务学习微调:
    - 任务1: 答案位置预测 (start/end logits)
    - 任务2: 意图分类

    策略2: 知识图谱融合 - 实体嵌入拼接 (在推理阶段应用)
    策略3: 多任务学习 - 同时预测答案位置 + 意图分类
    """
    logger.info("=" * 50)
    logger.info("策略2 & 3: 多任务微调 + 知识图谱融合")
    logger.info("=" * 50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"设备: {device}")

    # 加载 tokenizer
    tokenizer = BertTokenizer.from_pretrained(model_name)

    # 加载数据
    if not data_path:
        data_path = BASE_DIR / "data" / "processed" / "processed_data.json"

    dataset = CampusQADataset(
        data_path=str(data_path),
        tokenizer=tokenizer,
        max_len=max_len,
    )

    # 划分训练集和验证集 (90/10)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    logger.info(f"训练集: {train_size}, 验证集: {val_size}")

    # 初始化模型
    model = CampusBertQA(
        model_name=model_name,
        num_intents=len(CampusQADataset.INTENT_LABELS),
        dropout=dropout,
    )
    model.to(device)

    # 优化器
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # 学习率调度
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # 训练循环
    best_val_loss = float("inf")

    for epoch in range(epochs):
        # 训练
        model.train()
        train_loss = 0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            start_positions = batch["start_positions"].to(device)
            end_positions = batch["end_positions"].to(device)
            intent_labels = batch["intent_labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                start_positions=start_positions,
                end_positions=end_positions,
                intent_labels=intent_labels,
            )

            loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            train_loss += loss.item()

            if step % 20 == 0:
                logger.info(
                    f"[Train] Epoch {epoch+1}/{epochs}, "
                    f"Step {step}/{len(train_loader)}, "
                    f"Loss: {loss.item():.4f}, "
                    f"LR: {scheduler.get_last_lr()[0]:.2e}"
                )

        avg_train_loss = train_loss / len(train_loader)

        # 验证
        model.eval()
        val_loss = 0
        val_correct_intents = 0
        val_total = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                start_positions = batch["start_positions"].to(device)
                end_positions = batch["end_positions"].to(device)
                intent_labels = batch["intent_labels"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    start_positions=start_positions,
                    end_positions=end_positions,
                    intent_labels=intent_labels,
                )

                val_loss += outputs["loss"].item()

                # 意图准确率
                intent_preds = torch.argmax(outputs["intent_logits"], dim=-1)
                val_correct_intents += (intent_preds == intent_labels).sum().item()
                val_total += intent_labels.size(0)

        avg_val_loss = val_loss / len(val_loader)
        intent_acc = val_correct_intents / val_total if val_total > 0 else 0

        logger.info(
            f"[Epoch {epoch+1}/{epochs}] "
            f"Train Loss: {avg_train_loss:.4f}, "
            f"Val Loss: {avg_val_loss:.4f}, "
            f"Intent Acc: {intent_acc:.4f}"
        )

        # 保存最佳模型
        if avg_val_loss < best_val_loss and output_dir:
            best_val_loss = avg_val_loss
            os.makedirs(output_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
            logger.info(f"[Save] 最佳模型已保存 (Val Loss: {best_val_loss:.4f})")

    # 最终保存 tokenizer
    if output_dir:
        tokenizer.save_pretrained(output_dir)
        logger.info(f"[Save] Tokenizer 已保存到: {output_dir}")

    return model


# ==================== 数据增强 ====================

def augment_data(data_path: str, output_path: str, multiplier: int = 3):
    """
    数据增强：通过同义词替换、回译等方式扩展数据集

    当前实现：简单复述增强
    - 添加常见校园问答变体
    """
    logger.info(f"[Augment] 数据增强 → {multiplier}x")

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    augmented = list(data)

    # 简单增强：添加常见变体前缀
    prefixes = ["请问", "我想问一下", "麻烦问下", "能不能告诉我", "想了解一下"]
    for item in data:
        for prefix in prefixes[:multiplier]:
            new_item = dict(item)
            new_item["question"] = prefix + item.get("question", "")
            augmented.append(new_item)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(augmented, f, ensure_ascii=False, indent=2)

    logger.info(f"[Augment] {len(data)} → {len(augmented)} 条")
    return output_path


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="Py 芯智语 - BERT 微调训练")

    parser.add_argument("--mode", type=str, default="full",
                        choices=["mlm", "finetune", "full", "augment"],
                        help="训练模式: mlm=领域预训练, finetune=多任务微调, full=全部, augment=数据增强")

    parser.add_argument("--model_name", type=str, default="bert-base-chinese",
                        help="预训练模型名称")
    parser.add_argument("--data_path", type=str, default=None,
                        help="训练数据路径")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="模型输出目录")
    parser.add_argument("--epochs", type=int, default=5,
                        help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="批次大小")
    parser.add_argument("--max_len", type=int, default=128,
                        help="最大序列长度")
    parser.add_argument("--lr", type=float, default=3e-5,
                        help="学习率")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="Dropout 比例")

    args = parser.parse_args()

    # 默认路径
    output_dir = args.output_dir or str(BASE_DIR / "data" / "model" / "bert_finetuned")
    data_path = args.data_path or str(BASE_DIR / "data" / "processed" / "processed_data.json")

    if args.mode == "augment":
        augment_data(data_path, data_path)

    elif args.mode == "mlm":
        domain_pretraining(
            model_name=args.model_name,
            corpus_path=data_path,
            output_dir=output_dir,
            epochs=min(args.epochs, 2),
            batch_size=args.batch_size // 2,
            max_len=args.max_len,
            lr=args.lr,
        )

    elif args.mode == "finetune":
        # 检查数据是否存在
        if not os.path.exists(data_path):
            logger.error(f"数据文件不存在: {data_path}")
            logger.info("请先运行: python scripts/preprocess.py")
            return

        multitask_finetuning(
            model_name=args.model_name,
            data_path=data_path,
            output_dir=output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_len=args.max_len,
            lr=args.lr,
            dropout=args.dropout,
        )

    elif args.mode == "full":
        # 检查数据
        if not os.path.exists(data_path):
            logger.error(f"数据文件不存在: {data_path}")
            logger.info("请先运行: python scripts/crawl.py --demo")
            logger.info("然后运行: python scripts/preprocess.py")
            return

        # 策略1: MLM 预训练
        logger.info("\n" + "=" * 60)
        logger.info("阶段 1/2: 领域自适应预训练 (MLM)")
        logger.info("=" * 60)
        mlm_output = os.path.join(output_dir, "mlm_checkpoint")
        domain_pretraining(
            model_name=args.model_name,
            corpus_path=data_path,
            output_dir=mlm_output,
            epochs=2,
            batch_size=8,
            max_len=args.max_len,
            lr=args.lr,
        )

        # 策略2 & 3: 多任务微调
        logger.info("\n" + "=" * 60)
        logger.info("阶段 2/2: 多任务微调 + 知识图谱融合")
        logger.info("=" * 60)

        # 如果有 MLM 输出，使用它作为起点
        finetune_model = mlm_output if os.path.exists(mlm_output) else args.model_name

        multitask_finetuning(
            model_name=finetune_model,
            data_path=data_path,
            output_dir=output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_len=args.max_len,
            lr=args.lr,
            dropout=args.dropout,
        )

    logger.info("\n✅ 训练完成!")
    logger.info(f"模型保存路径: {output_dir}")
    logger.info("现在可以启动服务: python run.py")


if __name__ == "__main__":
    main()
