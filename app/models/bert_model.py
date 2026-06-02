# -*- coding: utf-8 -*-
"""
Py 芯智语 - BERT 模型加载与推理模块
包含：模型加载、问答推理、置信度计算、意图分类
"""

import os
import logging
import numpy as np

import torch
import torch.nn as nn
from transformers import (
    BertTokenizer,
    BertModel,
    BertConfig,
)

logger = logging.getLogger(__name__)


class CampusBertQA(nn.Module):
    """校园问答 BERT 模型

    结构：
    - BERT-base-chinese 作为编码器
    - 答案位置预测头（span start/end）
    - 意图分类头（multi-class）
    """

    def __init__(
        self,
        model_name: str = "bert-base-chinese",
        num_intents: int = 7,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.hidden_size = self.bert.config.hidden_size  # 768

        # Dropout 层
        self.dropout = nn.Dropout(dropout)

        # 答案位置预测头 — 预测答案的起始和结束位置
        self.qa_start = nn.Linear(self.hidden_size, 1)
        self.qa_end = nn.Linear(self.hidden_size, 1)

        # 意图分类头
        self.intent_classifier = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size // 2, num_intents),
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
        start_positions=None,
        end_positions=None,
        intent_labels=None,
    ):
        """前向传播

        Returns:
            dict: {
                "start_logits": (batch, seq_len),
                "end_logits": (batch, seq_len),
                "intent_logits": (batch, num_intents),
                "loss": total_loss (if labels provided),
            }
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        # sequence_output: (batch, seq_len, hidden_size)
        # pooled_output: (batch, hidden_size) — [CLS] token
        sequence_output = outputs.last_hidden_state
        pooled_output = outputs.pooler_output

        pooled_output = self.dropout(pooled_output)

        # 答案位置预测
        start_logits = self.qa_start(sequence_output).squeeze(-1)  # (batch, seq_len)
        end_logits = self.qa_end(sequence_output).squeeze(-1)      # (batch, seq_len)

        # 意图分类
        intent_logits = self.intent_classifier(pooled_output)      # (batch, num_intents)

        result = {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "intent_logits": intent_logits,
        }

        # 如果有标签，计算多任务损失
        if start_positions is not None and end_positions is not None:
            loss_fct = nn.CrossEntropyLoss()
            start_loss = loss_fct(start_logits, start_positions)
            end_loss = loss_fct(end_logits, end_positions)
            qa_loss = (start_loss + end_loss) / 2

            if intent_labels is not None:
                intent_loss = loss_fct(intent_logits, intent_labels)
                result["loss"] = qa_loss + 0.5 * intent_loss
            else:
                result["loss"] = qa_loss

        return result


class CampusBertInference:
    """BERT 推理器 — 封装模型加载与推理逻辑"""

    # 意图标签映射
    INTENT_LABELS = [
        "general",
        "招生咨询",
        "课程查询",
        "校园生活",
        "奖助学金",
        "学籍管理",
        "政策咨询",
    ]

    def __init__(
        self,
        model_path: str = None,
        model_name: str = "bert-base-chinese",
        max_len: int = 128,
        device: str = None,
        confidence_threshold: float = 0.65,
    ):
        self.model_name = model_name
        self.max_len = max_len
        self.confidence_threshold = confidence_threshold

        # 设备选择
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"[Model] 使用设备: {self.device}")

        # 加载 tokenizer
        try:
            self.tokenizer = BertTokenizer.from_pretrained(model_name)
        except Exception:
            logger.warning(f"[Model] 无法加载 {model_name}，尝试从本地加载...")
            self.tokenizer = BertTokenizer.from_pretrained(
                model_path or model_name, local_files_only=True
            )

        # 初始化模型
        self.model = CampusBertQA(
            model_name=model_name,
            num_intents=len(self.INTENT_LABELS),
            dropout=0.2,
        )

        # 尝试加载微调权重
        if model_path and os.path.exists(model_path):
            self._load_weights(model_path)
        else:
            logger.warning(
                "[Model] 未找到微调权重，将使用预训练 BERT 权重。"
                "请运行 scripts/train_bert.py 进行微调。"
            )

        self.model.to(self.device)
        self.model.eval()

        # 知识图谱实体嵌入（延迟初始化）
        self.kg_embeddings = None

    def _load_weights(self, model_path: str):
        """加载微调后的模型权重"""
        weight_file = os.path.join(model_path, "pytorch_model.bin")
        if os.path.exists(weight_file):
            try:
                state_dict = torch.load(weight_file, map_location=self.device)
                self.model.load_state_dict(state_dict, strict=False)
                logger.info(f"[Model] 权重加载成功: {weight_file}")
            except Exception as e:
                logger.error(f"[Model] 权重加载失败: {e}")

    def predict(
        self,
        question: str,
        context: str = "",
        entities: dict = None,
    ) -> dict:
        """对单个问题进行推理

        Args:
            question: 用户问题
            context: 对话上下文（多轮拼接）
            entities: 知识图谱实体

        Returns:
            dict: {
                "answer": str,
                "intent": str,
                "confidence": float,
                "start": int,
                "end": int,
            }
        """
        # 构造输入
        if context:
            input_text = f"[CLS] {context} [SEP] {question} [SEP]"
        else:
            input_text = question

        encoding = self.tokenizer(
            input_text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        start_logits = outputs["start_logits"][0].cpu().numpy()
        end_logits = outputs["end_logits"][0].cpu().numpy()
        intent_logits = outputs["intent_logits"][0].cpu().numpy()

        # 意图分类
        intent_idx = np.argmax(intent_logits)
        intent_confidence = float(np.exp(intent_logits[intent_idx]) /
                                   np.sum(np.exp(intent_logits)))
        intent = self.INTENT_LABELS[intent_idx]

        # 答案跨度提取
        answer, start, end, span_confidence = self._extract_answer(
            input_ids[0].cpu().numpy(),
            start_logits,
            end_logits,
        )

        # 综合置信度
        confidence = 0.4 * span_confidence + 0.3 * intent_confidence + 0.3

        return {
            "answer": answer,
            "intent": intent,
            "confidence": round(min(confidence, 1.0), 4),
            "start": int(start),
            "end": int(end),
        }

    def _extract_answer(
        self,
        input_ids: np.ndarray,
        start_logits: np.ndarray,
        end_logits: np.ndarray,
    ) -> tuple:
        """从 logits 中提取答案文本

        Returns:
            (answer_text, start_pos, end_pos, confidence)
        """
        # 获取最佳的 start-end 组合
        start_idx = np.argmax(start_logits)
        end_idx = np.argmax(end_logits)

        # 验证有效性
        if start_idx > end_idx or end_idx >= len(input_ids):
            # Fallback：使用次优组合
            candidates = []
            for s in range(min(5, len(start_logits))):
                for e in range(s, min(s + 30, len(end_logits))):
                    score = start_logits[s] + end_logits[e]
                    candidates.append((s, e, score))
            candidates.sort(key=lambda x: x[2], reverse=True)

            if candidates:
                start_idx, end_idx, _ = candidates[0]
            else:
                return ("", 0, 0, 0.0)

        # 计算 softmax 置信度
        start_probs = np.exp(start_logits) / np.sum(np.exp(start_logits))
        end_probs = np.exp(end_logits) / np.sum(np.exp(end_logits))
        confidence = float(start_probs[start_idx] * end_probs[end_idx])

        # 解码答案
        answer_ids = input_ids[start_idx : end_idx + 1]
        answer_tokens = self.tokenizer.convert_ids_to_tokens(answer_ids.tolist())
        answer_text = self.tokenizer.convert_tokens_to_string(answer_tokens)

        # 清理答案
        answer_text = answer_text.replace("[UNK]", "").replace("##", "").strip()

        return (answer_text, start_idx, end_idx, confidence)

    def set_kg_embeddings(self, embeddings: dict):
        """设置知识图谱实体嵌入"""
        self.kg_embeddings = embeddings
        logger.info(f"[Model] 知识图谱嵌入已加载，实体数: {len(embeddings)}")

    def fuse_kg_embedding(self, text_embedding: np.ndarray, entities: dict) -> np.ndarray:
        """知识图谱融合：实体嵌入拼接文本表示

        策略：
        1. 从知识图谱中查找问题中实体的嵌入向量
        2. 对实体嵌入取平均
        3. 拼接（或加权求和）到文本表示上
        """
        if not self.kg_embeddings or not entities:
            return text_embedding

        entity_embeds = []
        for entity_type, entity_list in entities.items():
            for entity_text in entity_list:
                if entity_text in self.kg_embeddings:
                    entity_embeds.append(self.kg_embeddings[entity_text])

        if not entity_embeds:
            return text_embedding

        # 取实体嵌入的均值
        avg_entity_embed = np.mean(entity_embeds, axis=0)

        # 拼接：文本表示 + 实体表示
        fused = np.concatenate([text_embedding, avg_entity_embed])
        return fused


# 全局推理器单例
inference_engine = None


def get_inference_engine(
    model_path: str = None,
    model_name: str = "bert-base-chinese",
    confidence_threshold: float = 0.65,
) -> CampusBertInference:
    """获取或创建全局推理器单例"""
    global inference_engine
    if inference_engine is None:
        inference_engine = CampusBertInference(
            model_path=model_path,
            model_name=model_name,
            confidence_threshold=confidence_threshold,
        )
    return inference_engine
