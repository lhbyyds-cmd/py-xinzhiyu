# -*- coding: utf-8 -*-
"""
Py 芯智语 - 分词与词性标注工具
基于 spaCy 中文模型（zh_core_web_sm）
"""

import spacy
import logging

logger = logging.getLogger(__name__)


class ChineseTokenizer:
    """中文分词器 - 基于 spaCy"""

    _nlp = None

    @classmethod
    def get_nlp(cls):
        """懒加载 spaCy 中文模型"""
        if cls._nlp is None:
            try:
                cls._nlp = spacy.load("zh_core_web_sm")
                logger.info("[Tokenizer] spaCy 中文模型加载成功")
            except OSError:
                logger.error(
                    "[Tokenizer] 未找到 zh_core_web_sm 模型，"
                    "请运行: python -m spacy download zh_core_web_sm"
                )
                # 使用空白模型作为 fallback
                cls._nlp = spacy.blank("zh")
        return cls._nlp

    @classmethod
    def segment(cls, text: str) -> list:
        """分词：返回词语列表"""
        nlp = cls.get_nlp()
        doc = nlp(text)
        return [token.text for token in doc]

    @classmethod
    def segment_with_pos(cls, text: str) -> list:
        """分词 + 词性标注：返回 [(词语, 词性), ...]"""
        nlp = cls.get_nlp()
        doc = nlp(text)
        return [(token.text, token.pos_) for token in doc]

    @classmethod
    def extract_keywords(cls, text: str, top_k: int = 10) -> list:
        """提取关键词（名词、专有名词为主）"""
        nlp = cls.get_nlp()
        doc = nlp(text)
        keywords = [
            token.text
            for token in doc
            if token.pos_ in ("NOUN", "PROPN", "VERB")
            and len(token.text) > 1
            and not token.is_stop
        ]
        # 去重保持顺序
        seen = set()
        result = []
        for kw in keywords:
            if kw not in seen:
                seen.add(kw)
                result.append(kw)
        return result[:top_k]
