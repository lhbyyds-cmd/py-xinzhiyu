# -*- coding: utf-8 -*-
"""
Py 芯智语 - 文本清洗工具
正则去噪：去除 HTML 标签、特殊字符、多余空白、URL
"""

import re


class TextCleaner:
    """文本清洗器 - 正则去噪 + 规范化"""

    # HTML 标签
    HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
    # URL 链接
    URL_PATTERN = re.compile(
        r"https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+[/\w\-\.\?=&%#]*"
    )
    # 特殊字符（保留中文、英文、数字、常见标点）
    SPECIAL_CHAR_PATTERN = re.compile(r"[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？；：""''（）…—、《》·]")
    # 多余空白符
    WHITESPACE_PATTERN = re.compile(r"\s+")
    # 邮箱地址
    EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
    # 手机号
    PHONE_PATTERN = re.compile(r"1[3-9]\d{9}")

    @classmethod
    def clean(cls, text: str) -> str:
        """
        对原始文本进行多步清洗：
        1. 去除 HTML 标签
        2. 去除 URL 链接
        3. 信息脱敏（邮箱、手机号替换为占位符）
        4. 去除多余特殊字符
        5. 合并多余空白
        6. 去除首尾空白
        """
        if not text:
            return ""

        text = cls.HTML_TAG_PATTERN.sub("", text)
        text = cls.URL_PATTERN.sub("", text)
        text = cls.EMAIL_PATTERN.sub("[邮箱]", text)
        text = cls.PHONE_PATTERN.sub("[手机号]", text)
        text = cls.SPECIAL_CHAR_PATTERN.sub(" ", text)
        text = cls.WHITESPACE_PATTERN.sub(" ", text)
        text = text.strip()

        return text

    @classmethod
    def normalize_chinese_punctuation(cls, text: str) -> str:
        """将英文标点转为中文标点（用于问答匹配）"""
        mapping = {
            ",": "，",
            "!": "！",
            "?": "？",
            ";": "；",
            ":": "：",
            "(": "（",
            ")": "）",
        }
        for en_punct, cn_punct in mapping.items():
            text = text.replace(en_punct, cn_punct)
        return text

    @classmethod
    def remove_stopwords(cls, tokens: list) -> list:
        """去除停用词（简易版）"""
        stopwords = {
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
            "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
            "没有", "看", "好", "自己", "这", "他", "她", "它", "们", "那", "些",
            "什么", "怎么", "哪", "吗", "呢", "吧", "啊", "哦", "嗯",
            "被", "让", "把", "从", "以", "对", "向", "与", "或",
        }
        return [t for t in tokens if t not in stopwords and len(t) > 0]

    @classmethod
    def is_campus_related(cls, text: str, keywords: list) -> bool:
        """判断是否属于校园相关问题"""
        for kw in keywords:
            if kw in text:
                return True
        return False

    @classmethod
    def contains_sensitive_words(cls, text: str, sensitive_words: list) -> bool:
        """检测是否包含敏感词"""
        for word in sensitive_words:
            if word and word in text:
                return True
        return False
