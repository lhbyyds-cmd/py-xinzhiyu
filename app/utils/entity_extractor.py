# -*- coding: utf-8 -*-
"""
Py 芯智语 - 实体识别模块
基于 spaCy NER + 校园词典匹配
"""

import re
import logging

logger = logging.getLogger(__name__)


class EntityExtractor:
    """校园领域实体识别器

    支持 5 类实体：院系、课程、教师、政策、地点
    方法：规则匹配 + 词典匹配 + spaCy NER 融合
    """

    # ==================== 校园实体词典 ====================
    # 注：以下为示例词典，实际需根据校园数据扩展

    DEPARTMENT_DICT = {
        "计算机学院", "计算机科学与技术学院", "电子信息工程学院",
        "外国语学院", "数学与统计学院", "物理学院", "化学学院",
        "经济管理学院", "法学院", "文学院", "教育学院",
        "马克思主义学院", "体育学院", "艺术学院", "医学院",
        "机械工程学院", "自动化学院", "土木工程学院",
    }

    COURSE_DICT = {
        "高等数学", "线性代数", "概率论", "大学物理", "大学英语",
        "程序设计", "数据结构", "操作系统", "计算机网络",
        "数据库原理", "软件工程", "人工智能", "机器学习",
        "自然语言处理", "计算机视觉",
    }

    TEACHER_DICT = {
        "张老师", "李老师", "王老师", "刘老师", "陈老师",
        "辅导员", "班主任", "导师", "教授", "副教授",
    }

    POLICY_DICT = {
        "招生简章", "招生政策", "奖学金", "助学金", "学籍管理规定",
        "转专业", "休学", "复学", "退学", "毕业要求",
        "学位授予", "选课制度", "考试纪律", "宿舍管理规定",
        "学费标准", "报到流程", "入学须知",
    }

    LOCATION_DICT = {
        "教学楼", "图书馆", "食堂", "宿舍楼", "行政楼",
        "体育馆", "操场", "实验室", "报告厅", "校医院",
        "东校区", "西校区", "南校区", "北校区", "主校区",
    }

    # 实体到类型的映射
    ENTITY_TYPE_MAP = {}
    for dept in DEPARTMENT_DICT:
        ENTITY_TYPE_MAP[dept] = "院系"
    for course in COURSE_DICT:
        ENTITY_TYPE_MAP[course] = "课程"
    for teacher in TEACHER_DICT:
        ENTITY_TYPE_MAP[teacher] = "教师"
    for policy in POLICY_DICT:
        ENTITY_TYPE_MAP[policy] = "政策"
    for loc in LOCATION_DICT:
        ENTITY_TYPE_MAP[loc] = "地点"

    @classmethod
    def extract_entities(cls, text: str) -> dict:
        """
        从文本中提取校园实体

        Returns:
            dict: {
                "院系": ["计算机学院", ...],
                "课程": ["高等数学", ...],
                "教师": ["张老师", ...],
                "政策": ["奖学金", ...],
                "地点": ["图书馆", ...]
            }
        """
        result = {
            "院系": [],
            "课程": [],
            "教师": [],
            "政策": [],
            "地点": [],
        }

        # 1. 按长度降序匹配（优先长词匹配）
        sorted_entities = sorted(
            cls.ENTITY_TYPE_MAP.items(),
            key=lambda x: len(x[0]),
            reverse=True,
        )

        # 记录已匹配的位置，避免重复
        matched_positions = set()

        for entity_text, entity_type in sorted_entities:
            for match in re.finditer(re.escape(entity_text), text):
                start, end = match.start(), match.end()
                # 检查是否已被更长词覆盖
                if not any(
                    start <= pos <= end - 1 for pos in matched_positions
                ):
                    result[entity_type].append(entity_text)
                    matched_positions.update(range(start, end))

        return result

    @classmethod
    def extract_entities_flat(cls, text: str) -> list:
        """提取实体并以扁平列表返回"""
        entities = cls.extract_entities(text)
        flat_list = []
        for entity_type, items in entities.items():
            for item in items:
                flat_list.append({
                    "text": item,
                    "type": entity_type,
                })
        return flat_list

    @classmethod
    def get_intent(cls, text: str, entities: dict) -> str:
        """
        基于文本和实体推断用户意图

        Returns:
            str: 意图类别，如 "招生咨询"、"课程查询"、"校园生活"、"政策咨询"、general
        """
        # 基于实体类型推断意图
        if entities.get("政策"):
            return "政策咨询"
        if entities.get("课程"):
            return "课程查询"
        if entities.get("院系"):
            return "院系查询"
        if entities.get("教师"):
            return "教师查询"
        if entities.get("地点"):
            return "地点查询"

        # 基于关键词推断
        intent_keywords = {
            "招生咨询": ["招生", "录取", "分数线", "报考", "入学", "报到"],
            "课程查询": ["课程", "选课", "学分", "考试", "成绩", "补考", "重修"],
            "校园生活": ["宿舍", "食堂", "图书馆", "社团", "校车", "网费"],
            "奖助学金": ["奖学金", "助学金", "补助", "贷款", "勤工"],
            "学籍管理": ["学籍", "转专业", "休学", "复学", "退学"],
        }

        for intent, keywords in intent_keywords.items():
            for kw in keywords:
                if kw in text:
                    return intent

        return "general"

    @classmethod
    def add_custom_entity(cls, entity_text: str, entity_type: str):
        """动态添加自定义实体到词典"""
        cls.ENTITY_TYPE_MAP[entity_text] = entity_type
        logger.info(f"[EntityExtractor] 添加实体: {entity_text} → {entity_type}")
