# -*- coding: utf-8 -*-
"""
Py 芯智语 - 校园知识图谱模块
定义 5 类实体、8 类关系，支持实体嵌入生成与查询
"""

import json
import os
import logging
import numpy as np

logger = logging.getLogger(__name__)


class CampusKnowledgeGraph:
    """校园知识图谱

    5 类实体：院系、课程、教师、政策、地点
    8 类关系：属于、开设、要求、授课、所属、位于、适用、发布

    实体嵌入维度：可与 BERT 输出拼接融合
    """

    # 关系类型定义
    RELATION_TYPES = [
        "属于",   # 例：高等数学 属于 数学与统计学院
        "开设",   # 例：计算机学院 开设 数据结构
        "要求",   # 例：机器学习 要求 高等数学
        "授课",   # 例：张老师 授课 程序设计
        "所属",   # 例：张老师 所属 计算机学院
        "位于",   # 例：图书馆 位于 主校区
        "适用",   # 例：招生政策 适用 本科生
        "发布",   # 例：教务处 发布 选课制度
    ]

    # 实体类型定义
    ENTITY_TYPES = ["院系", "课程", "教师", "政策", "地点"]

    def __init__(self, data_dir: str = None, embedding_dim: int = 100):
        """
        Args:
            data_dir: 知识图谱数据目录
            embedding_dim: 实体嵌入维度
        """
        self.embedding_dim = embedding_dim
        self.data_dir = data_dir

        # 实体列表：{entity_type: [entity1, entity2, ...]}
        self.entities = {t: [] for t in self.ENTITY_TYPES}

        # 三元组列表：[(head, relation, tail), ...]
        self.triples = []

        # 实体嵌入字典：{entity_text: np.array}
        self.entity_embeddings = {}

        # 邻接表：用于图查询
        self.adjacency = {}

        if data_dir:
            self.load(data_dir)

    def add_entity(self, entity_type: str, entity_name: str) -> int:
        """添加实体，返回实体 ID"""
        if entity_type not in self.ENTITY_TYPES:
            raise ValueError(f"未知实体类型: {entity_type}")

        if entity_name not in self.entities[entity_type]:
            self.entities[entity_type].append(entity_name)
            self.adjacency[entity_name] = []

        return len(self.entities[entity_type]) - 1

    def add_triple(self, head: str, relation: str, tail: str):
        """添加三元组 (头实体, 关系, 尾实体)"""
        if relation not in self.RELATION_TYPES:
            raise ValueError(f"未知关系类型: {relation}")

        self.triples.append((head, relation, tail))

        # 更新邻接表
        if head not in self.adjacency:
            self.adjacency[head] = []
        if tail not in self.adjacency:
            self.adjacency[tail] = []

        self.adjacency[head].append({"relation": relation, "target": tail})
        self.adjacency[tail].append({"relation": f"被{relation}", "target": head})

    def build_embeddings(self, method: str = "random"):
        """生成实体嵌入

        Args:
            method: 嵌入方式
                - "random": 随机初始化（开发/演示用）
                - "onehot": One-hot 编码（简单方案）
        """
        all_entities = []
        for entity_list in self.entities.values():
            all_entities.extend(entity_list)

        if method == "onehot":
            # One-hot 编码
            num_entities = len(all_entities)
            for i, entity in enumerate(all_entities):
                vec = np.zeros(self.embedding_dim)
                vec[i % self.embedding_dim] = 1.0
                self.entity_embeddings[entity] = vec
        else:
            # 随机初始化
            np.random.seed(42)
            for entity in all_entities:
                self.entity_embeddings[entity] = (
                    np.random.randn(self.embedding_dim) * 0.1
                )

        logger.info(
            f"[KG] 实体嵌入已生成: {len(self.entity_embeddings)} 个实体, "
            f"维度: {self.embedding_dim}"
        )

    def get_entity_embedding(self, entity_name: str) -> np.ndarray:
        """获取指定实体的嵌入向量"""
        return self.entity_embeddings.get(
            entity_name, np.zeros(self.embedding_dim)
        )

    def get_related_entities(self, entity_name: str, relation: str = None) -> list:
        """查询与指定实体相关的实体

        Args:
            entity_name: 实体名称
            relation: 可选，按关系类型过滤

        Returns:
            list: [{"target": "xxx", "relation": "yyy"}, ...]
        """
        neighbors = self.adjacency.get(entity_name, [])
        if relation:
            neighbors = [n for n in neighbors if n["relation"] == relation]
        return neighbors

    def query_by_entity(self, entity_name: str) -> dict:
        """根据实体名称查询完整上下文信息"""
        result = {
            "entity": entity_name,
            "related": self.get_related_entities(entity_name),
            "triples_as_head": [],
            "triples_as_tail": [],
        }

        for head, rel, tail in self.triples:
            if head == entity_name:
                result["triples_as_head"].append({
                    "relation": rel, "target": tail,
                })
            if tail == entity_name:
                result["triples_as_tail"].append({
                    "relation": f"被{rel}", "source": head,
                })

        return result

    def get_statistics(self) -> dict:
        """获取知识图谱统计信息"""
        entity_counts = {t: len(v) for t, v in self.entities.items()}
        return {
            "total_entities": sum(entity_counts.values()),
            "entity_counts": entity_counts,
            "total_triples": len(self.triples),
            "relation_types": self.RELATION_TYPES,
            "embedding_dim": self.embedding_dim,
        }

    def save(self, output_dir: str):
        """保存知识图谱到 JSON 文件"""
        os.makedirs(output_dir, exist_ok=True)

        # 保存实体
        with open(os.path.join(output_dir, "entities.json"), "w", encoding="utf-8") as f:
            json.dump(self.entities, f, ensure_ascii=False, indent=2)

        # 保存三元组
        with open(os.path.join(output_dir, "triples.json"), "w", encoding="utf-8") as f:
            json.dump(self.triples, f, ensure_ascii=False, indent=2)

        # 保存嵌入
        embeddings_serializable = {
            k: v.tolist() for k, v in self.entity_embeddings.items()
        }
        with open(
            os.path.join(output_dir, "embeddings.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(embeddings_serializable, f, ensure_ascii=False, indent=2)

        logger.info(f"[KG] 知识图谱已保存到 {output_dir}")

    def load(self, input_dir: str):
        """从 JSON 文件加载知识图谱"""
        entities_path = os.path.join(input_dir, "entities.json")
        triples_path = os.path.join(input_dir, "triples.json")
        embeddings_path = os.path.join(input_dir, "embeddings.json")

        if os.path.exists(entities_path):
            with open(entities_path, "r", encoding="utf-8") as f:
                self.entities = json.load(f)

        if os.path.exists(triples_path):
            with open(triples_path, "r", encoding="utf-8") as f:
                triples_data = json.load(f)
                for head, rel, tail in triples_data:
                    self.add_triple(head, rel, tail)

        if os.path.exists(embeddings_path):
            with open(embeddings_path, "r", encoding="utf-8") as f:
                emb_data = json.load(f)
                self.entity_embeddings = {
                    k: np.array(v) for k, v in emb_data.items()
                }

        logger.info(
            f"[KG] 知识图谱已加载: {sum(len(v) for v in self.entities.values())} 实体, "
            f"{len(self.triples)} 三元组"
        )


# ==================== 预置校园知识图谱构建 ====================

def build_demo_knowledge_graph(output_dir: str = None) -> CampusKnowledgeGraph:
    """构建演示用校园知识图谱（含样例数据）"""
    kg = CampusKnowledgeGraph(embedding_dim=100)

    # ---- 院系实体 ----
    departments = [
        "计算机科学与技术学院", "电子信息工程学院", "数学与统计学院",
        "外国语学院", "经济管理学院", "法学院", "文学院", "医学院",
    ]
    for dept in departments:
        kg.add_entity("院系", dept)

    # ---- 课程实体 ----
    courses = {
        "计算机科学与技术学院": [
            "程序设计基础", "数据结构", "操作系统", "计算机网络",
            "数据库原理", "软件工程", "人工智能导论", "机器学习",
        ],
        "数学与统计学院": [
            "高等数学", "线性代数", "概率论与数理统计", "离散数学",
        ],
        "外国语学院": ["大学英语", "英语写作", "英语口语"],
        "经济管理学院": ["经济学原理", "管理学", "市场营销"],
    }
    for dept, course_list in courses.items():
        for course in course_list:
            kg.add_entity("课程", course)
            kg.add_triple(course, "属于", dept)
            kg.add_triple(dept, "开设", course)

    # ---- 课程先修关系 ----
    prerequisites = [
        ("数据结构", "程序设计基础"),
        ("操作系统", "数据结构"),
        ("计算机网络", "程序设计基础"),
        ("机器学习", "高等数学"),
        ("机器学习", "线性代数"),
        ("人工智能导论", "程序设计基础"),
        ("人工智能导论", "高等数学"),
    ]
    for course, prereq in prerequisites:
        kg.add_triple(course, "要求", prereq)

    # ---- 教师实体 ----
    teachers = [
        ("张教授", "计算机科学与技术学院"),
        ("李教授", "数学与统计学院"),
        ("王老师", "外国语学院"),
        ("刘教授", "电子信息工程学院"),
        ("陈老师", "经济管理学院"),
    ]
    for teacher_name, dept in teachers:
        kg.add_entity("教师", teacher_name)
        kg.add_triple(teacher_name, "所属", dept)

    # 教师授课关系
    teaching = [
        ("张教授", "数据结构"),
        ("张教授", "人工智能导论"),
        ("李教授", "高等数学"),
        ("李教授", "线性代数"),
        ("王老师", "大学英语"),
        ("刘教授", "计算机网络"),
        ("陈老师", "经济学原理"),
    ]
    for teacher, course in teaching:
        kg.add_triple(teacher, "授课", course)

    # ---- 地点实体 ----
    locations = [
        "主校区", "东校区", "西校区",
        "图书馆", "第一教学楼", "第二教学楼", "综合实验楼",
        "学生食堂", "学生宿舍区", "行政楼", "体育馆", "校医院",
    ]
    for loc in locations:
        kg.add_entity("地点", loc)

    # 地点关系
    site_relations = [
        ("图书馆", "主校区"),
        ("第一教学楼", "主校区"),
        ("第二教学楼", "东校区"),
        ("综合实验楼", "主校区"),
        ("体育馆", "西校区"),
    ]
    for site, campus in site_relations:
        kg.add_triple(site, "位于", campus)

    # ---- 政策实体 ----
    policies = [
        "本科生招生简章", "研究生招生简章", "国家奖学金管理办法",
        "国家助学金管理办法", "学籍管理规定", "转专业实施办法",
        "课程选修制度", "考试纪律规定", "宿舍管理条例",
        "学费缴纳标准", "新生报到流程",
    ]
    for policy in policies:
        kg.add_entity("政策", policy)

    # 政策关系
    kg.add_triple("本科生招生简章", "适用", "本科生")
    kg.add_triple("研究生招生简章", "适用", "研究生")
    kg.add_triple("国家奖学金管理办法", "适用", "全体学生")
    kg.add_triple("教务处", "发布", "学籍管理规定")
    kg.add_triple("教务处", "发布", "课程选修制度")
    kg.add_triple("学生处", "发布", "宿舍管理条例")

    # ---- 生成嵌入 ----
    kg.build_embeddings(method="random")

    # ---- 保存 ----
    if output_dir:
        kg.save(output_dir)

    logger.info(f"[KG] 演示知识图谱构建完成: {kg.get_statistics()}")
    return kg
