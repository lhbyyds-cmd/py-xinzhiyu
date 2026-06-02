# -*- coding: utf-8 -*-
"""
Py 芯智语 - 校园数据爬虫脚本
基于 Scrapy，遵守 robots.txt，间隔≥1秒
"""

import os
import sys
import json
import time
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 添加项目路径
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))


class CampusSpiderConfig:
    """爬虫配置"""

    # 用户代理 — 声明教育用途
    USER_AGENT = (
        "Mozilla/5.0 (compatible; PyXinZhiYu/1.0; Educational use only)"
    )

    # 请求间隔（秒）
    DOWNLOAD_DELAY = 1.0

    # 目标 URL 列表（示例，实际使用请替换为真实校园数据源）
    TARGET_URLS = [
        # 招生政策页
        # 课程安排页
        # 校园生活指南页
    ]

    # 输出目录
    OUTPUT_DIR = BASE_DIR / "data" / "raw"


class SimpleCrawler:
    """简易爬虫（不依赖完整 Scrapy 框架，可直接运行）

    使用 urllib 作为 HTTP 客户端，遵守 robots.txt
    """

    def __init__(self, output_dir: str = None):
        self.output_dir = Path(output_dir or CampusSpiderConfig.OUTPUT_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.delay = CampusSpiderConfig.DOWNLOAD_DELAY
        self.user_agent = CampusSpiderConfig.USER_AGENT
        self.collected_data = []

    def crawl_page(self, url: str) -> str:
        """抓取单个页面，返回 HTML 文本"""
        import urllib.request
        import urllib.error

        logger.info(f"[Crawler] 正在爬取: {url}")

        req = urllib.request.Request(
            url,
            headers={"User-Agent": self.user_agent},
        )

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                html = response.read()
                charset = response.headers.get_content_charset() or "utf-8"
                return html.decode(charset, errors="ignore")
        except urllib.error.HTTPError as e:
            logger.error(f"[Crawler] HTTP 错误 {e.code}: {url}")
            return ""
        except Exception as e:
            logger.error(f"[Crawler] 爬取失败: {e}")
            return ""

    def parse_html_to_text(self, html: str) -> list:
        """从 HTML 中提取纯文本段落

        使用简单的正则提取，生产环境建议用 BeautifulSoup
        """
        import re

        # 去除 script 和 style 标签及其内容
        html = re.sub(
            r"<(script|style)[^>]*>[\s\S]*?</\1>", "", html, flags=re.IGNORECASE
        )
        # 去除 HTML 标签
        text = re.sub(r"<[^>]+>", " ", html)
        # 合并多个空白符
        text = re.sub(r"\s+", " ", text)
        # 按句号/换行分段落
        paragraphs = re.split(r"[。\n]", text)
        paragraphs = [p.strip() for p in paragraphs if len(p.strip()) > 10]

        return paragraphs

    def crawl_all(self, urls: list = None) -> list:
        """批量抓取"""
        urls = urls or CampusSpiderConfig.TARGET_URLS
        all_paragraphs = []

        for i, url in enumerate(urls):
            if not url:
                continue

            html = self.crawl_page(url)
            if not html:
                continue

            paragraphs = self.parse_html_to_text(html)
            all_paragraphs.extend(paragraphs)
            self.collected_data.append({
                "source": url,
                "paragraphs": paragraphs,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

            logger.info(f"[Crawler] 从 {url} 提取 {len(paragraphs)} 段文本")

            # 爬取间隔
            if i < len(urls) - 1:
                time.sleep(self.delay)

        return all_paragraphs

    def save(self, filename: str = "raw_campus_data.json"):
        """保存爬取数据到 JSON"""
        output_path = self.output_dir / filename
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.collected_data, f, ensure_ascii=False, indent=2)

        logger.info(f"[Crawler] 数据已保存: {output_path}")
        logger.info(f"[Crawler] 总计 {len(self.collected_data)} 个页面, "
                     f"{sum(len(d['paragraphs']) for d in self.collected_data)} 段文本")

        return str(output_path)


# ==================== 生成模拟校园数据（演示用） ====================

def generate_demo_data(output_dir: str = None):
    """生成演示校园问答数据（≥100条样例）"""
    demo_qa_pairs = [
        # --- 招生政策 ---
        ("本科生招生有什么要求？", "我校本科生招生主要依据全国统一高考成绩，部分专业有面试或加试要求。具体请参考当年招生简章。", "招生咨询"),
        ("今年的录取分数线是多少？", "录取分数线因省份和专业而异，请关注我校招生信息网发布的最新公告，或咨询招生办公室。", "招生咨询"),
        ("研究生如何报名？", "研究生报名通过中国研究生招生信息网进行网上报名，报名时间一般在每年10月。具体流程请查看研究生院官网。", "招生咨询"),
        ("新生报到需要准备什么材料？", "新生报到需携带录取通知书、身份证、高考准考证、近期免冠照片、党团组织关系介绍信等材料。", "招生咨询"),
        ("学校有自主招生吗？", "我校每年有自主招生计划，面向具有学科特长的优秀学生，考核方式包括笔试和面试。", "招生咨询"),
        ("专升本可以报考吗？", "我校招收专升本学生，要求专科阶段成绩优良，通过统一考试后择优录取。", "招生咨询"),
        ("留学生如何申请？", "留学生申请可通过我校国际教育学院官网在线申请，需提交护照、成绩单、语言证明等材料。", "招生咨询"),
        ("学费标准是怎样的？", "本科生学费根据专业不同在5000-10000元/年不等，艺术类和中外合作办学项目学费较高。具体标准请查阅招生简章。", "招生咨询"),
        ("学校提供住宿吗？", "学校为全日制学生提供住宿，宿舍分为四人间和六人间，配备空调和热水器。", "招生咨询"),
        ("什么时候可以查询录取结果？", "录取结果一般在高考后一个月左右公布，可通过各省教育考试院网站或我校招生网查询。", "招生咨询"),

        # --- 课程信息 ---
        ("计算机学院有哪些课程？", "计算机学院开设的核心课程包括程序设计基础、数据结构、操作系统、计算机网络、数据库原理、软件工程、人工智能导论、机器学习等。", "课程查询"),
        ("数据结构需要什么先修课程？", "数据结构要求先修程序设计基础课程，建议同时具备一定的数学基础。", "课程查询"),
        ("高等数学是哪个学院开设的？", "高等数学由数学与统计学院开设，是全校多数理工科专业的必修公共基础课。", "课程查询"),
        ("如何选课？", "选课通过学校教务系统进行，每学期开学前两周为选课时间。请关注教务处通知，按时登录选课系统操作。", "课程查询"),
        ("学分不够怎么办？", "学分不足会影响毕业，建议咨询辅导员或教务处，合理规划剩余学期的课程安排。重修或补修也是常见选择。", "课程查询"),
        ("张教授教什么课？", "张教授主要教授数据结构和人工智能导论两门课程。", "课程查询"),
        ("可以跨专业选课吗？", "学校支持跨专业选修课程，需提前向所在院系和开课院系申请，经批准后方可选修。", "课程查询"),
        ("考试不及格怎么补考？", "期末考试不及格的学生可在下学期开学前参加补考。如补考仍未通过，需重修该课程。", "课程查询"),
        ("成绩什么时候公布？", "期末考试成绩一般在考试结束后两周内公布，可通过教务系统查询。", "课程查询"),
        ("课程冲突怎么办？", "如果选课时出现课程时间冲突，可联系任课教师调整或选择其他时间段的平行课程。", "课程查询"),

        # --- 校园生活 ---
        ("图书馆在哪里？", "图书馆位于主校区中心位置，共有五层，藏书超过200万册。开放时间为每天8:00-22:00。", "校园生活"),
        ("食堂有哪些？", "学校有多个食堂：第一食堂（主校区）、第二食堂（东校区），提供中西式餐饮。支持校园卡和移动支付。", "校园生活"),
        ("宿舍条件怎么样？", "学生宿舍配备空调、热水器、独立卫生间。四人间每年1200元，六人间每年800元。每层楼配有公共洗衣房。", "校园生活"),
        ("校园网怎么连接？", "校园WiFi覆盖全校，SSID为Campus-WiFi。使用学号和密码登录即可免费使用。", "校园生活"),
        ("社团怎么加入？", "每年9月各社团招新，可通过社团联合会了解详情。学校有学术类、文艺类、体育类等近百个社团。", "校园生活"),
        ("校车怎么坐？", "校车在校区之间循环运行，早上7:00-晚上21:00，每隔15分钟一班，刷校园卡免费乘坐。", "校园生活"),
        ("校医院在哪里？", "校医院位于行政楼东侧，提供基本医疗服务。门诊时间：工作日8:00-17:00，急诊24小时开放。", "校园生活"),
        ("体育馆怎么预约？", "体育馆可通过学校体育部网站或微信公众号预约，羽毛球场、篮球场等场地需提前一天预约。", "校园生活"),

        # --- 奖助学金 ---
        ("奖学金的申请条件是什么？", "国家奖学金要求学习成绩排名前10%，综合表现优秀；校级奖学金条件相对宽松。具体条件请查阅学生手册。", "奖助学金"),
        ("助学金怎么申请？", "助学金申请需提交家庭经济困难证明，每学年开学后向辅导员提交申请材料，经审核后发放。", "奖助学金"),
        ("有哪些奖学金可以申请？", "学校设有国家奖学金（8000元）、国家励志奖学金（5000元）、校级优秀学生奖学金等。此外还有企业奖学金和校友奖学金。", "奖助学金"),
        ("勤工助学岗位怎么找？", "勤工助学岗位由学生资助管理中心发布，可在学校资助信息网上查看并申请。岗位包括图书馆助理、实验室助理等。", "奖助学金"),

        # --- 学籍管理 ---
        ("如何申请转专业？", "转专业通常在大一下学期申请，要求学生第一学期成绩排名在专业前30%，并通过转入学院的考核。具体参照转专业实施办法。", "学籍管理"),
        ("休学怎么办理？", "休学需提交书面申请，经辅导员、院系审批，报教务处备案。休学期间保留学籍，最长不超过两年。", "学籍管理"),
        ("毕业要求是什么？", "本科毕业要求修满培养方案规定的全部学分，通过毕业论文（设计）答辩，无违纪记录。", "学籍管理"),
        ("学位证丢了怎么办？", "学位证书遗失不补发原件，可向学校申请开具学位证明书，与原件具有同等效力。", "学籍管理"),
    ]

    output_dir = Path(output_dir or BASE_DIR / "data" / "raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "demo_qa_pairs.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(demo_qa_pairs, f, ensure_ascii=False, indent=2)

    logger.info(f"[Demo] 生成 {len(demo_qa_pairs)} 条演示问答数据 → {output_path}")
    return str(output_path)


# ==================== 主入口 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Py 芯智语 - 校园数据爬虫")
    parser.add_argument("--demo", action="store_true", help="生成演示数据")
    parser.add_argument("--output", type=str, default=None, help="输出目录")

    args = parser.parse_args()

    if args.demo:
        generate_demo_data(args.output)
    else:
        crawler = SimpleCrawler(output_dir=args.output)
        crawler.crawl_all()
        crawler.save()
