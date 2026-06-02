# -*- coding: utf-8 -*-
"""
Py 芯智语 - 对话状态跟踪器
多轮对话上下文管理：槽位填充、指代消解、上下文拼接
"""

from collections import deque
from datetime import datetime


class DialogState:
    """单次对话状态

    跟踪对话槽位（院系/课程/教师/地点/指代），用于多轮对话的上下文理解。
    """

    def __init__(
        self,
        session_id: str,
        max_context: int = 5,
    ):
        self.session_id = session_id
        self.max_context = max_context
        # 对话槽位
        self.slots = {
            "院系": None,
            "课程": None,
            "教师": None,
            "地点": None,
            "指代": None,   # 最近一次提到的主要实体
        }
        # 存储最近 N 轮对话（用于上下文拼接）
        self.history = deque(maxlen=max_context)

    def update(self, user_question: str, bot_answer: str, entities: dict):
        """更新对话状态

        Args:
            user_question: 用户问题
            bot_answer: 系统回复
            entities: 实体字典 {"院系": [...], "课程": [...], ...}
        """
        # 更新槽位
        for slot_name in self.slots:
            if slot_name in entities and entities[slot_name]:
                self.slots[slot_name] = entities[slot_name][-1]

        # 更新代词引用
        if entities:
            for entity_type in ["院系", "课程", "教师", "地点"]:
                if entity_type in entities and entities[entity_type]:
                    self.slots["指代"] = entities[entity_type][-1]
                    break

        # 记录本轮对话
        self.history.append({
            "user": user_question,
            "bot": bot_answer,
            "entities": entities,
            "slots": dict(self.slots),
            "time": datetime.now().isoformat(),
        })

    def get_context_text(self, num_rounds: int = 3) -> str:
        """拼接最近 N 轮对话上下文

        Args:
            num_rounds: 使用最近几轮对话

        Returns:
            str: 拼接后的上下文字符串
        """
        if not self.history:
            return ""

        recent = list(self.history)[-num_rounds:]
        lines = []
        for i, turn in enumerate(recent):
            lines.append(f"用户: {turn['user']}")
            if turn.get("bot"):
                lines.append(f"系统: {turn['bot']}")
        return "\n".join(lines)

    def needs_clarification(self, user_question: str) -> str:
        """检查是否需要反问澄清

        Returns:
            str: 需要澄清的问题，空字符串表示不需要
        """
        # 指代不明：包含了"它"/"这个"/"那个"等但无前置指代
        ambiguous_words = ["它", "这个", "那个", "这些", "那些", "这门", "那门"]
        has_ambiguous = any(w in user_question for w in ambiguous_words)

        if has_ambiguous and self.slots.get("指代") is None:
            # 指代词存在但没有前置参考
            if "课程" in user_question or "课" in user_question:
                return "请问您指的是哪门课程呢？"
            if "院系" in user_question or "学院" in user_question or "专业" in user_question:
                return "请问您指的是哪个院系或专业呢？"
            if "老师" in user_question or "教师" in user_question:
                return "请问您指的是哪位老师呢？"
            if "地方" in user_question or "哪里" in user_question or "在哪" in user_question:
                return "请问您想了解哪个地点呢？"
            return "能请您说得更具体一些吗？"

        return ""

    def resolve_pronouns(self, user_question: str) -> str:
        """解析代词，替换为具体的实体名称"""
        if not self.slots.get("指代"):
            return user_question

        referenced = self.slots["指代"]
        replacements = {
            "它": referenced,
            "这个": referenced,
            "那个": referenced,
            "这些": referenced,
            "那些": referenced,
        }
        result = user_question
        for pronoun, entity in replacements.items():
            result = result.replace(pronoun, entity)
        return result

    def to_dict(self) -> dict:
        """导出状态字典"""
        return {
            "session_id": self.session_id,
            "slots": self.slots,
            "history": list(self.history),
        }


class DialogStateManager:
    """全局对话状态管理器

    管理所有会话的状态，提供会话级别隔离。
    """

    def __init__(self, max_context: int = 5):
        self.max_context = max_context
        self._states: dict[str, DialogState] = {}

    def get_state(self, session_id: str) -> DialogState:
        """获取或创建会话状态"""
        if session_id not in self._states:
            self._states[session_id] = DialogState(
                session_id=session_id,
                max_context=self.max_context,
            )
        return self._states[session_id]

    def reset_state(self, session_id: str):
        """重置指定会话状态"""
        if session_id in self._states:
            del self._states[session_id]

    def cleanup_old_sessions(self, max_age_seconds: int = 3600):
        """清理过期的会话状态（超过指定时间的）"""
        now = datetime.now()
        to_remove = []
        for sid, state in self._states.items():
            if not state.history:
                to_remove.append(sid)
                continue
            last_time_str = state.history[-1].get("time", "")
            if last_time_str:
                try:
                    last_time = datetime.fromisoformat(last_time_str)
                    if (now - last_time).total_seconds() > max_age_seconds:
                        to_remove.append(sid)
                except (ValueError, TypeError):
                    pass

        for sid in to_remove:
            del self._states[sid]

    @property
    def active_sessions(self) -> int:
        """当前活跃会话数"""
        return len(self._states)


# 全局单例
dialog_manager = DialogStateManager(max_context=5)
