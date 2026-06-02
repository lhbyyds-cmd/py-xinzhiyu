# -*- coding: utf-8 -*-
"""
Py 芯智语 - Flask API 路由
POST /api/chat     - 对话接口
GET  /api/history  - 历史记录
POST /api/feedback - 用户反馈
"""

import uuid
import logging
import threading
from flask import Blueprint, request, jsonify, current_app

from app.database.db_manager import db_manager
from app.models.bert_model import get_inference_engine
from app.utils.text_cleaner import TextCleaner
from app.utils.entity_extractor import EntityExtractor
from app.utils.dialog_state import dialog_manager

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__)


# ==================== 辅助函数 ====================

def _get_or_create_session():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id", "")
    if not session_id:
        session_id = request.args.get("session_id", "")
    if not session_id:
        session_id = str(uuid.uuid4())
    return session_id


def _format_history(records: list) -> list:
    result = []
    for record in records:
        result.append({
            "id": record["id"],
            "user": record["user_question"],
            "bot": record["bot_answer"],
            "intent": record.get("intent", ""),
            "confidence": record.get("confidence", 0.0),
            "time": str(record.get("timestamp", "")),
            "feedback": record.get("feedback", 0),
        })
    return result


# ==================== POST /api/chat ====================

@api_bp.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True)
        if not data or "question" not in data:
            return jsonify({"error": "missing question"}), 400

        question = data["question"].strip()
        if not question:
            return jsonify({"error": "question empty"}), 400

        session_id = _get_or_create_session()
        config = current_app.config

        # ==================== 1. 安全过滤 ====================
        if TextCleaner.contains_sensitive_words(question, config.get("SENSITIVE_WORDS", [])):
            return jsonify({
                "answer": "抱歉，您的问题包含不适当的内容，无法回答。",
                "intent": "blocked", "confidence": 1.0,
                "session_id": session_id, "entities": {},
            })

        if not TextCleaner.is_campus_related(question, config.get("CAMPUS_KEYWORDS", [])):
            return jsonify({
                "answer": "我是校园专属助手，主要回答校园相关问题。请问您有关于学习、生活、政策方面的问题吗？",
                "intent": "out_of_scope", "confidence": 1.0,
                "session_id": session_id, "entities": {},
            })

        # ==================== 2. 对话状态 ====================
        state = dialog_manager.get_state(session_id)

        clarification = state.needs_clarification(question)
        if clarification:
            return jsonify({
                "answer": clarification,
                "intent": "clarification", "confidence": 1.0,
                "session_id": session_id, "entities": {},
            })

        resolved_question = state.resolve_pronouns(question)
        context = state.get_context_text(num_rounds=config.get("MAX_CONTEXT_ROUNDS", 5))

        # ==================== 3. 实体识别 ====================
        entities = EntityExtractor.extract_entities(resolved_question)
        intent = EntityExtractor.get_intent(resolved_question, entities)

        # ==================== 4. BERT 推理 (带超时保护) ====================
        prediction = None
        bert_done = threading.Event()
        bert_error = None

        def _bert_predict():
            nonlocal prediction, bert_error
            try:
                engine = get_inference_engine(
                    model_path=config.get("MODEL_DIR"),
                    model_name=config.get("MODEL_NAME", "bert-base-chinese"),
                    confidence_threshold=config.get("MODEL_CONFIDENCE_THRESHOLD", 0.65),
                )
                prediction = engine.predict(
                    question=resolved_question,
                    context=context,
                    entities=entities,
                )
            except Exception as e:
                bert_error = str(e)
            finally:
                bert_done.set()

        bert_thread = threading.Thread(target=_bert_predict, daemon=True)
        bert_thread.start()
        bert_done.wait(timeout=5.0)

        if bert_error:
            logger.warning(f"[Chat] BERT error (fallback to KB): {bert_error}")
            prediction = {"answer": "", "intent": intent, "confidence": 0.0}
        elif prediction is None:
            logger.info("[Chat] BERT loading, fallback to KB")
            prediction = {"answer": "", "intent": intent, "confidence": 0.0}

        answer = prediction.get("answer", "")
        confidence = prediction.get("confidence", 0.0)
        predicted_intent = prediction.get("intent", intent)

        # ==================== 5. 降级策略: 知识库匹配 ====================
        if not answer or confidence < config.get("MODEL_CONFIDENCE_THRESHOLD", 0.65):
            logger.info(f"[Chat] KB fallback (conf={confidence:.2f})")
            kb_results = db_manager.search_knowledge(resolved_question, top_k=3)
            if kb_results:
                best_match = kb_results[0]
                answer = best_match["answer"]
                predicted_intent = best_match.get("intent", predicted_intent)
                db_manager.increment_knowledge_frequency(best_match["id"])
                confidence = max(confidence, 0.85)
            else:
                answer = "抱歉，我暂时无法回答这个问题。您可以尝试换一种方式提问，或联系学校相关部门获取帮助。"
                predicted_intent = "fallback"

        # ==================== 6. 存储 & 返回 ====================
        state.update(user_question=question, bot_answer=answer, entities=entities)

        try:
            db_manager.save_conversation(
                session_id=session_id, question=question,
                answer=answer, intent=predicted_intent, confidence=confidence,
            )
        except Exception as e:
            logger.error(f"[Chat] save error: {e}")

        return jsonify({
            "answer": answer,
            "intent": predicted_intent,
            "confidence": round(confidence, 4),
            "session_id": session_id,
            "entities": entities,
        })

    except Exception as e:
        logger.exception(f"[Chat] fatal: {e}")
        return jsonify({
            "answer": "系统出现异常，请稍后重试。",
            "intent": "error", "confidence": 0.0,
            "session_id": _get_or_create_session(), "entities": {},
        }), 500


# ==================== GET /api/history ====================

@api_bp.route("/history", methods=["GET"])
def history():
    session_id = request.args.get("session_id", "")
    if not session_id:
        return jsonify({"error": "missing session_id"}), 400
    try:
        records = db_manager.get_history(session_id, limit=50)
        return jsonify({"session_id": session_id, "history": _format_history(records)})
    except Exception as e:
        logger.exception(f"[History] error: {e}")
        return jsonify({"session_id": session_id, "history": [], "error": str(e)}), 500


# ==================== POST /api/feedback ====================

@api_bp.route("/feedback", methods=["POST"])
def feedback():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "missing body"}), 400
    cid = data.get("conversation_id")
    fb = data.get("feedback")
    if not cid or fb not in (1, 2):
        return jsonify({"error": "invalid params"}), 400
    try:
        db_manager.update_feedback(cid, fb)
        return jsonify({"status": "ok"})
    except Exception as e:
        logger.exception(f"[Feedback] error: {e}")
        return jsonify({"error": str(e)}), 500


# ==================== GET /api/health ====================

@api_bp.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "Py 芯智语",
        "active_sessions": dialog_manager.active_sessions,
    })
