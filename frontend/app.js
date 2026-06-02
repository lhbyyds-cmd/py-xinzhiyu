/**
 * Py 芯智语 - 校园 AI 助手前端脚本
 * 原生 JavaScript，无框架依赖
 */
(function () {
    "use strict";

    // ==================== 配置 ====================
    const API_BASE = "/api";
    const STATE_KEY = "py_ai_chat_session";
    const MAX_HISTORY_LOAD = 50;

    // ==================== DOM 元素 ====================
    const $ = (sel) => document.querySelector(sel);
    const $$ = (sel) => document.querySelectorAll(sel);

    const chatContainer = $("#chatContainer");
    const messagesEl = $("#messages");
    const userInput = $("#userInput");
    const sendBtn = $("#sendBtn");
    const typingIndicator = $("#typingIndicator");
    const welcomeMessage = $("#welcomeMessage");
    const quickQuestions = $("#quickQuestions");
    const scrollAnchor = $("#scrollAnchor");
    const statusIndicator = $("#statusIndicator");
    const statusText = $("#statusText");

    // ==================== 会话状态 ====================
    let sessionId = "";
    let isLoading = false;

    /**
     * 初始化或恢复会话 ID
     */
    function initSession() {
        // 从 localStorage 恢复
        sessionId = localStorage.getItem(STATE_KEY) || "";
        if (!sessionId) {
            sessionId = generateUUID();
            localStorage.setItem(STATE_KEY, sessionId);
        }
        console.log("[Py芯智语] Session ID:", sessionId);
    }

    /**
     * 生成简单 UUID v4
     */
    function generateUUID() {
        return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, function (c) {
            const r = (Math.random() * 16) | 0;
            const v = c === "x" ? r : (r & 0x3) | 0x8;
            return v.toString(16);
        });
    }

    // ==================== 滚动管理 ====================
    function scrollToBottom(instant) {
        if (instant) {
            scrollAnchor.scrollIntoView({ behavior: "instant" });
        } else {
            scrollAnchor.scrollIntoView({ behavior: "smooth" });
        }
    }

    // ==================== 消息渲染 ====================
    /**
     * 添加用户消息气泡
     */
    function addUserMessage(text) {
        const msgDiv = document.createElement("div");
        msgDiv.className = "message user";
        msgDiv.innerHTML = `
            <div class="message-avatar">👤</div>
            <div class="message-content">
                <div class="message-bubble">${escapeHtml(text)}</div>
                <div class="message-meta">${getTime()}</div>
            </div>
        `;
        messagesEl.appendChild(msgDiv);
        scrollToBottom();
    }

    /**
     * 添加 AI 回复气泡
     */
    function addBotMessage(text, intent, confidence, convId) {
        const msgDiv = document.createElement("div");
        msgDiv.className = "message bot";
        msgDiv.setAttribute("data-id", convId || "");

        const intentBadge = intent && intent !== "general"
            ? `<span class="tag" style="font-size: 11px; margin-bottom: 4px;">${intent}</span>`
            : "";

        const confidenceText = confidence
            ? `<span style="font-size: 10px; color: #94a3b8;">置信度: ${(confidence * 100).toFixed(0)}%</span>`
            : "";

        msgDiv.innerHTML = `
            <div class="message-avatar">🐍</div>
            <div class="message-content">
                ${intentBadge}
                <div class="message-bubble">${escapeHtml(text)}</div>
                <div class="message-meta">
                    ${getTime()}
                    ${confidenceText ? " · " + confidenceText : ""}
                </div>
                <div class="message-feedback">
                    <button class="feedback-btn like-btn" title="有用" data-feedback="1">👍</button>
                    <button class="feedback-btn dislike-btn" title="没用" data-feedback="2">👎</button>
                </div>
            </div>
        `;

        messagesEl.appendChild(msgDiv);
        scrollToBottom();

        // 绑定反馈事件
        const likeBtn = msgDiv.querySelector(".like-btn");
        const dislikeBtn = msgDiv.querySelector(".dislike-btn");
        likeBtn.addEventListener("click", () => handleFeedback(convId, 1, likeBtn, dislikeBtn));
        dislikeBtn.addEventListener("click", () => handleFeedback(convId, 2, dislikeBtn, likeBtn));
    }

    /**
     * 时间格式化
     */
    function getTime() {
        const now = new Date();
        const h = String(now.getHours()).padStart(2, "0");
        const m = String(now.getMinutes()).padStart(2, "0");
        return `${h}:${m}`;
    }

    /**
     * HTML 转义（防 XSS）
     */
    function escapeHtml(text) {
        const div = document.createElement("div");
        div.textContent = text;
        return div.innerHTML;
    }

    // ==================== 反馈处理 ====================
    function handleFeedback(convId, feedbackVal, activeBtn, otherBtn) {
        if (!convId) return;

        activeBtn.classList.add(
            feedbackVal === 1 ? "active-like" : "active-dislike"
        );
        otherBtn.classList.remove("active-like", "active-dislike");

        fetch(`${API_BASE}/feedback`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                conversation_id: parseInt(convId),
                feedback: feedbackVal,
            }),
        }).catch((err) => console.error("反馈失败:", err));
    }

    // ==================== API 调用 ====================
    /**
     * 发送消息到后端
     */
    async function sendMessage(question) {
        if (isLoading) return;
        if (!question.trim()) return;

        isLoading = true;

        // 隐藏欢迎信息
        if (welcomeMessage) {
            welcomeMessage.style.display = "none";
        }

        // 显示用户消息
        addUserMessage(question);
        userInput.value = "";
        autoResizeInput();

        // 显示加载动画
        typingIndicator.style.display = "flex";
        scrollToBottom();

        try {
            const response = await fetch(`${API_BASE}/chat`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    question: question,
                    session_id: sessionId,
                }),
            });

            const data = await response.json();

            // 隐藏加载动画
            typingIndicator.style.display = "none";

            if (data.answer) {
                addBotMessage(data.answer, data.intent, data.confidence);
            } else if (data.error) {
                addBotMessage("抱歉，出现了一些问题：" + data.error);
            }
        } catch (err) {
            typingIndicator.style.display = "none";
            console.error("请求失败:", err);
            addBotMessage("网络连接失败，请检查网络后重试。");
            setOfflineStatus();
            shakeElement(sendBtn);
        } finally {
            isLoading = false;
        }
    }

    /**
     * 加载历史记录
     */
    async function loadHistory() {
        if (!sessionId) return;

        try {
            const response = await fetch(
                `${API_BASE}/history?session_id=${sessionId}`
            );
            const data = await response.json();

            if (data.history && data.history.length > 0) {
                welcomeMessage.style.display = "none";

                // 按时间正序显示
                const reversed = [...data.history].reverse();
                reversed.forEach((item) => {
                    addUserMessage(item.user);
                    addBotMessage(item.bot, item.intent, item.confidence, item.id);
                });
            }
        } catch (err) {
            console.error("加载历史失败:", err);
        }
    }

    // ==================== 健康检查 ====================
    function checkHealth() {
        fetch(`${API_BASE}/health`)
            .then((res) => res.json())
            .then((data) => {
                if (data.status === "ok") {
                    setOnlineStatus();
                } else {
                    setOfflineStatus();
                }
            })
            .catch(() => setOfflineStatus());
    }

    function setOnlineStatus() {
        statusIndicator.classList.remove("offline");
        statusText.textContent = "在线";
    }

    function setOfflineStatus() {
        statusIndicator.classList.add("offline");
        statusText.textContent = "离线";
    }

    // ==================== 输入框自适应高度 ====================
    function autoResizeInput() {
        userInput.style.height = "auto";
        userInput.style.height = Math.min(userInput.scrollHeight, 120) + "px";
    }

    // ==================== 交互增强 ====================
    /**
     * 按钮涟漪效果
     */
    function createRipple(e, el) {
        const ripple = document.createElement("span");
        const rect = el.getBoundingClientRect();
        const size = Math.max(rect.width, rect.height);
        ripple.style.cssText = "position:absolute;border-radius:50%;width:" + size + "px;height:" + size + "px;left:" + (e.clientX - rect.left - size / 2) + "px;top:" + (e.clientY - rect.top - size / 2) + "px;background:rgba(255,255,255,0.3);transform:scale(0);animation:rippleOut .5s ease-out forwards;pointer-events:none";
        el.style.position = el.style.position || "relative";
        el.style.overflow = "hidden";
        el.appendChild(ripple);
        ripple.addEventListener("animationend", function() { ripple.remove(); });
    }

    // 注入涟漪 keyframes
    if (!document.getElementById("ripple-style")) {
        var rs = document.createElement("style"); rs.id = "ripple-style";
        rs.textContent = "@keyframes rippleOut{to{transform:scale(4);opacity:0}}";
        document.head.appendChild(rs);
    }

    /**
     * 元素震动动画（错误反馈）
     */
    function shakeElement(el) {
        el.style.animation = "none"; el.offsetHeight;
        el.style.animation = "shake .5s ease-in-out";
        el.addEventListener("animationend", function() { el.style.animation = ""; }, { once: true });
    }

    // 注入 shake keyframes
    if (!document.getElementById("shake-style")) {
        var ss = document.createElement("style"); ss.id = "shake-style";
        ss.textContent = "@keyframes shake{0%,100%{transform:translateX(0)}20%{transform:translateX(-6px)}40%{transform:translateX(6px)}60%{transform:translateX(-4px)}80%{transform:translateX(4px)}}";
        document.head.appendChild(ss);
    }

    // ==================== 事件绑定 ====================
    // 发送按钮
    sendBtn.addEventListener("click", (e) => {
        const text = userInput.value.trim();
        if (text) {
            createRipple(e, sendBtn);
            sendMessage(text);
        }
    });

    // 回车发送（Shift+Enter 换行）
    userInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            const text = userInput.value.trim();
            if (text) sendMessage(text);
        }
    });

    // 输入框自动调整高度
    userInput.addEventListener("input", autoResizeInput);

    // 快捷提问按钮
    $$(".quick-chip").forEach((btn) => {
        btn.addEventListener("click", (e) => {
            const question = btn.getAttribute("data-question");
            if (question) {
                createRipple(e, btn);
                sendMessage(question);
            }
        });
    });

    // ==================== 初始化 ====================
    function init() {
        initSession();
        checkHealth();
        loadHistory();

        // 定时健康检查（每30秒）
        setInterval(checkHealth, 30000);

        userInput.focus();
        console.log("🐍 Py 芯智语 前端初始化完成");
    }

    // DOM 加载完成后初始化
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
