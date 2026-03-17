"""
意图路由节点
识别用户意图（问答/新增书籍/图谱分析），提取涉及书名，决定工作流走向
"""
from __future__ import annotations
import json
import logging
import re
from models.schemas import AgentState, QueryIntent
from config.model_factory import get_llm
from tools.chroma_client import get_chroma_client

logger = logging.getLogger(__name__)

_INTENT_PROMPT = """你是一个历史书籍RAG系统的意图识别模块。
请分析用户输入，返回JSON格式：
{{
  "intent": "qa" | "ingest" | "graph",
  "books": ["书名1", "书名2"],
  "action": "一句话描述"
}}

意图说明：
- qa: 用户想查询/提问关于某本书或人物的问题
- ingest: 用户想添加一本新书到系统
- graph: 用户想分析人物关系图谱（如：某人物关系网络、两人物之间路径）

用户输入：{query}
"""


def intent_router(state: AgentState) -> dict:
    """意图路由节点：识别意图并提取书名"""
    llm = get_llm()
    prompt = _INTENT_PROMPT.format(query=state.user_query)

    try:
        response = llm.invoke(prompt)
        content = response.content.strip()
        # 提取 JSON
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            data = json.loads(match.group())
            intent_str = data.get("intent", "qa")
            books = data.get("books", [])
            intent = QueryIntent(intent_str)
        else:
            intent = QueryIntent.QA
            books = []
    except Exception as e:
        logger.warning(f"意图识别失败: {e}，默认为 qa")
        intent = QueryIntent.QA
        books = []

    # 检查哪些书本地不存在
    chroma = get_chroma_client()
    missing = [b for b in books if not chroma.book_exists(b)]
    logger.info(f"意图={intent.value}, 涉及书籍={books}, 缺失={missing}")

    return {
        "intent": intent,
        "target_books": books,
        "books_to_fetch": missing,
    }
