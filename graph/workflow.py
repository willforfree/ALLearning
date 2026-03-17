"""
LangGraph 工作流定义
五节点状态图：意图路由 → 书籍拉取 → 人物提取 → 图谱构建 → RAG 查询
"""
from __future__ import annotations
import logging
from langgraph.graph import StateGraph, START, END
from models.schemas import AgentState, QueryIntent
from agents.intent_router import intent_router
from agents.book_fetcher import book_fetcher
from agents.character_extractor import character_extractor
from agents.graph_builder import graph_builder
from agents.rag_querier import rag_querier

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 条件路由函数
# ─────────────────────────────────────────────────────────────────────────────

def route_after_intent(state: AgentState) -> str:
    """意图路由后的分支"""
    if state.books_to_fetch:
        # 有缺失书籍 → 先拉取
        logger.info(f"路由: 需要拉取书籍 {state.books_to_fetch}")
        return "book_fetcher"
    if state.intent == QueryIntent.INGEST:
        # 主动入库指令，目标书籍也需拉取
        if state.target_books:
            return "book_fetcher"
    # 直接进入 RAG 查询
    return "rag_querier"


def route_after_rag(state: AgentState) -> str:
    """RAG 查询后：如果发现缺书需要重试"""
    if state.needs_retry and state.books_to_fetch:
        logger.info(f"RAG 触发重拉取: {state.books_to_fetch}")
        return "book_fetcher"
    return END


def route_after_graph_build(state: AgentState) -> str:
    """图谱构建完成后：如果是问答意图则进入 RAG，否则结束"""
    if state.intent in (QueryIntent.QA, QueryIntent.GRAPH_ANALYSIS):
        return "rag_querier"
    return END


# ─────────────────────────────────────────────────────────────────────────────
# 构建状态图
# ─────────────────────────────────────────────────────────────────────────────

def build_workflow() -> StateGraph:
    """构建并编译 HLRAG 工作流"""
    builder = StateGraph(AgentState)

    # 注册节点
    builder.add_node("intent_router", intent_router)
    builder.add_node("book_fetcher", book_fetcher)
    builder.add_node("character_extractor", character_extractor)
    builder.add_node("graph_builder", graph_builder)
    builder.add_node("rag_querier", rag_querier)

    # 入口
    builder.add_edge(START, "intent_router")

    # 意图路由后的条件边
    builder.add_conditional_edges(
        "intent_router",
        route_after_intent,
        {
            "book_fetcher": "book_fetcher",
            "rag_querier": "rag_querier",
        },
    )

    # 书籍拉取完成 → 人物提取
    builder.add_edge("book_fetcher", "character_extractor")

    # 人物提取完成 → 图谱构建
    builder.add_edge("character_extractor", "graph_builder")

    # 图谱构建完成后的条件边
    builder.add_conditional_edges(
        "graph_builder",
        route_after_graph_build,
        {
            "rag_querier": "rag_querier",
            END: END,
        },
    )

    # RAG 查询后的条件边（可能触发重拉取）
    builder.add_conditional_edges(
        "rag_querier",
        route_after_rag,
        {
            "book_fetcher": "book_fetcher",
            END: END,
        },
    )

    return builder.compile()


# 模块级单例
_workflow = None


def get_workflow():
    global _workflow
    if _workflow is None:
        _workflow = build_workflow()
        logger.info("HLRAG 工作流编译完成")
    return _workflow
