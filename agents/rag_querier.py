"""
RAG 查询节点
双路检索：Chroma 语义检索 + Neo4j 图谱查询 → LLM 融合生成答案
"""
from __future__ import annotations
import json
import logging
import re
from models.schemas import AgentState, RetrievalContext, QueryIntent
from tools.chroma_client import get_chroma_client
from tools.neo4j_client import get_neo4j_client
from config.model_factory import get_llm

logger = logging.getLogger(__name__)

_NER_PROMPT = """从以下问题中提取所有人物姓名，以JSON数组返回（只返回数组，不要其他文字）：
问题：{query}
示例输出：["诸葛亮", "曹操"]
若无人物则返回：[]
"""

_RAG_PROMPT = """你是一个精通中国历史文学的问答专家。请基于以下检索到的信息回答用户问题。
回答时请：
1. 优先使用原文证据支持答案
2. 引用原文时注明出处（书名+章节）
3. 结合人物关系图谱信息提供深度分析
4. 如果信息不足，请如实说明

【人物关系图谱信息】
{graph_context}

【原文检索段落】
{vector_context}

【用户问题】
{question}

请基于以上信息作出详细回答："""


def _extract_names_from_query(query: str, llm) -> list[str]:
    """从用户问题中提取人物名"""
    try:
        resp = llm.invoke(_NER_PROMPT.format(query=query))
        content = resp.content.strip()
        match = re.search(r"\[.*?\]", content, re.DOTALL)
        if match:
            return json.loads(match.group())
    except Exception as e:
        logger.warning(f"人物NER提取失败: {e}")
    return []


def _format_graph_context(graph_results: list[dict]) -> str:
    """格式化图谱查询结果为可读文本"""
    if not graph_results:
        return "暂无相关图谱数据"
    lines = []
    for item in graph_results:
        if "results" in item:
            for r in item["results"][:10]:
                lines.append(str(r))
        elif "names" in item and "rel_types" in item:
            path = " → ".join(
                f"{n}[{t}]" for n, t in zip(item["names"][:-1], item["rel_types"])
            ) + f" → {item['names'][-1]}"
            lines.append(path)
        else:
            lines.append(str(item))
    return "\n".join(lines[:20]) if lines else "暂无相关图谱数据"


def _format_vector_context(vector_results: list[dict]) -> str:
    """格式化向量检索结果为可读文本"""
    if not vector_results:
        return "暂无相关原文段落"
    parts = []
    for item in vector_results:
        book = item.get("book", "")
        chapter = item.get("chapter_title", "")
        content = item.get("content", "")[:500]
        score = item.get("score", 0)
        parts.append(f"【《{book}》{chapter}（相关度{score:.2f}）】\n{content}")
    return "\n\n".join(parts)


def rag_querier(state: AgentState) -> dict:
    """双路 RAG 查询节点"""
    query = state.user_query
    target_books = state.target_books

    llm = get_llm()
    chroma = get_chroma_client()
    neo4j = get_neo4j_client()

    # ── 检查书籍是否需要先入库 ──
    missing_books = [b for b in target_books if not chroma.book_exists(b)]
    if missing_books:
        logger.info(f"RAG查询发现缺失书籍: {missing_books}，触发拉取流程")
        return {
            "books_to_fetch": missing_books,
            "needs_retry": True,
        }

    # ── 路径1：Chroma 语义检索 ──
    book_filter = target_books if target_books else None
    vector_results = chroma.similarity_search(query, book_filter=book_filter, k=5)
    logger.info(f"Chroma 检索: {len(vector_results)} 条结果")

    # ── 路径2：Neo4j 图谱查询 ──
    graph_results = []
    try:
        # 提取人物名
        person_names = _extract_names_from_query(query, llm)
        logger.info(f"NER 提取人物: {person_names}")

        if len(person_names) >= 2:
            # 两人以上：查最短路径
            path = neo4j.find_shortest_path(person_names[0], person_names[1])
            if path:
                graph_results.extend(path)
        if person_names:
            # 单人：查一度关系
            for name in person_names[:2]:  # 最多查2个人物
                rel = neo4j.query_relations(name, depth=1)
                if rel.get("results"):
                    graph_results.append(rel)

        # 兜底：用自然语言查询图谱
        if not graph_results:
            nl_result = neo4j.natural_language_query(query)
            if nl_result:
                graph_results.append({"nl_result": nl_result})
    except Exception as e:
        logger.warning(f"Neo4j 查询失败: {e}")

    # ── 融合生成 ──
    graph_context = _format_graph_context(graph_results)
    vector_context = _format_vector_context(vector_results)

    prompt = _RAG_PROMPT.format(
        graph_context=graph_context,
        vector_context=vector_context,
        question=query,
    )

    response = llm.invoke(prompt)
    answer = response.content.strip()

    logger.info(f"RAG 查询完成，答案长度: {len(answer)}")

    retrieval_ctx = RetrievalContext(
        vector_results=vector_results,
        graph_results=graph_results,
        source_books=list({r.get("book", "") for r in vector_results if r.get("book")}),
    )

    return {
        "final_answer": answer,
        "retrieval_context": retrieval_ctx,
        "needs_retry": False,
    }
