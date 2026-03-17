"""
知识图谱构建节点
将提取的人物和关系批量写入 Neo4j
"""
from __future__ import annotations
import logging
from models.schemas import AgentState
from tools.neo4j_client import get_neo4j_client

logger = logging.getLogger(__name__)


def graph_builder(state: AgentState) -> dict:
    """将提取的人物和关系写入 Neo4j 图谱"""
    characters = state.extracted_characters
    relationships = state.extracted_relationships

    if not characters and not relationships:
        logger.info("图谱构建: 无新数据，跳过")
        return {"graph_updated": False}

    try:
        client = get_neo4j_client()

        # 按书籍分组写入
        book_groups: dict[str, list] = {}
        for c in characters:
            for book in c.source_books:
                book_groups.setdefault(book, []).append(c)

        total_chars = 0
        total_rels = 0

        # 写入所有涉及书籍的人物和关系
        processed_books = set()
        for book_title, chars in book_groups.items():
            if book_title in processed_books:
                continue
            book_rels = [r for r in relationships if r.source_book == book_title]
            stats = client.upsert_characters_and_relationships(chars, book_rels, book_title)
            total_chars += stats["characters"]
            total_rels += stats["relationships"]
            processed_books.add(book_title)

        # 若有关系的书籍未在人物分组中，也写入
        for r in relationships:
            if r.source_book not in processed_books:
                stats = client.upsert_characters_and_relationships([], [r], r.source_book)
                total_rels += stats["relationships"]

        logger.info(f"图谱构建完成: 共写入 {total_chars} 个人物, {total_rels} 条关系")
        graph_stats = client.get_stats()
        logger.info(f"图谱当前统计: {graph_stats}")

        return {"graph_updated": True}

    except Exception as e:
        logger.error(f"图谱构建失败: {e}")
        return {"graph_updated": False, "error": str(e)}
