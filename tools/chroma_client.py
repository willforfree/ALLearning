"""
Chroma 向量数据库客户端
持久化存储书籍段落向量，支持按书名过滤的语义检索
"""
from __future__ import annotations
import os
import logging
from typing import Any
import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv
from config.model_factory import get_embeddings

load_dotenv()
logger = logging.getLogger(__name__)

_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
_GLOBAL_COLLECTION = "hlrag_books"


class ChromaClient:
    """Chroma 向量库封装"""

    def __init__(self, persist_dir: str = _PERSIST_DIR):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._embeddings = get_embeddings()
        logger.info(f"Chroma 初始化完成，持久化目录: {persist_dir}")

    def _get_store(self, collection_name: str = _GLOBAL_COLLECTION) -> Chroma:
        """获取或创建 LangChain Chroma 实例"""
        return Chroma(
            client=self._client,
            collection_name=collection_name,
            embedding_function=self._embeddings,
        )

    # ─────────────────────────────────────────────────────────────
    # 写入
    # ─────────────────────────────────────────────────────────────

    def add_chunks(self, book_title: str, chunks: list[dict]) -> int:
        """
        将书籍分块写入 Chroma
        chunks: [{"title": "第一回...", "content": "...", "book": book_title}]
        返回写入数量
        """
        if not chunks:
            return 0

        docs = []
        for i, chunk in enumerate(chunks):
            doc = Document(
                page_content=chunk["content"],
                metadata={
                    "book": book_title,
                    "chapter_title": chunk.get("title", f"第{i+1}块"),
                    "chunk_index": i,
                },
            )
            docs.append(doc)

        store = self._get_store()
        store.add_documents(docs)
        logger.info(f"Chroma: 写入 《{book_title}》 {len(docs)} 个分块")
        return len(docs)

    # ─────────────────────────────────────────────────────────────
    # 查询
    # ─────────────────────────────────────────────────────────────

    def similarity_search(
        self,
        query: str,
        book_filter: list[str] | None = None,
        k: int = 5,
    ) -> list[dict]:
        """
        语义相似度检索
        book_filter: 限定检索的书籍列表；None 表示全库检索
        返回 [{"content": str, "book": str, "chapter_title": str, "score": float}]
        """
        store = self._get_store()

        where_filter = None
        if book_filter and len(book_filter) == 1:
            where_filter = {"book": {"$eq": book_filter[0]}}
        elif book_filter and len(book_filter) > 1:
            where_filter = {"book": {"$in": book_filter}}

        try:
            if where_filter:
                results = store.similarity_search_with_relevance_scores(
                    query, k=k, filter=where_filter
                )
            else:
                results = store.similarity_search_with_relevance_scores(query, k=k)

            return [
                {
                    "content": doc.page_content,
                    "book": doc.metadata.get("book", ""),
                    "chapter_title": doc.metadata.get("chapter_title", ""),
                    "score": float(score),
                }
                for doc, score in results
            ]
        except Exception as e:
            logger.warning(f"Chroma 检索失败: {e}")
            return []

    def book_exists(self, book_title: str) -> bool:
        """检查某书是否已有向量数据"""
        try:
            collection = self._client.get_collection(_GLOBAL_COLLECTION)
            results = collection.get(
                where={"book": {"$eq": book_title}},
                limit=1,
            )
            return len(results.get("ids", [])) > 0
        except Exception:
            return False

    def list_books(self) -> list[str]:
        """列出已入库的书籍"""
        try:
            collection = self._client.get_collection(_GLOBAL_COLLECTION)
            results = collection.get(include=["metadatas"])
            books = {m["book"] for m in results.get("metadatas", []) if "book" in m}
            return sorted(books)
        except Exception:
            return []

    def get_stats(self) -> dict:
        """获取向量库统计"""
        try:
            collection = self._client.get_collection(_GLOBAL_COLLECTION)
            count = collection.count()
            return {"total_chunks": count, "books": self.list_books()}
        except Exception:
            return {"total_chunks": 0, "books": []}

    def delete_book(self, book_title: str) -> int:
        """删除某本书的所有向量"""
        try:
            collection = self._client.get_collection(_GLOBAL_COLLECTION)
            results = collection.get(where={"book": {"$eq": book_title}})
            ids = results.get("ids", [])
            if ids:
                collection.delete(ids=ids)
                logger.info(f"Chroma: 删除 《{book_title}》 {len(ids)} 个分块")
            return len(ids)
        except Exception as e:
            logger.warning(f"删除书籍向量失败: {e}")
            return 0


# 模块级单例
_chroma: ChromaClient | None = None


def get_chroma_client() -> ChromaClient:
    global _chroma
    if _chroma is None:
        _chroma = ChromaClient()
    return _chroma
