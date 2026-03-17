"""
文本分块工具
优先按章节标题分割；无章节标题时使用滑动窗口分块
"""
from __future__ import annotations
import re
import os
import yaml
import logging

logger = logging.getLogger(__name__)

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "sources.yaml")
with open(_CONFIG_PATH, encoding="utf-8") as _f:
    _CHUNK_CFG = yaml.safe_load(_f).get("chunking", {})

CHAPTER_PATTERN = re.compile(
    _CHUNK_CFG.get("chapter_pattern", r"第[零一二三四五六七八九十百千\d]+[回章节卷]")
)
FALLBACK_CHUNK_SIZE = _CHUNK_CFG.get("fallback_chunk_size", 3000)  # 字符数
CHUNK_OVERLAP = _CHUNK_CFG.get("chunk_overlap", 500)


def split_by_chapter(text: str) -> list[dict]:
    """
    按章节标题分割文本
    返回 [{"title": "第一回 XXX", "content": "..."}]
    """
    parts = CHAPTER_PATTERN.split(text)
    titles = CHAPTER_PATTERN.findall(text)

    if len(titles) == 0:
        return []

    chunks = []
    # parts[0] 是第一章之前的序言（可能为空）
    for i, title in enumerate(titles):
        content = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if content:
            chunks.append({"title": title, "content": content})

    logger.info(f"章节分块: 共 {len(chunks)} 章")
    return chunks


def split_by_sliding_window(
    text: str,
    chunk_size: int = FALLBACK_CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    滑动窗口分块（后备方案）
    返回 [{"title": "第N块", "content": "..."}]
    """
    chunks = []
    step = chunk_size - overlap
    for i, start in enumerate(range(0, len(text), step)):
        chunk = text[start : start + chunk_size]
        if chunk.strip():
            chunks.append({"title": f"第{i + 1}块", "content": chunk})
    logger.info(f"滑动窗口分块: 共 {len(chunks)} 块")
    return chunks


def chunk_book(text: str, book_title: str = "") -> list[dict]:
    """
    主分块入口：优先章节分块，失败则滑动窗口
    返回 [{"title": str, "content": str, "book": str}]
    """
    chunks = split_by_chapter(text)
    if not chunks:
        logger.info(f"'{book_title}' 未检测到章节标题，使用滑动窗口分块")
        chunks = split_by_sliding_window(text)
    for ch in chunks:
        ch["book"] = book_title
    return chunks
