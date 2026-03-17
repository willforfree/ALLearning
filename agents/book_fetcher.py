"""
书籍拉取节点
检查本地缓存 → CTEXT API → 古诗文网 → Bing 搜索 → 自定义URL
"""
from __future__ import annotations
import os
import asyncio
import logging
from models.schemas import AgentState, Book, BookStatus
from tools.web_scraper import (
    fetch_from_ctext,
    fetch_from_gushiwen,
    fetch_from_url,
    search_bing_for_book,
)
from tools.search_tool import bing_search_book_url

logger = logging.getLogger(__name__)

_BOOKS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "books")


def _local_path(title: str) -> str:
    return os.path.join(_BOOKS_DIR, f"{title}.txt")


def _check_local(title: str) -> str | None:
    """检查本地缓存"""
    path = _local_path(title)
    if os.path.exists(path) and os.path.getsize(path) > 100:
        with open(path, encoding="utf-8") as f:
            return f.read()
    return None


def _save_local(title: str, text: str):
    os.makedirs(_BOOKS_DIR, exist_ok=True)
    with open(_local_path(title), "w", encoding="utf-8") as f:
        f.write(text)
    logger.info(f"书籍缓存已保存: {_local_path(title)}")


async def _fetch_one_book(title: str, custom_url: str | None = None) -> Book | None:
    """尝试各种来源拉取单本书籍"""
    # 1. 本地缓存
    text = _check_local(title)
    if text:
        logger.info(f"《{title}》从本地缓存加载")
        return Book(
            title=title,
            local_path=_local_path(title),
            status=BookStatus.FETCHED,
        )

    # 2. 自定义 URL
    if custom_url:
        text = await fetch_from_url(custom_url)
        if text:
            _save_local(title, text)
            return Book(title=title, source_url=custom_url, local_path=_local_path(title), status=BookStatus.FETCHED)

    # 3. CTEXT API
    text = await fetch_from_ctext(title)
    if text:
        _save_local(title, text)
        return Book(title=title, source_url="ctext.org", local_path=_local_path(title), status=BookStatus.FETCHED)

    # 4. 古诗文网
    text = await fetch_from_gushiwen(title)
    if text:
        _save_local(title, text)
        return Book(title=title, source_url="gushiwen.cn", local_path=_local_path(title), status=BookStatus.FETCHED)

    # 5. Bing 搜索发现后再抓取
    url = await bing_search_book_url(title)
    if url:
        text = await fetch_from_url(url)
        if text:
            _save_local(title, text)
            return Book(title=title, source_url=url, local_path=_local_path(title), status=BookStatus.FETCHED)

    logger.error(f"《{title}》所有来源均拉取失败")
    return None


def book_fetcher(state: AgentState) -> dict:
    """书籍拉取节点（同步包装异步逻辑）"""
    titles_to_fetch = state.books_to_fetch or state.target_books
    if not titles_to_fetch:
        return {"fetched_books": [], "books_to_fetch": []}

    async def fetch_all():
        tasks = [
            _fetch_one_book(title, state.ingest_url if i == 0 else None)
            for i, title in enumerate(titles_to_fetch)
        ]
        return await asyncio.gather(*tasks)

    results = asyncio.run(fetch_all())
    fetched = [b for b in results if b is not None]
    failed = [titles_to_fetch[i] for i, b in enumerate(results) if b is None]

    if failed:
        logger.warning(f"以下书籍拉取失败: {failed}")

    return {
        "fetched_books": fetched,
        "books_to_fetch": [],
    }
