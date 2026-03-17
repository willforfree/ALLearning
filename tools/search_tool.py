"""
搜索工具：通过 Bing Search API 发现书籍来源
"""
from __future__ import annotations
import os
import logging
import httpx
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


async def bing_search_book_url(title: str) -> str | None:
    """用 Bing 搜索书名，返回最可信的来源 URL"""
    api_key = os.getenv("BING_SEARCH_API_KEY", "")
    endpoint = os.getenv("BING_SEARCH_ENDPOINT", "https://api.bing.microsoft.com/v7.0/search")

    if not api_key:
        logger.warning("未配置 BING_SEARCH_API_KEY，跳过 Bing 搜索")
        return None

    query = f"{title} 全文 site:ctext.org OR site:gushiwen.cn"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                endpoint,
                params={"q": query, "count": 5, "mkt": "zh-CN"},
                headers={"Ocp-Apim-Subscription-Key": api_key},
            )
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("webPages", {}).get("value", []):
                url = item.get("url", "")
                if "ctext.org" in url or "gushiwen" in url:
                    logger.info(f"Bing 搜索: 找到 '{title}' 的来源: {url}")
                    return url
    except Exception as e:
        logger.warning(f"Bing 搜索失败: {e}")
    return None
