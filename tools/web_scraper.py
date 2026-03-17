"""
网页抓取工具
支持 CTEXT API、古诗文网、通用 URL 抓取
"""
from __future__ import annotations
import os
import re
import logging
import urllib.parse
import httpx
from bs4 import BeautifulSoup
import yaml

logger = logging.getLogger(__name__)

# 加载来源配置
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "sources.yaml")
with open(_CONFIG_PATH, encoding="utf-8") as _f:
    _SOURCE_CONFIG = yaml.safe_load(_f)


def _load_ctext_book_ids() -> dict:
    return _SOURCE_CONFIG.get("ctext_book_ids", {})


async def fetch_from_ctext(title: str) -> str | None:
    """通过 CTEXT API 获取书籍全文"""
    book_ids = _load_ctext_book_ids()
    book_id = book_ids.get(title)
    if not book_id:
        logger.info(f"CTEXT: 未找到 '{title}' 的 book ID，跳过")
        return None

    base_url = _SOURCE_CONFIG["sources"]["ctext"]["base_url"]
    params = {
        "oper": "getctext",
        "book": book_id,
        "format": "text",
    }
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(base_url, params=params)
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") == "ok" and data.get("text"):
                logger.info(f"CTEXT: 成功获取 '{title}'，长度={len(data['text'])}")
                return data["text"]
            # CTEXT 也可能返回 chapters 列表
            if "chapters" in data:
                texts = []
                for ch in data["chapters"]:
                    texts.append(ch.get("title", "") + "\n" + ch.get("text", ""))
                return "\n\n".join(texts)
    except Exception as e:
        logger.warning(f"CTEXT 请求失败: {e}")
    return None


async def fetch_from_gushiwen(title: str) -> str | None:
    """从古诗文网搜索并抓取书籍正文"""
    try:
        search_url = f"https://so.gushiwen.cn/search.aspx?type=book&page=1&value={urllib.parse.quote(title)}"
        async with httpx.AsyncClient(
            timeout=30.0,
            headers={"User-Agent": "Mozilla/5.0 (compatible; HLRAG/1.0)"},
            follow_redirects=True,
        ) as client:
            resp = await client.get(search_url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            # 找到第一个匹配书籍的链接
            link = soup.select_one("div.sons a[href*='book']")
            if not link:
                return None
            book_url = "https://so.gushiwen.cn" + link["href"]
            resp2 = await client.get(book_url)
            resp2.raise_for_status()
            soup2 = BeautifulSoup(resp2.text, "lxml")
            paragraphs = soup2.select(".contson")
            if paragraphs:
                text = "\n\n".join(p.get_text(strip=True) for p in paragraphs)
                logger.info(f"古诗文网: 成功获取 '{title}'，长度={len(text)}")
                return text
    except Exception as e:
        logger.warning(f"古诗文网抓取失败: {e}")
    return None


async def fetch_from_url(url: str) -> str | None:
    """从自定义 URL 抓取正文"""
    try:
        async with httpx.AsyncClient(
            timeout=30.0,
            headers={"User-Agent": "Mozilla/5.0 (compatible; HLRAG/1.0)"},
            follow_redirects=True,
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            # 移除 script/style
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            # 清理多余空行
            text = re.sub(r"\n{3,}", "\n\n", text)
            logger.info(f"自定义URL: 成功抓取 {url}，长度={len(text)}")
            return text
    except Exception as e:
        logger.warning(f"自定义URL抓取失败 {url}: {e}")
    return None


async def search_bing_for_book(title: str, api_key: str, endpoint: str) -> str | None:
    """通过 Bing Search 发现书籍来源 URL，返回最佳 URL"""
    query = _SOURCE_CONFIG["sources"]["bing"]["query_template"].format(title=title)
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
                    logger.info(f"Bing: 发现来源 {url}")
                    return url
    except Exception as e:
        logger.warning(f"Bing Search 失败: {e}")
    return None
