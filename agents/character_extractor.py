"""
人物提取节点
对书籍文本分块，并行调用 LLM 提取人物属性与关系，Fan-in 去重合并
"""
from __future__ import annotations
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from models.schemas import AgentState, Character, Relationship, ExtractionResult, RelationType
from models.schemas import Book, BookStatus
from tools.text_chunker import chunk_book
from tools.chroma_client import get_chroma_client
from config.model_factory import get_llm

logger = logging.getLogger(__name__)

_EXTRACT_PROMPT = """你是一个专精中国历史文学的信息提取专家。
请从以下文本中提取所有明确出现的历史人物及其相互关系。

要求：
1. 只提取文中明确出现的人物，不要推断或补充
2. 关系类型只能是：盟友、敌对、父子、师徒、君臣、夫妻、兄弟姐妹、其他关系
3. 人物名使用最常用的名称（如：诸葛亮，而非孔明）
4. confidence 为 0.0~1.0 的置信度

请以如下 JSON 格式返回（不要有多余文字）：
{{
  "characters": [
    {{
      "name": "人物名",
      "aliases": ["别名1", "字号等"],
      "dynasty": "朝代",
      "role": "主要身份",
      "personality_tags": ["标签1"],
      "source_books": ["{book_title}"]
    }}
  ],
  "relationships": [
    {{
      "source": "人物A",
      "target": "人物B",
      "relation_type": "君臣",
      "confidence": 0.95,
      "source_book": "{book_title}",
      "description": "简短描述"
    }}
  ]
}}

书籍：《{book_title}》
章节：{chapter_title}
文本内容：
{content}
"""

_VALID_REL_TYPES = {rt.value for rt in RelationType}


def _extract_chunk(chunk: dict, llm) -> ExtractionResult:
    """提取单个文本块的人物和关系"""
    prompt = _EXTRACT_PROMPT.format(
        book_title=chunk["book"],
        chapter_title=chunk.get("title", ""),
        content=chunk["content"][:4000],  # 限制单块长度
    )
    try:
        response = llm.invoke(prompt)
        content = response.content.strip()
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            return ExtractionResult()
        data = json.loads(match.group())

        characters = []
        for c in data.get("characters", []):
            try:
                characters.append(Character(**c))
            except Exception:
                pass

        relationships = []
        for r in data.get("relationships", []):
            try:
                rel_type_val = r.get("relation_type", "其他关系")
                if rel_type_val not in _VALID_REL_TYPES:
                    rel_type_val = "其他关系"
                r["relation_type"] = RelationType(rel_type_val)
                relationships.append(Relationship(**r))
            except Exception:
                pass

        return ExtractionResult(characters=characters, relationships=relationships)
    except Exception as e:
        logger.warning(f"提取失败（章节：{chunk.get('title')}）: {e}")
        return ExtractionResult()


def _merge_characters(all_chars: list[Character]) -> list[Character]:
    """按 name 去重合并（合并 aliases, tags, source_books）"""
    merged: dict[str, Character] = {}
    for c in all_chars:
        key = c.name
        if key in merged:
            existing = merged[key]
            existing.aliases = list(set(existing.aliases + c.aliases))
            existing.personality_tags = list(set(existing.personality_tags + c.personality_tags))
            existing.source_books = list(set(existing.source_books + c.source_books))
            if not existing.dynasty and c.dynasty:
                existing.dynasty = c.dynasty
            if not existing.role and c.role:
                existing.role = c.role
        else:
            merged[key] = c.model_copy()
    return list(merged.values())


def _merge_relationships(all_rels: list[Relationship]) -> list[Relationship]:
    """按 (source, target, type) 去重，保留最高 confidence"""
    merged: dict[tuple, Relationship] = {}
    for r in all_rels:
        key = (r.source, r.target, r.relation_type.value)
        if key in merged:
            if r.confidence > merged[key].confidence:
                merged[key] = r
        else:
            merged[key] = r
    return list(merged.values())


def character_extractor(state: AgentState) -> dict:
    """人物提取节点：分块 → 并行提取 → 合并 → 写入 Chroma"""
    fetched_books: list[Book] = state.fetched_books
    if not fetched_books:
        return {"extracted_characters": [], "extracted_relationships": []}

    llm = get_llm()
    chroma = get_chroma_client()

    all_characters: list[Character] = []
    all_relationships: list[Relationship] = []

    for book in fetched_books:
        if not book.local_path:
            continue
        try:
            with open(book.local_path, encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            logger.warning(f"读取书籍文件失败 {book.local_path}: {e}")
            continue

        chunks = chunk_book(text, book.title)
        logger.info(f"《{book.title}》: {len(chunks)} 个分块，开始并行提取")

        # 写入 Chroma（异步转同步）
        chroma.add_chunks(book.title, chunks)

        # Fan-out 并行提取（线程池）
        book_chars: list[Character] = []
        book_rels: list[Relationship] = []

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(_extract_chunk, chunk, llm): chunk for chunk in chunks}
            for future in as_completed(futures):
                result: ExtractionResult = future.result()
                book_chars.extend(result.characters)
                book_rels.extend(result.relationships)

        logger.info(
            f"《{book.title}》提取完成: {len(book_chars)} 个人物, {len(book_rels)} 条关系"
        )
        all_characters.extend(book_chars)
        all_relationships.extend(book_rels)

    # Fan-in 去重合并
    merged_chars = _merge_characters(all_characters)
    merged_rels = _merge_relationships(all_relationships)

    logger.info(f"合并后: {len(merged_chars)} 个人物, {len(merged_rels)} 条关系")

    return {
        "extracted_characters": merged_chars,
        "extracted_relationships": merged_rels,
    }
