"""
HLRAG 数据模型定义
所有 Pydantic 模型，用于结构化输出、Neo4j 映射、LangGraph 状态管理
"""
from __future__ import annotations
from enum import Enum
from typing import Annotated, Any, Optional
from pydantic import BaseModel, ConfigDict, Field
from langgraph.graph.message import add_messages


# ---------------------------------------------------------------------------
# 枚举类型
# ---------------------------------------------------------------------------

class RelationType(str, Enum):
    ALLY_OF = "盟友"
    ENEMY_OF = "敌对"
    FATHER_OF = "父子"
    TEACHER_OF = "师徒"
    RULES_OVER = "君臣"
    MARRIED_TO = "夫妻"
    SIBLING_OF = "兄弟姐妹"
    RELATED_TO = "其他关系"


class BookStatus(str, Enum):
    PENDING = "pending"
    FETCHED = "fetched"
    PROCESSED = "processed"


class ModelMode(str, Enum):
    AZURE = "azure"
    LOCAL = "local"


class QueryIntent(str, Enum):
    QA = "qa"                   # 问答查询
    INGEST = "ingest"           # 新增书籍
    GRAPH_ANALYSIS = "graph"    # 图谱分析


# ---------------------------------------------------------------------------
# 核心数据模型
# ---------------------------------------------------------------------------

class Character(BaseModel):
    """历史人物节点"""
    name: str = Field(description="人物主名（规范化）")
    aliases: list[str] = Field(default_factory=list, description="别名、字、号、庙号等")
    dynasty: Optional[str] = Field(default=None, description="所处朝代")
    role: Optional[str] = Field(default=None, description="主要身份（如：武将、谋士、皇帝）")
    personality_tags: list[str] = Field(default_factory=list, description="性格/特征标签")
    source_books: list[str] = Field(default_factory=list, description="出自哪些书籍")


class Relationship(BaseModel):
    """人物关系边"""
    source: str = Field(description="关系来源人物名")
    target: str = Field(description="关系目标人物名")
    relation_type: RelationType = Field(description="关系类型")
    confidence: float = Field(default=0.9, ge=0.0, le=1.0, description="置信度")
    source_book: str = Field(description="关系出处书籍")
    description: Optional[str] = Field(default=None, description="关系描述（可选）")


class Book(BaseModel):
    """书籍元信息"""
    title: str = Field(description="书籍名称")
    author: Optional[str] = Field(default=None, description="作者")
    dynasty: Optional[str] = Field(default=None, description="成书朝代")
    source_url: Optional[str] = Field(default=None, description="网络来源URL")
    local_path: Optional[str] = Field(default=None, description="本地缓存路径")
    status: BookStatus = Field(default=BookStatus.PENDING, description="处理状态")


class ExtractionResult(BaseModel):
    """单个文本块的提取结果（用于 LLM 结构化输出）"""
    characters: list[Character] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)


class RetrievalContext(BaseModel):
    """双路检索结果"""
    vector_results: list[dict] = Field(default_factory=list, description="Chroma 检索的原文段落")
    graph_results: list[dict] = Field(default_factory=list, description="Neo4j 图谱查询结果")
    source_books: list[str] = Field(default_factory=list, description="涉及书籍")


# ---------------------------------------------------------------------------
# LangGraph 全局状态
# ---------------------------------------------------------------------------

class AgentState(BaseModel):
    """LangGraph 工作流全局状态（贯穿所有节点）"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # 用户输入
    user_query: str = Field(default="", description="用户原始问题")

    # 意图识别
    intent: Optional[QueryIntent] = Field(default=None, description="识别出的意图")
    target_books: list[str] = Field(default_factory=list, description="问题/指令涉及的书籍列表")
    ingest_url: Optional[str] = Field(default=None, description="用户提供的自定义书籍 URL")

    # 书籍处理状态
    books_to_fetch: list[str] = Field(default_factory=list, description="待拉取书籍")
    fetched_books: list[Book] = Field(default_factory=list, description="已拉取书籍")

    # 提取结果
    extracted_characters: list[Character] = Field(default_factory=list, description="提取的人物列表")
    extracted_relationships: list[Relationship] = Field(default_factory=list, description="提取的关系列表")

    # 图谱状态
    graph_updated: bool = Field(default=False, description="图谱是否已更新")

    # 检索结果
    retrieval_context: Optional[RetrievalContext] = Field(default=None)

    # 最终答案
    final_answer: str = Field(default="", description="LLM 生成的最终答案")

    # 错误信息
    error: Optional[str] = Field(default=None, description="错误信息（如有）")

    # 需要重试
    needs_retry: bool = Field(default=False, description="检索时发现缺书，是否需要先拉取后重试")
