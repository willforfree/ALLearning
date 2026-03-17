"""
HLRAG FastAPI HTTP 服务入口
提供 /chat、/ingest、/graph、/books 端点
"""
from __future__ import annotations
import logging
import os
import sys

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(__file__))

from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("hlrag")

# ─────────────────────────────────────────────────────────────────────────────
# 请求 / 响应模型
# ─────────────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str = Field(..., description="用户问题", min_length=1)


class ChatResponse(BaseModel):
    answer: str
    source_books: list[str] = []
    graph_used: bool = False


class IngestRequest(BaseModel):
    title: str = Field(..., description="书籍名称")
    url: Optional[str] = Field(default=None, description="可选：自定义书籍来源URL")


class IngestResponse(BaseModel):
    success: bool
    message: str
    title: str
    characters_extracted: int = 0
    relationships_extracted: int = 0


class GraphResponse(BaseModel):
    character: str
    results: list[dict]


class StatsResponse(BaseModel):
    neo4j: dict
    chroma: dict


# ─────────────────────────────────────────────────────────────────────────────
# 应用生命周期
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动时预加载工作流和客户端"""
    logger.info("HLRAG 服务启动中...")
    try:
        from graph.workflow import get_workflow
        get_workflow()
        logger.info("LangGraph 工作流加载完成")
    except Exception as e:
        logger.warning(f"工作流预加载失败（将在首次请求时加载）: {e}")
    yield
    logger.info("HLRAG 服务关闭")


app = FastAPI(
    title="HLRAG - 历史故事书籍 RAG 系统",
    description="基于 LangGraph + Neo4j + Chroma 的历史人物知识图谱问答系统",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# 端点实现
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """健康检查"""
    return {"status": "ok", "service": "HLRAG"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    用户问答主入口
    自动识别意图 → 拉取缺失书籍 → 双路检索 → 生成答案
    """
    from graph.workflow import get_workflow
    from models.schemas import AgentState

    logger.info(f"[/chat] 收到问题: {request.query}")
    wf = get_workflow()

    initial_state = AgentState(user_query=request.query)
    try:
        final_state: AgentState = wf.invoke(initial_state)
    except Exception as e:
        logger.error(f"工作流执行失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    source_books = []
    if final_state.retrieval_context:
        source_books = final_state.retrieval_context.source_books

    return ChatResponse(
        answer=final_state.final_answer or "未能生成答案，请检查书籍是否已入库。",
        source_books=source_books,
        graph_used=bool(
            final_state.retrieval_context
            and final_state.retrieval_context.graph_results
        ),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest_book(request: IngestRequest):
    """
    主动新增书籍
    触发：书籍拉取 → 人物提取 → 图谱构建
    """
    from graph.workflow import get_workflow
    from models.schemas import AgentState, QueryIntent

    logger.info(f"[/ingest] 新增书籍: {request.title}, URL: {request.url}")
    wf = get_workflow()

    initial_state = AgentState(
        user_query=f"新增书籍：{request.title}",
        intent=QueryIntent.INGEST,
        target_books=[request.title],
        books_to_fetch=[request.title],
        ingest_url=request.url,
    )

    try:
        final_state: AgentState = wf.invoke(initial_state)
    except Exception as e:
        logger.error(f"书籍入库失败: {e}", exc_info=True)
        return IngestResponse(success=False, message=str(e), title=request.title)

    char_count = len(final_state.extracted_characters)
    rel_count = len(final_state.extracted_relationships)

    return IngestResponse(
        success=final_state.graph_updated,
        message=f"书籍《{request.title}》入库{'成功' if final_state.graph_updated else '失败'}",
        title=request.title,
        characters_extracted=char_count,
        relationships_extracted=rel_count,
    )


@app.get("/graph/{character_name}", response_model=GraphResponse)
def get_character_graph(character_name: str, depth: int = 2):
    """
    查询某人物的关系子图
    depth: 关系深度（1~3）
    """
    from tools.neo4j_client import get_neo4j_client

    logger.info(f"[/graph] 查询人物: {character_name}, depth={depth}")
    try:
        client = get_neo4j_client()
        result = client.query_relations(character_name, depth=min(depth, 3))
        return GraphResponse(character=character_name, results=result.get("results", []))
    except Exception as e:
        logger.error(f"图谱查询失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/{character_a}/path/{character_b}")
def get_path(character_a: str, character_b: str):
    """查询两个人物之间的最短关系路径"""
    from tools.neo4j_client import get_neo4j_client

    try:
        client = get_neo4j_client()
        path = client.find_shortest_path(character_a, character_b)
        return {"from": character_a, "to": character_b, "paths": path}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/books")
def list_books():
    """列出已入库的书籍"""
    from tools.chroma_client import get_chroma_client
    from tools.neo4j_client import get_neo4j_client

    try:
        chroma_books = get_chroma_client().list_books()
        neo4j_books = get_neo4j_client().list_books()
        all_books = sorted(set(chroma_books + neo4j_books))
        return {
            "books": all_books,
            "total": len(all_books),
            "chroma": chroma_books,
            "neo4j": neo4j_books,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
def get_stats():
    """获取系统统计信息"""
    from tools.chroma_client import get_chroma_client
    from tools.neo4j_client import get_neo4j_client

    try:
        neo4j_stats = get_neo4j_client().get_stats()
        chroma_stats = get_chroma_client().get_stats()
        return StatsResponse(neo4j=neo4j_stats, chroma=chroma_stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 本地启动
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
