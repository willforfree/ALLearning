"""
HLRAG 集成测试与单元测试
运行方式：pytest tests/ -v
"""
from __future__ import annotations
import sys
import os
import pytest

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ─────────────────────────────────────────────────────────────────────────────
# 工具层单元测试
# ─────────────────────────────────────────────────────────────────────────────

class TestTextChunker:
    """文本分块测试"""

    def test_chapter_split(self):
        from tools.text_chunker import chunk_book
        text = "第一回 桃园结义\n刘备、关羽、张飞三人...\n第二回 官渡之战\n曹操大败袁绍..."
        chunks = chunk_book(text, "三国演义")
        assert len(chunks) >= 2
        assert chunks[0]["book"] == "三国演义"
        assert "第一回" in chunks[0]["title"] or "第一回" in chunks[0]["content"]

    def test_sliding_window_fallback(self):
        from tools.text_chunker import chunk_book
        text = "这是一段没有章节标题的历史文本。" * 500
        chunks = chunk_book(text, "测试书籍")
        assert len(chunks) >= 1
        assert all(c["book"] == "测试书籍" for c in chunks)

    def test_empty_text(self):
        from tools.text_chunker import chunk_book
        chunks = chunk_book("", "空书籍")
        assert isinstance(chunks, list)


class TestDataModels:
    """数据模型测试"""

    def test_character_model(self):
        from models.schemas import Character
        c = Character(name="诸葛亮", aliases=["孔明", "卧龙"], dynasty="三国", role="军师")
        assert c.name == "诸葛亮"
        assert "孔明" in c.aliases

    def test_relationship_model(self):
        from models.schemas import Relationship, RelationType
        r = Relationship(
            source="刘备", target="诸葛亮",
            relation_type=RelationType.RULES_OVER,
            confidence=0.99,
            source_book="三国演义"
        )
        assert r.source == "刘备"
        assert r.relation_type == RelationType.RULES_OVER

    def test_agent_state_default(self):
        from models.schemas import AgentState
        state = AgentState(user_query="测试问题")
        assert state.user_query == "测试问题"
        assert state.target_books == []
        assert state.graph_updated is False


class TestModelFactory:
    """模型工厂测试（不调用真实API）"""

    def test_llm_local_mode(self, monkeypatch):
        monkeypatch.setenv("MODEL_MODE", "local")
        from config import model_factory
        # 重新导入以触发环境变量读取
        import importlib
        importlib.reload(model_factory)
        llm = model_factory.get_llm()
        assert llm is not None

    def test_llm_azure_mode(self, monkeypatch):
        monkeypatch.setenv("MODEL_MODE", "azure")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "fake-key")
        monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
        from config import model_factory
        import importlib
        importlib.reload(model_factory)
        llm = model_factory.get_llm()
        assert llm is not None


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI 端点测试（mock 工作流）
# ─────────────────────────────────────────────────────────────────────────────

class TestAPIEndpoints:
    """FastAPI 端点测试（使用 TestClient，mock 图谱和向量库）"""

    @pytest.fixture
    def client(self, monkeypatch):
        """创建测试客户端，mock 所有外部依赖"""
        from models.schemas import AgentState, RetrievalContext

        # Mock Neo4j client
        class MockNeo4j:
            def get_stats(self): return {"characters": 10, "books": 2, "relationships": 20}
            def list_books(self): return ["三国演义"]
            def query_relations(self, name, depth=2): return {"query": name, "results": []}
            def find_shortest_path(self, a, b): return []
            def connect(self): pass
            def close(self): pass

        # Mock Chroma client
        class MockChroma:
            def get_stats(self): return {"total_chunks": 100, "books": ["三国演义"]}
            def list_books(self): return ["三国演义"]
            def book_exists(self, title): return True
            def similarity_search(self, q, **kw): return []

        # Mock workflow
        def mock_workflow_invoke(state):
            return AgentState(
                user_query=state.user_query,
                final_answer="这是一个模拟答案：诸葛亮是刘备的军师。",
                retrieval_context=RetrievalContext(source_books=["三国演义"]),
                graph_updated=True,
            )

        mock_wf = type("MockWF", (), {"invoke": staticmethod(mock_workflow_invoke)})()

        monkeypatch.setattr("tools.neo4j_client._client", MockNeo4j())
        monkeypatch.setattr("tools.chroma_client._chroma", MockChroma())
        monkeypatch.setattr("graph.workflow._workflow", mock_wf)

        from fastapi.testclient import TestClient
        from main import app
        return TestClient(app)

    def test_health_check(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_chat_endpoint(self, client):
        resp = client.post("/chat", json={"query": "诸葛亮是谁？"})
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert len(data["answer"]) > 0

    def test_books_endpoint(self, client):
        resp = client.get("/books")
        assert resp.status_code == 200
        data = resp.json()
        assert "books" in data

    def test_stats_endpoint(self, client):
        resp = client.get("/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert "neo4j" in data
        assert "chroma" in data

    def test_chat_empty_query(self, client):
        resp = client.post("/chat", json={"query": ""})
        assert resp.status_code == 422  # Pydantic validation error
