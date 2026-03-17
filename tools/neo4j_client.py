"""
Neo4j 知识图谱客户端
封装人物节点/关系边的 CRUD，以及图谱查询操作
"""
from __future__ import annotations
import os
import json
import logging
from typing import Any
from dotenv import load_dotenv
from neo4j import GraphDatabase, Driver
from models.schemas import Character, Relationship, RelationType

load_dotenv()
logger = logging.getLogger(__name__)

# 关系类型到 Neo4j 标签的映射
_REL_LABEL_MAP = {
    RelationType.ALLY_OF.value: "ALLY_OF",
    RelationType.ENEMY_OF.value: "ENEMY_OF",
    RelationType.FATHER_OF.value: "FATHER_OF",
    RelationType.TEACHER_OF.value: "TEACHER_OF",
    RelationType.RULES_OVER.value: "RULES_OVER",
    RelationType.MARRIED_TO.value: "MARRIED_TO",
    RelationType.SIBLING_OF.value: "SIBLING_OF",
    RelationType.RELATED_TO.value: "RELATED_TO",
}


class Neo4jClient:
    """Neo4j 操作封装类"""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ):
        self._uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self._user = user or os.getenv("NEO4J_USER", "neo4j")
        self._password = password or os.getenv("NEO4J_PASSWORD", "password")
        self._driver: Driver | None = None

    def connect(self):
        """建立连接"""
        self._driver = GraphDatabase.driver(
            self._uri, auth=(self._user, self._password)
        )
        self._driver.verify_connectivity()
        logger.info(f"Neo4j 连接成功: {self._uri}")
        self._ensure_indexes()

    def close(self):
        if self._driver:
            self._driver.close()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.close()

    def _run(self, cypher: str, **params) -> list[dict]:
        with self._driver.session() as session:
            result = session.run(cypher, **params)
            return [record.data() for record in result]

    def _ensure_indexes(self):
        """确保索引存在（幂等）"""
        indexes = [
            "CREATE INDEX character_name IF NOT EXISTS FOR (c:Character) ON (c.name)",
            "CREATE INDEX book_title IF NOT EXISTS FOR (b:Book) ON (b.title)",
        ]
        for idx in indexes:
            try:
                self._run(idx)
            except Exception:
                pass

    # ─────────────────────────────────────────────────────────────
    # 写入操作
    # ─────────────────────────────────────────────────────────────

    def upsert_character(self, character: Character) -> None:
        """创建或更新人物节点"""
        cypher = """
        MERGE (c:Character {name: $name})
        SET c.aliases = $aliases,
            c.dynasty = $dynasty,
            c.role = $role,
            c.personality_tags = $personality_tags
        WITH c
        UNWIND $source_books AS book_title
          MERGE (b:Book {title: book_title})
          MERGE (c)-[:APPEARS_IN]->(b)
        """
        self._run(
            cypher,
            name=character.name,
            aliases=character.aliases,
            dynasty=character.dynasty or "",
            role=character.role or "",
            personality_tags=character.personality_tags,
            source_books=character.source_books,
        )

    def upsert_relationship(self, rel: Relationship) -> None:
        """创建或更新关系边（使用动态关系类型）"""
        rel_label = _REL_LABEL_MAP.get(rel.relation_type.value, "RELATED_TO")
        cypher = f"""
        MERGE (a:Character {{name: $source}})
        MERGE (b:Character {{name: $target}})
        MERGE (a)-[r:{rel_label}]->(b)
        SET r.confidence = $confidence,
            r.source_book = $source_book,
            r.description = $description,
            r.relation_type = $relation_type
        """
        self._run(
            cypher,
            source=rel.source,
            target=rel.target,
            confidence=rel.confidence,
            source_book=rel.source_book,
            description=rel.description or "",
            relation_type=rel.relation_type.value,
        )

    def upsert_characters_and_relationships(
        self,
        characters: list[Character],
        relationships: list[Relationship],
        book_title: str,
    ) -> dict:
        """批量写入（事务）"""
        char_count = 0
        rel_count = 0
        for c in characters:
            if book_title not in c.source_books:
                c.source_books.append(book_title)
            self.upsert_character(c)
            char_count += 1
        for r in relationships:
            self.upsert_relationship(r)
            rel_count += 1
        logger.info(f"图谱写入: {char_count} 个人物, {rel_count} 条关系 (来自《{book_title}》)")
        return {"characters": char_count, "relationships": rel_count}

    # ─────────────────────────────────────────────────────────────
    # 查询操作
    # ─────────────────────────────────────────────────────────────

    def query_relations(self, name: str, depth: int = 2) -> dict:
        """查询某人物的 1～N 度关系网络"""
        cypher = f"""
        MATCH (p:Character {{name: $name}})
        OPTIONAL MATCH (p)-[r*1..{depth}]-(m:Character)
        RETURN p, r, m
        LIMIT 100
        """
        rows = self._run(cypher, name=name)
        return {"query": name, "depth": depth, "results": rows}

    def find_shortest_path(self, name_a: str, name_b: str) -> list:
        """查询两个人物之间的最短关系路径"""
        cypher = """
        MATCH (a:Character {name: $name_a}), (b:Character {name: $name_b})
        MATCH path = shortestPath((a)-[*1..6]-(b))
        RETURN [node IN nodes(path) | node.name] AS names,
               [rel IN relationships(path) | type(rel)] AS rel_types
        LIMIT 5
        """
        return self._run(cypher, name_a=name_a, name_b=name_b)

    def subgraph_by_book(self, book_title: str) -> dict:
        """获取某书涉及的全部人物子图"""
        cypher = """
        MATCH (b:Book {title: $book_title})<-[:APPEARS_IN]-(c:Character)
        OPTIONAL MATCH (c)-[r]-(d:Character)-[:APPEARS_IN]->(b)
        RETURN c, r, d
        LIMIT 200
        """
        rows = self._run(cypher, book_title=book_title)
        return {"book": book_title, "results": rows}

    def cross_book_characters(self, book_titles: list[str]) -> list[dict]:
        """查询跨多本书都出现的人物"""
        cypher = """
        MATCH (c:Character)-[:APPEARS_IN]->(b:Book)
        WHERE b.title IN $books
        WITH c, collect(b.title) AS appeared_in
        WHERE size(appeared_in) > 1
        RETURN c.name AS name, appeared_in
        ORDER BY size(appeared_in) DESC
        LIMIT 50
        """
        return self._run(cypher, books=book_titles)

    def natural_language_query(self, question: str) -> str:
        """使用 LangChain GraphCypherQAChain 将自然语言转为 Cypher 执行"""
        from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
        from config.model_factory import get_llm

        try:
            graph = Neo4jGraph(
                url=self._uri,
                username=self._user,
                password=self._password,
            )
            chain = GraphCypherQAChain.from_llm(
                llm=get_llm(),
                graph=graph,
                verbose=False,
                allow_dangerous_requests=True,
            )
            result = chain.invoke({"query": question})
            return result.get("result", "未找到相关信息")
        except Exception as e:
            logger.warning(f"自然语言图谱查询失败: {e}")
            return ""

    def character_exists(self, name: str) -> bool:
        """检查人物是否已存在"""
        rows = self._run(
            "MATCH (c:Character {name: $name}) RETURN count(c) AS cnt",
            name=name,
        )
        return rows[0]["cnt"] > 0 if rows else False

    def list_books(self) -> list[str]:
        """列出图谱中所有书籍"""
        rows = self._run("MATCH (b:Book) RETURN b.title AS title ORDER BY b.title")
        return [r["title"] for r in rows]

    def get_stats(self) -> dict:
        """获取图谱统计信息"""
        char_cnt = self._run("MATCH (c:Character) RETURN count(c) AS cnt")[0]["cnt"]
        book_cnt = self._run("MATCH (b:Book) RETURN count(b) AS cnt")[0]["cnt"]
        rel_cnt = self._run("MATCH ()-[r]->() RETURN count(r) AS cnt")[0]["cnt"]
        return {
            "characters": char_cnt,
            "books": book_cnt,
            "relationships": rel_cnt,
        }


# 模块级单例（懒加载）
_client: Neo4jClient | None = None


def get_neo4j_client() -> Neo4jClient:
    global _client
    if _client is None:
        _client = Neo4jClient()
        _client.connect()
    return _client
