"""
模型工厂：根据 MODEL_MODE 返回 LLM 与 Embedding 实例
支持 Azure OpenAI（azure）和本地模型（local，通过 Ollama）
"""
import os
from functools import lru_cache
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings, ChatOpenAI, OpenAIEmbeddings

load_dotenv()


def get_llm(temperature: float = 0.0, streaming: bool = False):
    """获取 LLM 实例，根据 MODEL_MODE 自动切换"""
    mode = os.getenv("MODEL_MODE", "azure").lower()

    if mode == "azure":
        return AzureChatOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
            azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            temperature=temperature,
            streaming=streaming,
        )
    else:
        # 本地模式：通过 OpenAI 兼容接口（Ollama）
        return ChatOpenAI(
            base_url=os.getenv("LOCAL_MODEL_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("LOCAL_MODEL_API_KEY", "ollama"),
            model=os.getenv("LOCAL_MODEL_NAME", "qwen2.5:14b"),
            temperature=temperature,
            streaming=streaming,
        )


def get_embeddings():
    """获取 Embedding 模型实例"""
    mode = os.getenv("MODEL_MODE", "azure").lower()

    if mode == "azure":
        return AzureOpenAIEmbeddings(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
            azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
        )
    else:
        return OpenAIEmbeddings(
            base_url=os.getenv("LOCAL_MODEL_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("LOCAL_MODEL_API_KEY", "ollama"),
            model=os.getenv("LOCAL_EMBEDDING_MODEL", "nomic-embed-text"),
            check_embedding_ctx_length=False,
        )
