from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


class Settings(BaseSettings):
    app_name: str = "ITS Adaptativo"
    app_env: str = "development"
    # String de conexao SQLAlchemy para o PostgreSQL da stack.
    database_url: str = "postgresql+psycopg://its_user:its_password@postgres:5432/its_adaptativo"
    # Diretorio persistente do ChromaDB no host/container.
    chroma_path: str = str(DATA_DIR / "vector_store")
    chroma_collection_name: str = "course_materials"
    # Pasta onde ficam os materiais do curso para indexacao.
    course_materials_path: str = str(DATA_DIR / "course_materials")
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Parametros do LLM local via Ollama.
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2-vision:latest"
    tutor_language: Literal["pt", "en"] = "en"
    ollama_timeout_seconds: int = 60
    rag_top_k: int = 3
    codebench_dir: Path = DATA_DIR / "codebench"
    codebench_adaptation: bool = True
    # Semente opcional para comparações reproduzíveis, sem mudar o padrão normal.
    tutor_seed: int | None = None
    # DID — domínio usado no método did:web.
    # Em desenvolvimento usa localhost%3A8000 (% codificado); troca pelo domínio real em produção.
    did_web_domain: str = "localhost%3A8000"
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    # Cache evita recriar configuracoes em toda requisicao.
    return Settings()
