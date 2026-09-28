from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.api.routes import (
    chat_router,
    did_router,
    router as rag_router,
    student_router,
    teacher_router,
)
from backend.config import get_settings
from backend.db.init_db import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Garante que as tabelas do banco existam antes de aceitar requisicoes.
    init_db()
    yield


settings = get_settings()
# Registro da API com metadados basicos e ciclo de vida de startup.
app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(rag_router)
app.include_router(chat_router)
app.include_router(student_router)
app.include_router(did_router)
app.include_router(teacher_router)


@app.get("/health", tags=["health"])
def healthcheck() -> dict[str, str]:
    # Endpoint simples para monitoramento do container e da API.
    return {"status": "ok", "environment": settings.app_env}
