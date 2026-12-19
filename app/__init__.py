from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.mcp.client import mcp_client

from app.assistants.chat_title import router as chat_title_router
from app.utils import file_helpers

from .config import APP_DESCRIPTION, APP_NAME, APP_VERSION
from .routers import cache, chat, email, general, milvus, rag


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup - connect to all MCP servers
    await mcp_client.initialize()
    yield
    # Shutdown - close all MCP sessions
    await mcp_client.shutdown()

def create_app() -> FastAPI:
    app = FastAPI(
        title=APP_NAME,
        description=APP_DESCRIPTION,
        version=APP_VERSION,
        lifespan=lifespan
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://localhost:3001"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"]
    )

    # Include routers
    app.include_router(general.router)
    app.include_router(chat.router, prefix="/api/chats", tags=["Chats"])
    app.include_router(email.router, prefix="/email", tags=["Email"])
    app.include_router(rag.router, prefix="/rag", tags=["RAG"])
    app.include_router(file_helpers.router, prefix="/files", tags=["Files"])
    app.include_router(cache.router, prefix="/cache", tags=["Cache"])
    app.include_router(milvus.router, prefix="/milvus", tags=["Milvus"])
    app.include_router(chat_title_router, prefix="/chat", tags=["Chat"])

    return app