from fastapi import APIRouter

from app.config import APP_NAME, APP_VERSION
from app.db.database import get_milvus_collection_stats
from app.db.vectorstore_manager import COLLECTION_NAME, get_vectorstore

router = APIRouter()


@router.get("/", tags=["General"])
def read_root():
    return {
        "message": f"Welcome to the {APP_NAME}",
        "version": APP_VERSION,
        "docs": "/docs",
        "endpoints": {
            "chat": "/api/chats/generate, /api/chats/models, /api/chats/tools/{model_name}",
            "chat_title": "/chat/title",
            "email": "/email/email_assistant",
            "rag": "/rag/fetch_documents, /rag/query, /rag/delete_document, /rag/clear_all",
            "files": "/files/upload",
            "cache": "/cache/*",
            "milvus": "/milvus/*",
            "health": "/health",
        },
    }


@router.get("/health", tags=["General"])
def health_check():
    """Health check: verifies the Milvus/Zilliz connection and reports collection stats."""
    try:
        vs = get_vectorstore()
        return {
            "status": "healthy",
            "milvus": "connected" if vs is not None else "disconnected",
            "collection": COLLECTION_NAME,
            "stats": get_milvus_collection_stats(),
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}
