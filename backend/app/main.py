import os
import logging
from contextlib import asynccontextmanager

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routes.research import router as research_router
from backend.app.db.sqlite_store import init_db, get_connection
from backend.app.services import chroma_store

# Load environment variables from backend/.env
load_dotenv()

logger = logging.getLogger("researchflow.main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite and pre-warm lightweight services within the 512 MB RAM budget."""
    init_db()
    try:
        chroma_store.get_collection()
    except Exception as exc:
        logger.warning(f"Non-fatal ChromaDB pre-warm skipped: {exc}")
    yield


app = FastAPI(
    title="ResearchFlow-AI Backend API",
    description="Autonomous Multi-Agent AI System for Academic Research & Synthesis",
    version="0.1.0",
    lifespan=lifespan,
)

# Configure CORS safely from CORS_ORIGINS env var
raw_cors = os.getenv("CORS_ORIGINS", "*").strip()
cors_origins = [o.strip() for o in raw_cors.split(",") if o.strip()] if raw_cors else ["*"]
allow_credentials = "*" not in cors_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(research_router)


@app.get("/health")
def health_check():
    """Render health check & uptime ping endpoint."""
    try:
        conn = get_connection()
        try:
            conn.execute("SELECT 1")
        finally:
            conn.close()
        db_status = "ready"
    except Exception as exc:
        logger.error(f"Health check DB probe failed: {exc}")
        db_status = "error"
    return {"status": "ok", "db": db_status}


@app.get("/")
def read_root():
    """Health check root endpoint."""
    return {"status": "online", "app": "ResearchFlow-AI", "version": "0.1.0"}
