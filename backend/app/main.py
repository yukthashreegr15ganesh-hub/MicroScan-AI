import os
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Add MicroScan-AI root to sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.app.database import engine, Base
from backend.app.routes.api import router as api_router

# Create database tables
Base.metadata.create_all(bind=engine)

app_env = os.getenv("APP_ENV", "development").strip().lower()
disable_docs = os.getenv("DISABLE_PUBLIC_DOCS", "false").strip().lower() == "true"

app = FastAPI(
    title="MicroScan AI API",
    description="Scientific Computer Vision REST API for Microplastic Contamination Detection in Water",
    version="1.0.0",
    docs_url=None if disable_docs else "/docs",
    redoc_url=None if disable_docs else "/redoc",
    openapi_url=None if disable_docs else "/openapi.json",
)

# CORS configuration (production prohibits wildcard '*' with credentials)
allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*").strip()
if app_env == "production" and (allowed_origins_env == "*" or not allowed_origins_env):
    allowed_origins = ["http://localhost", "http://127.0.0.1"]
elif allowed_origins_env == "*" or not allowed_origins_env:
    allowed_origins = ["*"]
else:
    allowed_origins = [origin.strip() for origin in allowed_origins_env.split(",") if origin.strip()]

allow_credentials = False if allowed_origins == ["*"] else True

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", "Accept"],
)

# Static file mounts
results_dir = os.path.abspath(os.getenv("RESULTS_STORAGE_DIR") or os.path.join(BASE_DIR, "backend", "results"))
raw_dir = os.path.abspath(os.getenv("RAW_SAMPLES_DIR") or os.path.join(BASE_DIR, "ml", "dataset", "raw"))
frontend_dist = os.path.join(BASE_DIR, "frontend", "dist")
os.makedirs(results_dir, exist_ok=True)

app.mount("/static/results", StaticFiles(directory=results_dir), name="results")
if os.path.exists(raw_dir):
    app.mount("/static/samples", StaticFiles(directory=raw_dir), name="samples")

# Include API routes
app.include_router(api_router, prefix="/api", tags=["MicroScan AI API"])

@app.get("/")
def root():
    return {
        "project": "MicroScan AI",
        "tagline": "Detecting Invisible Threats. Protecting Our Water.",
        "version": "1.0.0",
        "docs_url": "/docs",
        "status": "operational",
        "ui_url": "/ui"
    }

# Frontend SPA support at /ui
if os.path.exists(frontend_dist):
    app.mount("/ui/assets", StaticFiles(directory=os.path.join(frontend_dist, "assets")), name="assets")
    
    @app.get("/ui")
    @app.get("/ui/{full_path:path}")
    async def serve_ui(full_path: str = ""):
        index_file = os.path.join(frontend_dist, "index.html")
        return FileResponse(index_file)
