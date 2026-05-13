"""FastAPI entry point."""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import drafts, edits, evidence, ingest
from src.config import settings
from src.storage import db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(
        title="PSL Document → Grounded Draft → Edit Loop",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def _startup() -> None:
        db.get_conn()
        logger.info(
            "App ready. mock_llm=%s embed=%s",
            settings.use_mock_llm or not settings.anthropic_api_key,
            settings.embed_model,
        )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok",
                "mock_llm": settings.use_mock_llm or not settings.anthropic_api_key}

    app.include_router(ingest.router, tags=["ingest"])
    app.include_router(drafts.router, tags=["drafts"])
    app.include_router(evidence.router, tags=["evidence"])
    app.include_router(edits.router, tags=["edits"])
    return app


app = create_app()
