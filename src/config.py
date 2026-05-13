"""Runtime configuration loaded from environment."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    chroma_dir: Path
    sqlite_path: Path
    samples_dir: Path

    anthropic_api_key: str | None
    llm_model: str
    use_mock_llm: bool

    tesseract_cmd: str | None
    poppler_path: str | None

    embed_model: str
    rerank_model: str
    top_k_dense: int
    top_k_bm25: int
    top_k_final: int


def load_settings() -> Settings:
    root = Path(__file__).resolve().parent.parent
    data_dir = Path(os.getenv("DATA_DIR", root / "data")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=data_dir,
        chroma_dir=Path(os.getenv("CHROMA_DIR", data_dir / "chroma")).resolve(),
        sqlite_path=Path(os.getenv("SQLITE_PATH", data_dir / "app.db")).resolve(),
        samples_dir=(root / "samples").resolve(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
        llm_model=os.getenv("LLM_MODEL", "claude-haiku-4-5-20251001"),
        use_mock_llm=_bool("USE_MOCK_LLM", False),
        tesseract_cmd=os.getenv("TESSERACT_CMD") or None,
        poppler_path=os.getenv("POPPLER_PATH") or None,
        embed_model=os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        rerank_model=os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        top_k_dense=int(os.getenv("TOP_K_DENSE", "30")),
        top_k_bm25=int(os.getenv("TOP_K_BM25", "30")),
        top_k_final=int(os.getenv("TOP_K_FINAL", "8")),
    )


settings = load_settings()
