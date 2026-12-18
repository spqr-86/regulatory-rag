from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    TEMPERATURE: float = 0.0

    # Embeddings
    EMBEDDING_PROVIDER: str = "openai"  # варианты: openai, hf_api, local
    EMBEDDING_MODEL_NAME: str = "text-embedding-3-small"

    # Reranker (flashrank | crossencoder)
    RERANKER_BACKEND: str = "crossencoder"
    RERANKING_MODEL: str = "ms-marco-MiniLM-L-12-v2"
    CROSSENCODER_MODEL: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    FLASHRANK_CACHE_DIR: str = ".flashrank_cache"

    # Indexing
    MAX_FILE_SIZE: int = 50 * 1024 * 1024
    MAX_TOTAL_SIZE: int = 200 * 1024 * 1024
    ALLOWED_TYPES: list[str] = [".txt", ".pdf", ".docx", ".md"]
    SOURCE_DOCS_PATH: str = "./source_docs"
    # Department Q&A snapshot metadata (issue #36); empty keeps legacy indexing
    CORPUS_MANIFEST_PATH: str = ""
    # Department Q&A object-profile mode (issue #44). One switch picks the whole bundle:
    # Chroma path + collection, profiles, prompt version, output schema. Separate paths,
    # because index.py drops the whole CHROMA_DB_PATH before writing.
    DEPARTMENT_QA_MODE: Literal["v1", "v2"] = "v2"
    DEPARTMENT_V1_CHROMA_DB_PATH: str = "./chroma_db_dept"
    DEPARTMENT_V1_COLLECTION: str = "department_demo"
    DEPARTMENT_V2_CHROMA_DB_PATH: str = "./chroma_db_dept_v2"
    DEPARTMENT_V2_COLLECTION: str = "department_demo_v2"
    DEPARTMENT_RETRIEVAL_TIMEOUT_S: float = 120.0
    DEPARTMENT_RETRIEVAL_WORKERS: int = 4
    DEPARTMENT_RETRIEVAL_PENDING: int = 8
    CHUNK_SIZE: int = 1200
    CHUNKER_MODE: Literal["hybrid", "structural_k2_v2"] = "hybrid"
    CACHE_DIR: str = "document_cache"
    CACHE_EXPIRE_DAYS: int = 7
    # UI reindex button rebuilds the whole index; off for public deployments (issue #32)
    ENABLE_UI_REINDEX: bool = False

    # Vector store
    CHROMA_DB_PATH: str = "./chroma_db"
    CHROMA_COLLECTION_NAME: str = "documents"
    CHROMA_CATALOG_COLLECTION_NAME: str = "catalogs"
    CATALOG_DOCS_CONFIG_PATH: str = ""
    # Generic normative search keeps its own store even when the root UI is
    # launched with CHROMA_DB_PATH pointed at the Department V2 collection.
    GENERIC_CHROMA_DB_PATH: str = "./chroma_db"
    GENERIC_CHROMA_COLLECTION: str = "documents"
    GENERIC_QUERY_WORKERS: int = Field(default=2, gt=0)
    GENERIC_QUERY_PENDING: int = Field(default=2, ge=0)
    VECTOR_STORE: str = "chroma"

    # HTTP & provider transport overrides (e.g. ProxyAPI base URL in public beta)
    REQUEST_TIMEOUT: float = 120.0
    LLM_MAX_RETRIES: int = Field(default=1, ge=0)
    LLM_BASE_URL: str = ""
    LLM_API_KEY_ENV: str = ""
    EMBEDDING_BASE_URL: str = ""
    EMBEDDING_API_KEY_ENV: str = ""

    # Per-path model config — change independently without touching other paths
    # Showcase default (17.09.2026): cheapest model that passed all trap-set questions,
    # see eval/runs/object_profile_traps_2026-09-17/summary.md. Override in .env freely.
    SIMPLE_LLM_PROVIDER: str = "openrouter"
    SIMPLE_MODEL_NAME: str = "deepseek/deepseek-v4.1-flash"
    COMPLEX_LLM_PROVIDER: str = "openrouter"
    COMPLEX_MODEL_NAME: str = "deepseek/deepseek-v4.1-flash"
    # Optional single-attempt fallback on transient primary provider errors (timeout/429/5xx).
    FALLBACK_LLM_PROVIDER: str = ""
    FALLBACK_MODEL_NAME: str = ""
    FALLBACK_LLM_BASE_URL: str = ""
    FALLBACK_LLM_API_KEY_ENV: str = ""
    # OpenRouter request controls. None = field not sent, provider default applies
    # (DeepSeek V4.1 Flash: reasoning on, effort "high"). thinking_budget is
    # Gemini-only; for OpenRouter these are the knobs that actually reach the model.
    # Effort default "low" (23.09.2026): retrieval unaffected (expand runs with
    # reasoning off), answers faster and cheaper; see
    # eval/runs/openrouter_reasoning_ab_2026-09-23/. Set "high" for provider behaviour.
    OPENROUTER_REASONING_EFFORT: (
        Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None
    ) = "low"
    # None inherits shared effort; "none" disables simple reasoning.
    SIMPLE_REASONING_EFFORT: (
        Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None
    ) = None
    # Shared output cap includes reasoning. The uncapped generator exhausted
    # 131072 tokens without an answer in G066/G098 (22.10); successful calls
    # in that run peaked at 6688. Explicit per-client caps override this value.
    OPENROUTER_MAX_TOKENS: int | None = Field(default=16000, gt=0)
    OPENROUTER_PROVIDER_SORT: Literal["latency", "throughput", "price"] | None = None
    # Eval judge — independent from pipeline provider
    JUDGE_LLM_PROVIDER: str = "openai"
    JUDGE_MODEL_NAME: str = "gpt-4o"
    # Citation judge (eval/judges/citations.py) — same provider, own model and cap.
    # Reasoning counts toward the cap: uncapped, a call looped to 131k tokens
    # (12.10); normal calls peaked at 13.6k.
    CITATION_JUDGE_MODEL_NAME: str = "deepseek/deepseek-v4.1-flash"
    CITATION_JUDGE_MAX_TOKENS: int = Field(default=24000, gt=0)

    # V7 node limits
    MAX_SEARCH_CALLS: int = 2
    MAX_VISUAL_PROOF_CALLS: int = 1
    MAX_VISUAL_PROOFS: int = 1  # was 3; each attempt costs up to 3s timeout on VPS


settings = Settings()
