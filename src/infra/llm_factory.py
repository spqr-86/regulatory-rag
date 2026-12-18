# ANCHOR: Provider factories translate shared settings and caller overrides into
# native requests. SIMPLE_REASONING_EFFORT applies only to get_simple_llm;
# thinking_budget=0 always disables OpenRouter reasoning.
# OpenRouter's shared output cap includes reasoning; explicit caller caps win.

from __future__ import annotations

import os

import structlog as _structlog
from dotenv import load_dotenv
from langchain_community.embeddings import (
    HuggingFaceEmbeddings,
    HuggingFaceInferenceAPIEmbeddings,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from config.settings import settings

load_dotenv()


# IPv6 patch for Gemini API: VPS datacenter IPv4 is ASN-blocked by Google,
# but IPv6 is not. When no HTTPS_PROXY is set, prefer IPv6 for googleapis.com.
# Call apply_ipv6_patch_for_googleapis() explicitly in entry points (api.py, app.py)
# before importing any langchain_google_genai modules.
_ipv6_patch_applied = False


def apply_ipv6_patch_for_googleapis() -> None:
    """Override getaddrinfo to prefer IPv6 for googleapis.com connections.

    Idempotent — safe to call multiple times. Must be called before the first
    ChatGoogleGenerativeAI import (i.e. before src.llm_factory is imported).
    """
    global _ipv6_patch_applied
    if _ipv6_patch_applied:
        return
    import socket  # noqa: PLC0415

    if os.getenv("HTTPS_PROXY") or os.getenv("https_proxy"):
        _ipv6_patch_applied = True
        return  # proxy handles routing, skip patch
    _orig = socket.getaddrinfo

    def _prefer_ipv6(host: str | None, port, family=0, *args, **kwargs):
        if host and (host == "googleapis.com" or host.endswith(".googleapis.com")):
            try:
                results = _orig(host, port, socket.AF_INET6, *args, **kwargs)
                if results:
                    return results
            except OSError:
                pass
        return _orig(host, port, family, *args, **kwargs)

    socket.getaddrinfo = _prefer_ipv6  # type: ignore[assignment]
    _ipv6_patch_applied = True


apply_ipv6_patch_for_googleapis()

try:
    from google.genai.types import AutomaticFunctionCallingConfig
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None
    AutomaticFunctionCallingConfig = None


_log = _structlog.get_logger()
_GEMINI_ONLY_KWARGS = {"thinking_budget", "response_mime_type"}


def _resolve_api_key(
    default_env: str, override_env: str = ""
) -> tuple[str | None, str]:
    env_name = (override_env or "").strip() or default_env
    return os.getenv(env_name), env_name


def _create_deepseek_llm(**kwargs):
    dropped = {k: kwargs.pop(k) for k in list(kwargs) if k in _GEMINI_ONLY_KWARGS}
    if dropped:
        _log.warning("llm_factory.kwarg_drop", provider="deepseek", dropped=dropped)
    model = kwargs.pop("model_name", "deepseek-chat")
    base_url_override = kwargs.pop("_base_url_override", None)
    key_env_override = kwargs.pop("_api_key_env_override", None)
    api_key, env_name = _resolve_api_key(
        "DEEPSEEK_API_KEY",
        key_env_override if key_env_override is not None else settings.LLM_API_KEY_ENV,
    )
    if not api_key:
        raise ValueError(f"{env_name} not set")
    raw_base = (
        base_url_override if base_url_override is not None else settings.LLM_BASE_URL
    )
    base_url = (raw_base or "").strip() or "https://api.deepseek.com"
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=settings.TEMPERATURE,
        timeout=settings.REQUEST_TIMEOUT,
        max_retries=settings.LLM_MAX_RETRIES,
        **kwargs,
    )


def _create_openai_llm(**kwargs):
    dropped = {k: kwargs.pop(k) for k in list(kwargs) if k in _GEMINI_ONLY_KWARGS}
    if dropped:
        _log.warning(
            "llm_factory.kwarg_drop",
            provider="openai",
            dropped=dropped,
            note="provider-specific kwargs ignored — may cause behavior drift",
        )
    model = kwargs.pop("model_name", "gpt-4o-mini")
    temperature = kwargs.pop("temperature", settings.TEMPERATURE)
    base_url_override = kwargs.pop("_base_url_override", None)
    key_env_override = kwargs.pop("_api_key_env_override", None)
    extra_kwargs = dict(kwargs)
    raw_base = (
        base_url_override if base_url_override is not None else settings.LLM_BASE_URL
    )
    if (raw_base or "").strip():
        extra_kwargs.setdefault("base_url", raw_base.strip())
    raw_key_env = (
        key_env_override if key_env_override is not None else settings.LLM_API_KEY_ENV
    )
    if (raw_key_env or "").strip():
        api_key, env_name = _resolve_api_key("OPENAI_API_KEY", raw_key_env)
        if not api_key:
            raise ValueError(f"{env_name} not set")
        extra_kwargs.setdefault("api_key", api_key)
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        timeout=settings.REQUEST_TIMEOUT,
        max_retries=settings.LLM_MAX_RETRIES,
        **extra_kwargs,
    )


class _OpenRouterChat(ChatOpenAI):
    """ChatOpenAI that keeps OpenRouter's top-level ``provider`` field.

    langchain-openai drops unknown response keys, so which upstream provider
    served the call was invisible — and routing is the main suspect for p95.
    """

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        if isinstance(response, dict):
            provider = response.get("provider")
        else:
            provider = getattr(response, "provider", None)
        if provider:
            for gen in result.generations:
                gen.message.response_metadata["openrouter_provider"] = provider
        return result


def _openrouter_request_fields(
    thinking_budget, reasoning_effort=None
) -> tuple[dict, dict]:
    """Translate settings + caller intent into OpenRouter-native request fields.

    thinking_budget=0 is the caller asking for no thinking — sent as
    ``reasoning.enabled=false``. Any other value defers to
    the simple override or OPENROUTER_REASONING_EFFORT: DeepSeek takes effort levels,
    not a token budget, so the number itself cannot be forwarded.
    """
    effort = (
        reasoning_effort
        if reasoning_effort is not None
        else settings.OPENROUTER_REASONING_EFFORT
    )
    extra_body: dict = {}
    if thinking_budget == 0:
        extra_body["reasoning"] = {"enabled": False}
    elif effort:
        extra_body["reasoning"] = {"effort": effort}
    if settings.OPENROUTER_PROVIDER_SORT:
        extra_body["provider"] = {"sort": settings.OPENROUTER_PROVIDER_SORT}

    client_kwargs: dict = {}
    if extra_body:
        client_kwargs["extra_body"] = extra_body
    if settings.OPENROUTER_MAX_TOKENS:
        client_kwargs["max_tokens"] = settings.OPENROUTER_MAX_TOKENS
    return client_kwargs, extra_body


def _create_openrouter_llm(**kwargs):
    thinking_budget = kwargs.pop("thinking_budget", None)
    reasoning_effort = kwargs.pop("_reasoning_effort", None)
    base_url_override = kwargs.pop("_base_url_override", None)
    key_env_override = kwargs.pop("_api_key_env_override", None)
    dropped = {k: kwargs.pop(k) for k in list(kwargs) if k in _GEMINI_ONLY_KWARGS}
    if dropped:
        _log.warning("llm_factory.kwarg_drop", provider="openrouter", dropped=dropped)
    model = kwargs.pop("model_name", "openai/gpt-4o-mini")
    temperature = kwargs.pop("temperature", settings.TEMPERATURE)
    api_key, env_name = _resolve_api_key(
        "OPENROUTER_API_KEY",
        key_env_override if key_env_override is not None else settings.LLM_API_KEY_ENV,
    )
    if not api_key:
        raise ValueError(f"{env_name} not set")
    raw_base = (
        base_url_override if base_url_override is not None else settings.LLM_BASE_URL
    )
    base_url = (raw_base or "").strip() or "https://openrouter.ai/api/v1"
    client_kwargs, extra_body = _openrouter_request_fields(
        thinking_budget, reasoning_effort
    )
    client_kwargs.update(kwargs)
    _log.info(
        "llm_factory.openrouter_request",
        model=model,
        thinking_budget=thinking_budget,
        max_tokens=client_kwargs.get("max_tokens"),
        **extra_body,
    )
    return _OpenRouterChat(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=settings.REQUEST_TIMEOUT,
        max_retries=settings.LLM_MAX_RETRIES,
        **client_kwargs,
    )


def _create_gemini_llm(**kwargs):
    """Forward kwargs (thinking_budget, response_mime_type, ...) to get_gemini_llm."""
    return get_gemini_llm(**kwargs)


_LLM_PROVIDERS = {
    "openai": _create_openai_llm,
    "openrouter": _create_openrouter_llm,
    "gemini": _create_gemini_llm,
    "deepseek": _create_deepseek_llm,
}


# gemini-3 counts reasoning tokens inside max_output_tokens, so the cap must cover
# thinking_budget AND the visible answer — otherwise reasoning eats the whole budget
# and the answer truncates mid-word (finish_reason=MAX_TOKENS).
_GEMINI_ANSWER_TOKEN_ALLOWANCE = 4096


def get_gemini_llm(
    model_name: str = None,
    temperature: float = 0.0,
    thinking_budget: int = None,
    response_mime_type: str = None,
):
    """
    Factory for Gemini LLM with model selection and thinking budget.

    Args:
        model_name: Model to use (default: gemini-3-flash-preview)
        temperature: Temperature for generation (default: 0.0)
        thinking_budget: Token budget for Gemini thinking mode (None = disabled)
        response_mime_type: Response format, e.g. "application/json" (None = text)

    Returns:
        ChatGoogleGenerativeAI instance
    """
    if ChatGoogleGenerativeAI is None:
        raise ImportError(
            "Google Gemini package (langchain-google-genai) not installed. "
            "Please install it or use another provider."
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. Set it in .env or environment variables."
        )

    model = model_name or "gemini-3-flash-preview"

    max_output_tokens = (thinking_budget or 0) + _GEMINI_ANSWER_TOKEN_ALLOWANCE
    kwargs = dict(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        timeout=settings.REQUEST_TIMEOUT,
        max_retries=3,
    )
    if thinking_budget is not None:
        kwargs["thinking_budget"] = thinking_budget
    if response_mime_type is not None:
        kwargs["response_mime_type"] = response_mime_type

    llm = ChatGoogleGenerativeAI(**kwargs)

    # Disable Gemini SDK's Automatic Function Calling (AFC) via the public
    # Runnable.bind() API. AFC creates its own tool-calling loop on top of
    # LangGraph's, causing duplicate tool calls. langchain-google-genai 4.2.x
    # exposes no constructor parameter for AFC, but `_prepare_request` forwards
    # **kwargs into `GenerateContentConfig`, where `automatic_function_calling`
    # is a first-class field — so binding the kwarg is the supported path and
    # avoids monkey-patching the private `_build_request_config` method.
    # WARNING: uses .bind(AutomaticFunctionCallingConfig) API —
    # version is pinned in requirements.txt (langchain-google-genai==4.2.1).
    # To upgrade: bump pin, re-run scripts/trace_v7.py and verify pipeline ends
    # with answer (not duplicate tool calls in trace).
    if AutomaticFunctionCallingConfig is not None:
        llm = llm.bind(
            automatic_function_calling=AutomaticFunctionCallingConfig(disable=True)
        )

    return llm


def _resolve_provider_and_model(provider: str, model: str) -> tuple[str, str]:
    return provider.lower(), model


def get_simple_llm(**kwargs):
    """LLM for the simple RAG path (SIMPLE_LLM_PROVIDER + SIMPLE_MODEL_NAME)."""
    provider, model = _resolve_provider_and_model(
        settings.SIMPLE_LLM_PROVIDER,
        settings.SIMPLE_MODEL_NAME,
    )
    # Applies to every provider: without this the OpenAI branch fell through to
    # the ChatOpenAI default and the configured model name was silently ignored.
    kwargs.setdefault("model_name", model)
    if provider == "openrouter":
        effort = settings.SIMPLE_REASONING_EFFORT
        if effort == "none":
            kwargs["thinking_budget"] = 0
        elif effort is not None:
            kwargs["_reasoning_effort"] = effort

    if provider == "gemini":
        return get_gemini_llm(**kwargs)
    factory = _LLM_PROVIDERS.get(provider)
    if not factory:
        available = ", ".join(sorted(_LLM_PROVIDERS.keys()))
        raise ValueError(
            f"Unknown SIMPLE_LLM_PROVIDER={provider!r}. Available: {available}"
        )
    return factory(**kwargs)


def get_complex_llm(**kwargs):
    """LLM for the complex RAG path (COMPLEX_LLM_PROVIDER + COMPLEX_MODEL_NAME)."""
    provider, model = _resolve_provider_and_model(
        settings.COMPLEX_LLM_PROVIDER,
        settings.COMPLEX_MODEL_NAME,
    )
    # Applies to every provider: without this the OpenAI branch fell through to
    # the ChatOpenAI default and the configured model name was silently ignored.
    kwargs.setdefault("model_name", model)
    if provider == "gemini":
        return get_gemini_llm(**kwargs)
    factory = _LLM_PROVIDERS.get(provider)
    if not factory:
        available = ", ".join(sorted(_LLM_PROVIDERS.keys()))
        raise ValueError(
            f"Unknown COMPLEX_LLM_PROVIDER={provider!r}. Available: {available}"
        )
    return factory(**kwargs)


def get_fallback_llm(**kwargs):
    """Optional fallback chat LLM used on transient primary failures (timeout/429/5xx).

    Returns None when FALLBACK_MODEL_NAME is not configured. Honors independent
    FALLBACK_LLM_BASE_URL and FALLBACK_LLM_API_KEY_ENV when set so fallback can
    target a different endpoint/provider than the primary model.
    """
    model = (settings.FALLBACK_MODEL_NAME or "").strip()
    if not model:
        return None
    provider = (
        (settings.FALLBACK_LLM_PROVIDER or settings.SIMPLE_LLM_PROVIDER).strip().lower()
    )
    kwargs.setdefault("model_name", model)
    if (settings.FALLBACK_LLM_BASE_URL or "").strip():
        kwargs["_base_url_override"] = settings.FALLBACK_LLM_BASE_URL.strip()
    if (settings.FALLBACK_LLM_API_KEY_ENV or "").strip():
        kwargs["_api_key_env_override"] = settings.FALLBACK_LLM_API_KEY_ENV.strip()
    if provider == "gemini":
        kwargs.pop("_base_url_override", None)
        kwargs.pop("_api_key_env_override", None)
        return get_gemini_llm(**kwargs)
    factory = _LLM_PROVIDERS.get(provider)
    if not factory:
        available = ", ".join(sorted(_LLM_PROVIDERS.keys()))
        raise ValueError(
            f"Unknown FALLBACK_LLM_PROVIDER={provider!r}. Available: {available}"
        )
    return factory(**kwargs)


def get_judge_llm(**kwargs):
    """LLM for eval judge (JUDGE_LLM_PROVIDER + JUDGE_MODEL_NAME). Independent from pipeline."""
    provider, model = _resolve_provider_and_model(
        settings.JUDGE_LLM_PROVIDER,
        settings.JUDGE_MODEL_NAME,
    )
    # Applies to every provider: without this the OpenAI branch fell through to
    # the ChatOpenAI default and the configured model name was silently ignored.
    kwargs.setdefault("model_name", model)
    if provider == "gemini":
        return get_gemini_llm(**kwargs)
    factory = _LLM_PROVIDERS.get(provider)
    if not factory:
        available = ", ".join(sorted(_LLM_PROVIDERS.keys()))
        raise ValueError(
            f"Unknown JUDGE_LLM_PROVIDER={provider!r}. Available: {available}"
        )
    return factory(**kwargs)


# A read-timeout only; the token cap is what bounds a reasoning loop.
CITATION_JUDGE_TIMEOUT = 300


def get_citation_judge_llm(**kwargs):
    """Citation judge LLM: JUDGE_LLM_PROVIDER (OpenAI-compatible) with its own model and cap.

    No retries: a reasoning call that timed out is billed, and a retry bills it again.
    """
    kwargs.setdefault("model_name", settings.CITATION_JUDGE_MODEL_NAME)
    max_tokens = kwargs.pop("max_tokens", settings.CITATION_JUDGE_MAX_TOKENS)
    llm = get_judge_llm(max_tokens=max_tokens, **kwargs)
    # langchain sends the cap as max_completion_tokens; OpenRouter also gets its native field.
    llm.extra_body = {**(llm.extra_body or {}), "max_tokens": max_tokens}
    llm.root_client = llm.root_client.with_options(
        max_retries=0, timeout=CITATION_JUDGE_TIMEOUT
    )
    llm.client = llm.root_client.chat.completions
    return llm


def get_vision_llm():
    """
    Возвращает LLM с поддержкой Vision (зрения).
    Используется для анализа скриншотов документов.
    """
    return get_gemini_llm()


def _create_hf_embeddings():
    model = settings.EMBEDDING_MODEL_NAME or "intfloat/multilingual-e5-base"
    api_key = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or ""
    return HuggingFaceInferenceAPIEmbeddings(
        api_key=api_key,
        model_name=model,
    )


def _create_local_embeddings():
    model = settings.EMBEDDING_MODEL_NAME
    return HuggingFaceEmbeddings(
        model_name=model or "ai-forever/sbert_large_nlu_ru",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )


def _create_openai_embeddings():
    model = settings.EMBEDDING_MODEL_NAME or "text-embedding-3-small"
    kwargs: dict = {
        "model": model,
        "request_timeout": settings.REQUEST_TIMEOUT,
        "max_retries": settings.LLM_MAX_RETRIES,
    }
    base_url = (settings.EMBEDDING_BASE_URL or "").strip()
    if base_url:
        kwargs["base_url"] = base_url
        # Proxy/OpenAI-compatible gateways often reject tiktoken int arrays.
        kwargs["check_embedding_ctx_length"] = False
    key_env = (settings.EMBEDDING_API_KEY_ENV or "").strip()
    if key_env:
        api_key, env_name = _resolve_api_key("OPENAI_API_KEY", key_env)
        if not api_key:
            raise ValueError(f"{env_name} not set")
        kwargs["api_key"] = api_key
    return OpenAIEmbeddings(**kwargs)


def _create_openrouter_embeddings():
    """text-embedding-3-small via OpenRouter (or custom EMBEDDING_BASE_URL): same model, so the index stays valid.

    check_embedding_ctx_length=False: LangChain otherwise sends tiktoken id
    arrays, an OpenAI-only input shape; OpenRouter/ProxyAPI gets plain strings.
    """
    api_key, env_name = _resolve_api_key(
        "OPENROUTER_API_KEY", settings.EMBEDDING_API_KEY_ENV
    )
    if not api_key:
        raise ValueError(f"{env_name} not set")
    model = settings.EMBEDDING_MODEL_NAME or "text-embedding-3-small"
    if "/" not in model:
        model = f"openai/{model}"
    base_url = (
        settings.EMBEDDING_BASE_URL or ""
    ).strip() or "https://openrouter.ai/api/v1"
    return OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=base_url,
        request_timeout=settings.REQUEST_TIMEOUT,
        max_retries=settings.LLM_MAX_RETRIES,
        check_embedding_ctx_length=False,
    )


_EMBEDDING_PROVIDERS = {
    "openai": _create_openai_embeddings,
    "openrouter": _create_openrouter_embeddings,
    "hf_api": _create_hf_embeddings,
    "local": _create_local_embeddings,
    "huggingface": _create_local_embeddings,
}


def get_embedding_model():
    provider = (settings.EMBEDDING_PROVIDER or "").lower()
    factory = _EMBEDDING_PROVIDERS.get(provider)
    if not factory:
        available = ", ".join(sorted(_EMBEDDING_PROVIDERS.keys()))
        raise ValueError(
            f"Unknown EMBEDDING_PROVIDER={provider}. Available: {available}"
        )
    return factory()
