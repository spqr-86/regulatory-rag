"""Declarative catalog registry and deterministic catalog query router."""

# ANCHOR: config/catalog_docs.yaml -> CatalogSpec list; routes catalog-intent queries
# to matching catalog files without polluting core normative retrieval.
# Inputs: query string (and optional config path). Outputs: matched catalog basenames.

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

DEFAULT_CATALOG_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "catalog_docs.yaml"
)


class CatalogSpec(BaseModel, frozen=True):
    """Validated specification of one tabular/reference catalog document."""

    file: str = Field(min_length=1)
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    direct_triggers: tuple[str, ...] = ()
    domain_triggers: tuple[str, ...] = ()
    intent_triggers: tuple[str, ...] = ()


class CatalogRegistry(BaseModel, frozen=True):
    """Top-level schema for config/catalog_docs.yaml."""

    catalogs: tuple[CatalogSpec, ...] = ()


@lru_cache(maxsize=8)
def load_catalog_specs(
    path: str | Path | None = None,
) -> tuple[CatalogSpec, ...]:
    """Load and validate catalog document definitions from YAML.

    Returns an empty tuple if the config file does not exist (backward-compatible
    with minimal test fixtures).
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CATALOG_CONFIG_PATH
    if not cfg_path.is_file():
        return ()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    registry = CatalogRegistry.model_validate(raw)
    return registry.catalogs


def catalog_filenames(path: str | Path | None = None) -> set[str]:
    """Return the set of basenames declared as tabular catalogs."""
    return {spec.file for spec in load_catalog_specs(path)}


def _matches_any(patterns: tuple[str, ...], text: str) -> bool:
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in patterns)


def match_catalog_sources(
    query: str,
    specs: tuple[CatalogSpec, ...] | None = None,
) -> list[str]:
    """Return catalog basenames that should be queried for ``query``.

    A catalog matches when either:
    1. Any ``direct_triggers`` pattern matches the query (e.g. "767н", "ЕТН"), OR
    2. Both a ``domain_triggers`` pattern AND an ``intent_triggers`` pattern match.
    """
    if not query or not query.strip():
        return []
    active_specs = load_catalog_specs() if specs is None else specs
    matched: list[str] = []
    for spec in active_specs:
        if spec.direct_triggers and _matches_any(spec.direct_triggers, query):
            matched.append(spec.file)
            continue
        if (
            spec.domain_triggers
            and spec.intent_triggers
            and _matches_any(spec.domain_triggers, query)
            and _matches_any(spec.intent_triggers, query)
        ):
            matched.append(spec.file)
    return matched
