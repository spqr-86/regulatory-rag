"""Unit tests for config/catalog_docs.yaml and src/v7/catalog_router.py."""

from __future__ import annotations

import pytest

from src.v7.catalog_router import (
    CatalogSpec,
    catalog_filenames,
    load_catalog_specs,
    match_catalog_sources,
)


class TestCatalogRegistry:
    @pytest.mark.unit
    def test_loads_default_config_with_767n(self):
        specs = load_catalog_specs()
        assert len(specs) >= 1
        assert "767н.md" in catalog_filenames()
        spec = next(s for s in specs if s.file == "767н.md")
        assert "767н" in spec.summary
        assert spec.direct_triggers
        assert spec.domain_triggers
        assert spec.intent_triggers

    @pytest.mark.unit
    def test_missing_config_returns_empty(self, tmp_path):
        assert load_catalog_specs(tmp_path / "nonexistent.yaml") == ()


class TestMatchCatalogSources:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "query",
        [
            "Какие СИЗ положены слесарю-сборщику по приказу 767н?",
            "Как применять ЕТН при разработке норм выдачи СИЗ?",
            "Какие СИЗ положены электрогазосварщику?",
            "Какой перечень СИЗ нужен для слесаря-сборщика?",
            "Сколько пар перчаток положено по единым типовым нормам?",
        ],
    )
    def test_matches_767n_queries(self, query):
        assert match_catalog_sources(query) == ["767н.md"]

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "query",
        [
            "Плановое обучение по программам А и Б проводится ежегодно?",
            "Нужно ли направлять работника на медосмотр по п. 18.1 приложения №1 к приказу 29н?",
            "Как заполнять личную карточку учета выдачи СИЗ — нужен ли номер сертификата?",
            "Для профессии Слесарь-сборщик в приложении №1 указана выдача Очки защитные — можно ли по п. 33 766н как дежурные?",
            "В каких случаях проводится внеплановый инструктаж?",
            "Что должна содержать инструкция о мерах пожарной безопасности?",
            "",
        ],
    )
    def test_does_not_match_non_catalog_queries(self, query):
        assert match_catalog_sources(query) == []

    @pytest.mark.unit
    def test_custom_spec_matching(self):
        spec = CatalogSpec(
            file="etks.md",
            title="ЕТКС",
            summary="Справочник профессий",
            direct_triggers=(r"\bеткс\b",),
        )
        assert match_catalog_sources("Разряд по ЕТКС", specs=(spec,)) == ["etks.md"]
        assert match_catalog_sources("Обычный вопрос", specs=(spec,)) == []
