"""MCP tool definitions for the governed semantic layer."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .api import SemanticAPI
from .spec import QuerySpec

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("SEMANTIC_MODEL", ROOT / "symantic" / "model.yaml"))

_api: SemanticAPI | None = None


def api() -> SemanticAPI:
    """Lazily load and cache the SemanticAPI instance."""
    global _api
    if _api is None:
        _api = SemanticAPI(MODEL_PATH)
    return _api


def list_entities() -> dict[str, Any]:
    """List every queryable entity, its grain, and the metrics available on it. Call this first."""
    return api().list_entities()


def describe_entity(entity: str) -> dict[str, Any]:
    """Full semantic card for one entity: dimensions, metrics with their exact definitions, joins, coded values, and caveats. Call before writing any query."""
    return api().describe_entity(entity)


def list_metrics(entity: str | None = None) -> dict[str, Any]:
    """List metric names with their business definitions and units. Optionally filter to one entity."""
    return api().list_metrics(entity)


def search_semantics(term: str) -> dict[str, Any]:
    """Keyword search across entities, dimensions, metrics, synonyms and coded values. Use it when the user's wording does not match the model."""
    return api().search(term)


def get_glossary(term: str | None = None) -> dict[str, Any]:
    """Business glossary: what a term means in this data product (e.g. what counts as an 'active customer')."""
    return api().glossary(term)


def query(spec: QuerySpec) -> dict[str, Any]:
    """Run a semantic query and get rows plus the SQL that produced them.

    spec = {entity, metrics: [..], dimensions: [..], filters: [{field, op, value}],
    time_range: {start, end, grain}, order_by: [{field, direction}], limit}.
    Fields are 'entity.attribute'. Metrics must belong to 'entity'.
    ops: = != > >= < <= in not_in like contains between is_null is_not_null.
    """
    return api().query(spec.to_dict())


def run_sql(sql: str, limit: int = 100) -> dict[str, Any]:
    """Escape hatch: run one read-only SELECT, auto-limited. Use only when the semantic layer cannot express the question, and say so in your answer."""
    return api().run_sql(sql, limit)


def glossary_resource() -> str:
    """Return the semantic glossary as JSON."""
    return json.dumps(api().glossary(), indent=2)


def entities_resource() -> str:
    """Return the semantic entities list as JSON."""
    return json.dumps(api().list_entities(), indent=2)


def answer_question(question: str) -> str:
    """Template for answering a data question with the semantic layer."""
    return (
        f"Question: {question}\n\n"
        "Steps: 1) search_semantics with the key nouns of the question. "
        "2) describe_entity on the entity you will query. "
        "3) query with entity + metrics + dimensions + filters + time_range. "
        "4) Answer in one short paragraph with the numbers, then a line stating "
        "the metric definition, time range and filters used. "
        "If a metric does not exist, say which one is missing instead of inventing a formula."
    )
