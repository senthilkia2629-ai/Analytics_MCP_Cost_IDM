"""The tool surface an LLM actually calls. Shared by the MCP server and the CLI agent."""
from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path
from typing import Any

from . import catalog, compiler, guard
from .model import Model, ModelError, load_model


class SemanticAPI:
    """One object, a handful of coarse tools, compact JSON answers."""

    def __init__(self, model_path: str | Path, db_path: str | Path | None = None,
                 max_rows: int = 200):
        self.model_path = Path(model_path)
        self.model: Model = load_model(self.model_path)
        raw_path = db_path or os.environ.get("SEMANTIC_DB") or self.model.database["path"]
        p = Path(raw_path)
        self.db_path = p if p.is_absolute() else (self.model_path.parent.parent / p).resolve()
        self.max_rows = max_rows

    # ---- helpers -------------------------------------------------------
    def _err(self, exc: Exception, hint: str = "") -> dict:
        out = {"error": str(exc), "error_type": type(exc).__name__}
        if hint:
            out["hint"] = hint
        return out

    def _connect(self):
        return guard.connect(self.db_path, readonly=True)

    # ---- discovery -----------------------------------------------------
    def list_entities(self) -> dict:
        return {"entities": catalog.list_entities(self.model)}

    def describe_entity(self, entity: str) -> dict:
        try:
            return {"entity": entity, "card": catalog.entity_card(self.model, entity)}
        except ModelError as exc:
            return self._err(exc, "Call list_entities to see valid entity names.")

    def list_metrics(self, entity: str | None = None) -> dict:
        out = []
        for ent in self.model.entities.values():
            if entity and ent.name != entity:
                continue
            for m in ent.metrics.values():
                out.append({
                    "metric": f"{ent.name}.{m.name}",
                    "entity": ent.name,
                    "definition": m.description or m.agg,
                    "aggregation": m.agg,
                    "unit": m.unit,
                    "filters": m.filters,
                })
        if entity and not out:
            return self._err(ModelError(f"No metrics on entity '{entity}'."))
        return {"metrics": out}

    def search(self, term: str) -> dict:
        return {"term": term, "matches": catalog.search(self.model, term)}

    def glossary(self, term: str | None = None) -> dict:
        return {"glossary": catalog.glossary(self.model, term)}

    # ---- the main tool -------------------------------------------------
    def query(self, spec: dict) -> dict:
        try:
            result = compiler.run_query(self.model, spec)
        except (ModelError, compiler.CompileError) as exc:
            hint = ("Call describe_entity for exact field names, and list_metrics for metric "
                    "names. Metrics must belong to the query entity.")
            return self._err(exc, hint)
        except (guard.UnsafeSQLError, guard.QueryTimeout, Exception) as exc:  # noqa: BLE001
            return self._err(exc, "Narrow the time range or add filters.")
        rows = result["rows"]
        truncated = len(rows) > self.max_rows
        result["rows"] = rows[: self.max_rows]
        result["truncated"] = truncated
        result["note"] = (
            f"Showing {min(len(rows), self.max_rows)} of {len(rows)} rows. "
            "Add filters or a smaller limit for precision."
        )
        return result

    # ---- guarded escape hatch ------------------------------------------
    def run_sql(self, sql: str, limit: int = 100) -> dict:
        limit = max(1, min(int(limit), self.max_rows))
        try:
            body = guard.ensure_limit(sql, limit)
            with closing(self._connect()) as conn:
                cols, rows = guard.run_select(conn, body, (),
                                              float(self.model.database.get("max_seconds", 10)))
        except Exception as exc:  # noqa: BLE001
            return self._err(exc, "Only read-only SELECT statements are allowed.")
        return {"sql": body, "columns": cols, "row_count": len(rows),
                "rows": rows[: self.max_rows]}

    def schema_overview(self) -> dict:
        """Physical tables the semantic layer is built on (for debugging only)."""
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view') "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            tables = [r[0] for r in cur.fetchall()]
        return {"tables": tables, "entities": list(self.model.entities)}
