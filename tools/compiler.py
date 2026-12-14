"""Compile a semantic query spec into SQLite SQL, then run it safely.

The LLM never writes SQL against your tables. It writes a small JSON spec
(entity + dimensions + metrics + filters). This module turns that into one
deterministic, join-safe, parameter-bound query.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from . import guard
from .model import Entity, Metric, Model, ModelError

OPS = {
    "=": "=", "eq": "=",
    "!=": "!=", "<>": "!=", "ne": "!=",
    ">": ">", "gt": ">",
    ">=": ">=", "gte": ">=",
    "<": "<", "lt": "<",
    "<=": "<=", "lte": "<=",
    "like": "LIKE",
    "not_like": "NOT LIKE",
    "in": "IN", "not_in": "NOT IN",
}
GRAINS = {
    "day": "strftime('%Y-%m-%d', {col})",
    "week": "strftime('%Y-W%W', {col})",
    "month": "strftime('%Y-%m', {col})",
    "quarter": "strftime('%Y', {col}) || '-Q' || "
               "CAST((CAST(strftime('%m', {col}) AS INTEGER) - 1) / 3 + 1 AS TEXT)",
    "year": "strftime('%Y', {col})",
}


class CompileError(ValueError):
    """Raised when a query spec cannot be compiled safely."""


class FanOutError(CompileError):
    """Raised when a one-to-many join would inflate the metric's grain."""


@dataclass
class QuerySpec:
    entity: str
    metrics: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    filters: list[dict] = field(default_factory=list)
    time_range: dict | None = None
    order_by: list[dict] = field(default_factory=list)
    limit: int | None = None

    @classmethod
    def from_dict(cls, raw: dict) -> "QuerySpec":
        if not isinstance(raw, dict):
            raise CompileError("Query spec must be an object.")
        if not raw.get("entity"):
            raise CompileError("Query spec needs 'entity'.")
        order = raw.get("order_by") or []
        if isinstance(order, dict):
            order = [order]
        if isinstance(order, str):
            order = [{"field": order}]
        return cls(
            entity=raw["entity"],
            metrics=list(raw.get("metrics") or []),
            dimensions=list(raw.get("dimensions") or []),
            filters=list(raw.get("filters") or []),
            time_range=raw.get("time_range"),
            order_by=order,
            limit=raw.get("limit"),
        )


@dataclass
class Compiled:
    sql: str
    params: list[Any]
    columns: list[str]

    def as_dict(self) -> dict:
        return {"sql": self.sql, "params": self.params, "columns": self.columns}


def _q(name: str) -> str:
    """Quote an identifier for SQLite."""
    return '"' + name.replace('"', '""') + '"'


def _metric_sql(model: Model, entity: Entity, metric: Metric, alias: str) -> str:
    if metric.agg == "ratio":
        num = _metric_sql(model, entity, entity.metric(metric.numerator), alias)
        den = _metric_sql(model, entity, entity.metric(metric.denominator), alias)
        return f"({num}) / NULLIF(({den}), 0)"

    cond = " AND ".join(f"({f.replace('{alias}', alias)})" for f in metric.filters)
    col = "*" if metric.column in (None, "*") else f"{alias}.{_q(metric.column)}"

    if metric.agg == "expression":
        expr = (metric.expression or "").replace("{alias}", alias).replace("{column}", col)
        if cond:
            return f"SUM(CASE WHEN {cond} THEN ({expr}) ELSE 0 END)"
        return f"SUM(({expr}))"

    if metric.agg == "count":
        if cond:
            return f"COUNT(CASE WHEN {cond} THEN 1 END)"
        return "COUNT(*)" if col == "*" else f"COUNT({col})"
    if metric.agg == "count_distinct":
        if cond:
            return f"COUNT(DISTINCT CASE WHEN {cond} THEN {col} END)"
        return f"COUNT(DISTINCT {col})"
    fn = metric.agg.upper()
    if cond:
        return f"{fn}(CASE WHEN {cond} THEN {col} END)"
    return f"{fn}({col})"


def _filter_sql(model: Model, spec_filter: dict, base: str):
    """Return (sql_fragment, params)."""
    field = spec_filter.get("field")
    op = str(spec_filter.get("op", "=")).lower()
    value = spec_filter.get("value")
    if not field:
        raise CompileError("Each filter needs a 'field'.")
    ent_name, kind, obj = model.resolve(field, base)
    if kind != "attribute":
        raise CompileError(f"Filter field '{field}' must be an attribute, not a metric.")
    col = f"{_q(ent_name)}.{_q(obj.column)}"

    if op in {"is_null", "is not null", "is_not_null", "null"}:
        return f"{col} IS NULL", []
    if op in {"not_null", "is_not_null"}:
        return f"{col} IS NOT NULL", []
    if op == "contains":
        return f"{col} LIKE ?", [f"%{value}%"]
    if op == "starts_with":
        return f"{col} LIKE ?", [f"{value}%"]
    if op == "between":
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise CompileError("'between' needs a two-item list value.")
        return f"{col} BETWEEN ? AND ?", [value[0], value[1]]
    if op in {"in", "not_in"}:
        if not isinstance(value, (list, tuple)):
            value = [value]
        if not value:
            raise CompileError(f"'{op}' needs at least one value.")
        marks = ", ".join("?" for _ in value)
        return f"{col} {OPS[op]} ({marks})", list(value)
    if op not in OPS:
        raise CompileError(f"Unsupported filter op '{op}'. Use one of {sorted(set(OPS))}.")
    return f"{col} {OPS[op]} ?", [value]


def _time_bounds(column_sql: str, time_range: dict, is_timestamp: bool):
    start, end = time_range.get("start"), time_range.get("end")
    parts, params = [], []
    if start:
        parts.append(f"{column_sql} >= ?")
        params.append(start)
    if end:
        if is_timestamp and len(str(end)) == 10:
            end = f"{end} 23:59:59"
        parts.append(f"{column_sql} <= ?")
        params.append(end)
    return parts, params


def compile_query(model: Model, raw: dict) -> Compiled:
    spec = QuerySpec.from_dict(raw)
    base = model.entity(spec.entity)

    select_parts: list[str] = []
    group_parts: list[str] = []
    out_columns: list[str] = []
    needed: set[str] = {base.name}

    # every entity the spec touches must be known before joins are built,
    # including entities that only appear inside a filter or time range
    for f in spec.filters:
        if f.get("field"):
            needed.add(model.resolve(f["field"], base.name)[0])
    if spec.time_range:
        _f = spec.time_range.get("field") or (
            f"{base.name}.{base.time_dimension.column}" if base.time_dimension else None)
        if _f:
            needed.add(model.resolve(_f, base.name)[0])

    # ---- dimensions ---------------------------------------------------
    for dim in spec.dimensions:
        ent_name, kind, obj = model.resolve(dim, base.name)
        if kind != "attribute":
            raise CompileError(f"Dimension '{dim}' must be an attribute, not a metric.")
        needed.add(ent_name)
        expr = f"{_q(ent_name)}.{_q(obj.column)}"
        alias = f"{ent_name}.{obj.name}"
        select_parts.append(f"{expr} AS {_q(alias)}")
        group_parts.append(expr)
        out_columns.append(alias)

    # ---- metrics ------------------------------------------------------
    metric_parts: list[tuple[str, str]] = []
    for mref in spec.metrics:
        ent_name, kind, obj = model.resolve(mref, base.name)
        if kind != "metric":
            raise CompileError(f"'{mref}' is an attribute; metrics go in 'metrics'.")
        if ent_name != base.name:
            raise CompileError(
                f"Metric '{mref}' belongs to entity '{ent_name}' but the query entity is "
                f"'{base.name}'. Run a separate query with entity='{ent_name}', or move the "
                f"metric to '{base.name}' if it is valid at that grain."
            )
        needed.add(ent_name)
        metric_parts.append((_metric_sql(model, base, obj, _q(base.name)), obj.name))

    # ---- joins --------------------------------------------------------
    paths = sorted((model.join_path(base.name, t) for t in needed if t != base.name), key=len)
    joins: list[tuple[str, Any, bool, str]] = []
    joined = {base.name}
    for path in paths:
        for step in path:
            if step[0] not in joined:
                joins.append(step)
                joined.add(step[0])

    # ---- fan-out guard ------------------------------------------------
    fanout = []
    for ent, rel, forward, parent in joins:
        many = rel.cardinality in {"many_to_many"} or (
            rel.cardinality == "one_to_many" if forward else rel.cardinality == "many_to_one"
        )
        if many:
            fanout.append((parent, ent, rel.name))
    if fanout and metric_parts:
        described = ", ".join(f"{p}->{e} ({n})" for p, e, n in fanout)
        raise FanOutError(
            f"This query joins one-to-many relationship(s) {described}, which multiplies rows "
            f"of '{base.name}' and would over-count its metrics. Options: query at the finer "
            f"grain instead (entity='{fanout[0][1]}'), drop the one-to-many dimension/filter, "
            "or use a count_distinct metric on the key."
        )

    # ---- where --------------------------------------------------------
    where_parts: list[str] = []
    params: list[Any] = []
    for clause in base.default_filters:
        where_parts.append(f"({clause.replace('{alias}', _q(base.name))})")

    for f in spec.filters:
        if f.get("field"):
            ent_name, _, _ = model.resolve(f["field"], base.name)
            needed.add(ent_name)
        frag, fparams = _filter_sql(model, f, base.name)
        where_parts.append(frag)
        params.extend(fparams)

    time_grain_alias = None
    if spec.time_range:
        tr = dict(spec.time_range)
        field = tr.get("field") or (f"{base.name}.{base.time_dimension.column}"
                                    if base.time_dimension else None)
        if not field:
            raise CompileError("time_range given but the entity has no time_dimension.")
        ent_name, kind, obj = model.resolve(field, base.name)
        if kind != "attribute":
            raise CompileError(f"time_range field '{field}' must be an attribute.")
        needed.add(ent_name)
        col_sql = f"{_q(ent_name)}.{_q(obj.column)}"
        parts, tparams = _time_bounds(col_sql, tr, obj.type == "timestamp")
        where_parts.extend(parts)
        params.extend(tparams)
        grain = tr.get("grain")
        if grain:
            if grain not in GRAINS:
                raise CompileError(f"Unknown grain '{grain}'. Use {sorted(GRAINS)}.")
            expr = GRAINS[grain].replace("{col}", col_sql)
            time_grain_alias = f"{ent_name}.{obj.name}.{grain}"
            select_parts.append(f"{expr} AS {_q(time_grain_alias)}")
            group_parts.append(expr)
            out_columns.append(time_grain_alias)

    # ---- assemble select ----------------------------------------------
    dim_sql = list(select_parts)                      # dimensions + time grain, in order
    metric_sql = [f"{e} AS {_q(n)}" for e, n in metric_parts]
    if not dim_sql and not metric_sql:
        raise CompileError("Query needs at least one dimension or metric.")
    ordered_cols = list(out_columns) + [n for _, n in metric_parts]

    sql = "SELECT\n  " + ",\n  ".join(dim_sql + metric_sql)
    sql += f"\nFROM {_q(base.table)} AS {_q(base.name)}"
    for ent, rel, forward, parent in joins:
        if forward:
            on = f"{_q(parent)}.{_q(rel.from_column)} = {_q(ent)}.{_q(rel.to_column)}"
        else:
            on = f"{_q(ent)}.{_q(rel.from_column)} = {_q(parent)}.{_q(rel.to_column)}"
        sql += f"\nLEFT JOIN {_q(model.entity(ent).table)} AS {_q(ent)} ON {on}"
    if where_parts:
        sql += "\nWHERE " + "\n  AND ".join(where_parts)
    if group_parts:
        sql += "\nGROUP BY " + ", ".join(group_parts)

    # ---- order by -----------------------------------------------------
    order_parts = []
    known = set(ordered_cols)
    for item in spec.order_by:
        if isinstance(item, str):
            item = {"field": item}
        fld = item.get("field")
        direction = str(item.get("direction", "asc")).upper()
        if direction not in {"ASC", "DESC"}:
            raise CompileError("order_by direction must be 'asc' or 'desc'.")
        if fld in known:
            order_parts.append(f"{_q(fld)} {direction}")
        else:
            ent_name, kind, obj = model.resolve(fld, base.name)
            expr = f"{_q(ent_name)}.{_q(obj.column)}"
            order_parts.append(f"{expr} {direction}")
    if order_parts:
        sql += "\nORDER BY " + ", ".join(order_parts)

    # ---- limit --------------------------------------------------------
    max_limit = int(model.database.get("max_limit", 1000))
    limit = spec.limit or int(model.database.get("default_limit", 200))
    limit = max(1, min(int(limit), max_limit))
    sql += f"\nLIMIT {limit}"

    return Compiled(sql=sql, params=params, columns=ordered_cols)


def run_query(model: Model, raw: dict, conn=None, max_seconds: float | None = None) -> dict:
    """Compile and execute. Returns {spec, sql, params, columns, rows, row_count}."""
    compiled = compile_query(model, raw)
    own = conn is None
    if own:
        conn = guard.connect(model.database["path"], readonly=True)
    try:
        _, rows = guard.run_select(
            conn, compiled.sql, compiled.params,
            max_seconds or float(model.database.get("max_seconds", 10)),
        )
    finally:
        if own:
            conn.close()
    return {
        "entity": raw.get("entity"),
        "sql": compiled.sql,
        "params": compiled.params,
        "columns": compiled.columns,
        "row_count": len(rows),
        "rows": rows,
    }
