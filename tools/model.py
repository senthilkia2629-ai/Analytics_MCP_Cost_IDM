"""Load and validate the semantic model (semantic/model.yaml).

The YAML is the ontology + semantic layer: entities, attributes, metrics,
relationships, synonyms, caveats. This module turns it into typed objects
and fails loudly on mistakes, so a broken model never reaches the LLM.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
AGGS = {"count", "count_distinct", "sum", "avg", "min", "max", "expression", "ratio"}
CARDINALITIES = {"many_to_one", "one_to_many", "one_to_one", "many_to_many"}


class ModelError(ValueError):
    """Raised when the semantic model is invalid."""


def _ident(value: str, where: str) -> str:
    if not isinstance(value, str) or not IDENT.match(value):
        raise ModelError(f"{where}: '{value}' is not a valid identifier.")
    return value


@dataclass
class TimeDimension:
    column: str
    type: str = "date"          # date | timestamp
    description: str = ""


@dataclass
class Attribute:
    name: str
    column: str
    type: str = "string"        # id | string | number | category | boolean | date | timestamp
    description: str = ""
    synonyms: list[str] = field(default_factory=list)
    unit: str | None = None
    pii: bool = False
    values: dict[str, str] = field(default_factory=dict)   # stored value -> meaning
    sample_values: list[Any] = field(default_factory=list)
    references: str | None = None                          # "entity.attribute"


@dataclass
class Metric:
    name: str
    agg: str
    column: str | None = None
    expression: str | None = None
    description: str = ""
    synonyms: list[str] = field(default_factory=list)
    filters: list[str] = field(default_factory=list)       # SQL fragments, {alias} available
    numerator: str | None = None
    denominator: str | None = None
    unit: str | None = None


@dataclass
class Entity:
    name: str
    table: str
    primary_key: str
    grain: str = ""
    description: str = ""
    synonyms: list[str] = field(default_factory=list)
    attributes: dict[str, Attribute] = field(default_factory=dict)
    metrics: dict[str, Metric] = field(default_factory=dict)
    time_dimension: TimeDimension | None = None
    caveats: list[str] = field(default_factory=list)
    default_filters: list[str] = field(default_factory=list)

    def attr(self, name: str) -> Attribute:
        if name not in self.attributes:
            raise ModelError(f"Entity '{self.name}' has no attribute '{name}'.")
        return self.attributes[name]

    def metric(self, name: str) -> Metric:
        if name not in self.metrics:
            raise ModelError(f"Entity '{self.name}' has no metric '{name}'.")
        return self.metrics[name]


@dataclass
class Relationship:
    name: str
    from_entity: str
    from_column: str
    to_entity: str
    to_column: str
    cardinality: str = "many_to_one"   # from -> to
    description: str = ""


@dataclass
class Model:
    version: int
    database: dict
    entities: dict[str, Entity]
    relationships: list[Relationship]
    glossary: dict[str, Any] = field(default_factory=dict)

    # ---- lookups -------------------------------------------------------
    def entity(self, name: str) -> Entity:
        if name not in self.entities:
            raise ModelError(
                f"Unknown entity '{name}'. Known entities: {', '.join(self.entities)}."
            )
        return self.entities[name]

    def resolve(self, ref: str, base: str | None = None):
        """Resolve 'entity.field' or a bare field name.

        Returns (entity_name, kind, object) where kind is 'attribute' or 'metric'.
        """
        if "." in ref:
            ent_name, _, field_name = ref.partition(".")
            ent = self.entity(ent_name)
            if field_name in ent.attributes:
                return ent.name, "attribute", ent.attributes[field_name]
            if field_name in ent.metrics:
                return ent.name, "metric", ent.metrics[field_name]
            raise ModelError(f"'{ref}' not found on entity '{ent_name}'.")

        candidates = []
        if base:
            ent = self.entity(base)
            if ref in ent.attributes:
                candidates.append((ent.name, "attribute", ent.attributes[ref]))
            if ref in ent.metrics:
                candidates.append((ent.name, "metric", ent.metrics[ref]))
        if not candidates:
            for ent in self.entities.values():
                if ref in ent.attributes:
                    candidates.append((ent.name, "attribute", ent.attributes[ref]))
                if ref in ent.metrics:
                    candidates.append((ent.name, "metric", ent.metrics[ref]))
        if not candidates:
            raise ModelError(f"'{ref}' is not defined anywhere in the semantic model.")
        if len(candidates) > 1:
            names = ", ".join(f"{c[0]}.{c[2].name}" for c in candidates)
            raise ModelError(f"'{ref}' is ambiguous ({names}). Qualify it as entity.field.")
        return candidates[0]

    # ---- relationship graph -------------------------------------------
    def neighbours(self, entity: str) -> list[tuple[str, Relationship, bool]]:
        """(other_entity, relationship, moving_from_from_side)."""
        out = []
        for rel in self.relationships:
            if rel.from_entity == entity:
                out.append((rel.to_entity, rel, True))
            elif rel.to_entity == entity:
                out.append((rel.from_entity, rel, False))
        return out

    def join_path(self, base: str, target: str) -> list[tuple[str, Relationship, bool, str]]:
        """Shortest join path base -> target as (entity, rel, forward, parent) steps."""
        if base == target:
            return []
        prev: dict[str, tuple | None] = {base: None}
        queue: deque[str] = deque([base])
        while queue:
            node = queue.popleft()
            for other, rel, forward in self.neighbours(node):
                if other in prev:
                    continue
                prev[other] = (node, rel, forward)
                if other == target:
                    path = []
                    cur = target
                    while prev[cur] is not None:
                        parent, rel_, fwd = prev[cur]
                        path.append((cur, rel_, fwd, parent))
                        cur = parent
                    path.reverse()
                    return path
                queue.append(other)
        raise ModelError(f"No relationship path from '{base}' to '{target}'.")


# ----------------------------------------------------------------------
def _as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def load_model(path: str | Path) -> Model:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return parse_model(raw)


def parse_model(raw: dict) -> Model:
    if not isinstance(raw, dict):
        raise ModelError("model.yaml must be a mapping at the top level.")

    database = raw.get("database") or {}
    if not database.get("path"):
        raise ModelError("database.path is required in model.yaml.")

    entities: dict[str, Entity] = {}
    for name, spec in (raw.get("entities") or {}).items():
        _ident(name, "entity")
        spec = spec or {}
        table = spec.get("table") or name
        pk = spec.get("primary_key")
        if not pk:
            raise ModelError(f"entity '{name}': primary_key is required.")

        attributes: dict[str, Attribute] = {}
        for aname, aspec in (spec.get("attributes") or {}).items():
            _ident(aname, f"entity '{name}' attribute")
            aspec = aspec or {}
            attributes[aname] = Attribute(
                name=aname,
                column=aspec.get("column", aname),
                type=aspec.get("type", "string"),
                description=aspec.get("description", ""),
                synonyms=_as_list(aspec.get("synonyms")),
                unit=aspec.get("unit"),
                pii=bool(aspec.get("pii", False)),
                values=aspec.get("values") or {},
                sample_values=_as_list(aspec.get("sample_values")),
                references=aspec.get("references"),
            )
        if pk not in attributes:
            raise ModelError(f"entity '{name}': primary_key '{pk}' is not listed in attributes.")

        metrics: dict[str, Metric] = {}
        for mname, mspec in (spec.get("metrics") or {}).items():
            _ident(mname, f"entity '{name}' metric")
            mspec = mspec or {}
            agg = mspec.get("agg", "sum")
            if agg not in AGGS:
                raise ModelError(f"entity '{name}' metric '{mname}': agg '{agg}' not in {sorted(AGGS)}.")
            if agg in {"sum", "avg", "min", "max", "count_distinct"} and not mspec.get("column"):
                raise ModelError(f"entity '{name}' metric '{mname}': agg '{agg}' needs a column.")
            if agg == "expression" and not mspec.get("expression"):
                raise ModelError(f"entity '{name}' metric '{mname}': agg 'expression' needs an expression.")
            metrics[mname] = Metric(
                name=mname,
                agg=agg,
                column=mspec.get("column"),
                expression=mspec.get("expression"),
                description=mspec.get("description", ""),
                synonyms=_as_list(mspec.get("synonyms")),
                filters=_as_list(mspec.get("filters")),
                numerator=mspec.get("numerator"),
                denominator=mspec.get("denominator"),
                unit=mspec.get("unit"),
            )

        td = spec.get("time_dimension")
        time_dim = TimeDimension(**td) if isinstance(td, dict) and td.get("column") else None

        entities[name] = Entity(
            name=name,
            table=table,
            primary_key=pk,
            grain=spec.get("grain", ""),
            description=spec.get("description", ""),
            synonyms=_as_list(spec.get("synonyms")),
            attributes=attributes,
            metrics=metrics,
            time_dimension=time_dim,
            caveats=_as_list(spec.get("caveats")),
            default_filters=_as_list(spec.get("default_filters")),
        )

    relationships: list[Relationship] = []
    for i, spec in enumerate(raw.get("relationships") or []):
        spec = spec or {}
        rel = Relationship(
            name=spec.get("name") or f"rel_{i}",
            from_entity=spec.get("from"),
            from_column=spec.get("from_column"),
            to_entity=spec.get("to"),
            to_column=spec.get("to_column"),
            cardinality=spec.get("cardinality", "many_to_one"),
            description=spec.get("description", ""),
        )
        if rel.cardinality not in CARDINALITIES:
            raise ModelError(f"relationship '{rel.name}': bad cardinality '{rel.cardinality}'.")
        for ent, col in ((rel.from_entity, rel.from_column), (rel.to_entity, rel.to_column)):
            if ent not in entities:
                raise ModelError(f"relationship '{rel.name}': unknown entity '{ent}'.")
            if col not in entities[ent].attributes:
                raise ModelError(
                    f"relationship '{rel.name}': column '{col}' is not an attribute of '{ent}'."
                )
        relationships.append(rel)

    model = Model(
        version=int(raw.get("version", 1)),
        database=database,
        entities=entities,
        relationships=relationships,
        glossary=raw.get("glossary") or {},
    )

    # metric cross-checks that need the whole model
    for ent in model.entities.values():
        for metric in ent.metrics.values():
            if metric.agg == "ratio":
                for part in (metric.numerator, metric.denominator):
                    if not part:
                        raise ModelError(f"metric '{ent.name}.{metric.name}': ratio needs numerator and denominator.")
                    if part not in ent.metrics:
                        raise ModelError(
                            f"metric '{ent.name}.{metric.name}': ratio part '{part}' is not a metric of '{ent.name}'."
                        )
    return model
