"""Human/LLM-facing views of the semantic model: cards, listings, search."""
from __future__ import annotations

import re
from typing import Any

from .model import Entity, Model

_WORD = re.compile(r"[a-z0-9_]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


def list_entities(model: Model) -> list[dict]:
    out = []
    for ent in model.entities.values():
        out.append({
            "entity": ent.name,
            "description": ent.description,
            "grain": ent.grain,
            "synonyms": ent.synonyms,
            "metrics": list(ent.metrics),
            "dimensions": [a.name for a in ent.attributes.values() if a.type != "id"],
        })
    return out


def entity_card(model: Model, name: str) -> str:
    """A compact, token-cheap description of one entity."""
    ent: Entity = model.entity(name)
    lines = [f"# {ent.name} — {ent.description or ent.table}", f"grain: {ent.grain or 'one row per record'}"]
    if ent.synonyms:
        lines.append("also called: " + ", ".join(ent.synonyms))
    if ent.time_dimension:
        td = ent.time_dimension
        lines.append(f"time dimension: {ent.name}.{td.column} ({td.type}) {td.description}".rstrip())

    lines.append("\n## Dimensions")
    for a in ent.attributes.values():
        bits = [f"- {a.name} ({a.type}"]
        if a.unit:
            bits.append(f", {a.unit}")
        bits.append(")")
        row = "".join(bits)
        if a.description:
            row += f": {a.description}"
        if a.synonyms:
            row += f" [also: {', '.join(a.synonyms)}]"
        if a.values:
            pairs = "; ".join(f"{k}={v}" for k, v in list(a.values.items())[:12])
            row += f" values: {pairs}"
        if a.sample_values and not a.values:
            row += f" e.g. {', '.join(str(v) for v in a.sample_values[:6])}"
        if a.pii:
            row += " (PII)"
        lines.append(row)

    if ent.metrics:
        lines.append("\n## Metrics (use these, never recompute by hand)")
        for m in ent.metrics.values():
            row = f"- {m.name}: {m.description or m.agg}"
            if m.unit:
                row += f" ({m.unit})"
            if m.filters:
                row += f" [definition includes: {' AND '.join(m.filters)}]"
            lines.append(row)

    rels = model.neighbours(ent.name)
    if rels:
        lines.append("\n## Joins")
        for other, rel, forward in rels:
            direction = f"{ent.name} → {other}" if forward else f"{other} → {ent.name}"
            lines.append(f"- {direction} ({rel.cardinality}) via {rel.name}: {rel.description}".rstrip())

    if ent.caveats:
        lines.append("\n## Caveats — read before answering")
        lines.extend(f"- {c}" for c in ent.caveats)
    return "\n".join(lines)


def search(model: Model, term: str, limit: int = 10) -> list[dict]:
    """Keyword search over entities, attributes, metrics, synonyms and coded values."""
    q = (term or "").strip().lower()
    if not q:
        return []
    qt = _tokens(q)
    hits: list[tuple[float, dict]] = []

    def score(text: str, base: float) -> float:
        t = (text or "").lower()
        if not t:
            return 0.0
        if t == q:
            return base * 2
        if q in t or t in q:
            return base
        overlap = len(set(qt) & set(_tokens(t)))
        return base * 0.5 * overlap / max(len(qt), 1)

    for ent in model.entities.values():
        s = max(score(ent.name, 8), score(ent.description, 4),
                max((score(x, 7) for x in ent.synonyms), default=0))
        if s > 0:
            hits.append((s, {"kind": "entity", "entity": ent.name, "name": ent.name,
                             "why": "entity name/description/synonym"}))
        for a in ent.attributes.values():
            s = max(score(a.name, 6), score(a.description, 3),
                    max((score(x, 5) for x in a.synonyms), default=0))
            if s > 0:
                hits.append((s, {"kind": "dimension", "entity": ent.name, "name": a.name,
                                 "why": "attribute", "type": a.type}))
            for stored, meaning in (a.values or {}).items():
                if q in str(stored).lower() or q in str(meaning).lower():
                    hits.append((9.0, {"kind": "value", "entity": ent.name, "name": a.name,
                                       "stored_value": stored, "meaning": meaning,
                                       "why": "coded value"}))
        for m in ent.metrics.values():
            s = max(score(m.name, 7), score(m.description, 4),
                    max((score(x, 6) for x in m.synonyms), default=0))
            if s > 0:
                hits.append((s, {"kind": "metric", "entity": ent.name, "name": m.name,
                                 "why": "metric name/description/synonym"}))

    hits.sort(key=lambda h: -h[0])
    seen, out = set(), []
    for _, hit in hits:
        key = (hit["kind"], hit["entity"], hit["name"], hit.get("stored_value"))
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
        if len(out) >= limit:
            break
    return out


def glossary(model: Model, term: str | None = None) -> dict[str, Any]:
    if not term:
        return model.glossary
    q = term.lower()
    return {k: v for k, v in model.glossary.items()
            if q in k.lower() or q in str(v).lower()}
