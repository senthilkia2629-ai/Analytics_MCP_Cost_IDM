"""Step 1 of the workflow: profile the SQLite file and draft a semantic model.

    python -m tools.introspect --db data/shop.db --draft semantic/model.draft.yaml

It writes a machine-readable profile (row counts, null rates, cardinality,
sample values, foreign keys) and a *starting* model.yaml you then edit by
hand. The profile is the raw material; the judgement is yours.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

import yaml

from . import guard

DATE_HINT = re.compile(r"(date|_at$|_on$|time|day|month|year)", re.I)
ID_HINT = re.compile(r"(^id$|_id$|^key$|_key$|uuid)", re.I)
MONEY_HINT = re.compile(r"(amount|price|revenue|cost|total|value|fee|salary|spend)", re.I)


def _singular(name: str) -> str:
    for suf, rep in (("ies", "y"), ("ses", "s"), ("s", "")):
        if name.lower().endswith(suf) and len(name) > len(suf) + 1:
            return name[: -len(suf)] + rep
    return name


def _infer_type(decl: str, col: str, distinct: int | None) -> str:
    d = (decl or "").upper()
    if ID_HINT.search(col):
        return "id"
    if DATE_HINT.search(col):
        return "timestamp" if re.search(r"(time|_at$)", col, re.I) else "date"
    if "INT" in d or "REAL" in d or "NUM" in d or "DEC" in d or "FLOA" in d or "DOUB" in d:
        return "number"
    if "BOOL" in d:
        return "boolean"
    if distinct is not None and 0 < distinct <= 25:
        return "category"
    return "string"


def profile_table(conn: sqlite3.Connection, table: str, sample_limit: int = 20_000) -> dict:
    cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    fks = conn.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
    total = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]

    columns = []
    for cid, name, decl, notnull, default, pk in cols:
        info = {"name": name, "declared_type": decl, "primary_key": bool(pk),
                "not_null": bool(notnull), "default": default}
        try:
            row = conn.execute(
                f'SELECT COUNT(*), COUNT("{name}"), COUNT(DISTINCT "{name}"), '
                f'MIN("{name}"), MAX("{name}") FROM '
                f'(SELECT "{name}" FROM "{table}" LIMIT {int(sample_limit)})'
            ).fetchone()
            info.update(sampled=total > sample_limit, non_null=row[1],
                        null_rate=round(1 - (row[1] / row[0]), 4) if row[0] else None,
                        distinct=row[2], min=row[3], max=row[4])
            if row[2] is not None and row[2] <= 25:
                vals = conn.execute(
                    f'SELECT "{name}", COUNT(*) c FROM "{table}" GROUP BY 1 '
                    f'ORDER BY c DESC LIMIT 25'
                ).fetchall()
                info["top_values"] = [{"value": v, "rows": c} for v, c in vals]
            else:
                info["sample_values"] = [
                    r[0] for r in conn.execute(
                        f'SELECT DISTINCT "{name}" FROM "{table}" '
                        f'WHERE "{name}" IS NOT NULL LIMIT 5'
                    ).fetchall()
                ]
        except sqlite3.Error as exc:
            info["error"] = str(exc)
        info["suggested_type"] = _infer_type(decl, name, info.get("distinct"))
        columns.append(info)

    return {
        "table": table,
        "rows": total,
        "columns": columns,
        "foreign_keys": [
            {"from_column": r[3], "to_table": r[2], "to_column": r[4]} for r in fks
        ],
        "indexes": [r[1] for r in conn.execute(f'PRAGMA index_list("{table}")').fetchall()],
    }


def profile(db_path: str | Path, sample_limit: int = 20_000) -> dict:
    conn = guard.connect(db_path, readonly=True)
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()]
        return {"database": str(db_path), "tables": [profile_table(conn, t, sample_limit) for t in tables]}
    finally:
        conn.close()


def draft_model(prof: dict) -> dict:
    """A first-pass model.yaml: entities, attributes, FK joins. Metrics are left to you."""
    entities, relationships, names = {}, [], {}
    for tbl in prof["tables"]:
        ent = _singular(tbl["table"])
        names[tbl["table"]] = ent
        attrs, pk = {}, None
        for c in tbl["columns"]:
            if c.get("primary_key"):
                pk = c["name"]
            a = {"column": c["name"], "type": c.get("suggested_type", "string")}
            if c.get("top_values"):
                a["values"] = {str(v["value"]): "" for v in c["top_values"][:12]}
            elif c.get("sample_values"):
                a["sample_values"] = c["sample_values"]
            if MONEY_HINT.search(c["name"]) and a["type"] == "number":
                a["unit"] = "currency"
            attrs[c["name"]] = a
        pk = pk or next((n for n in attrs if n.lower().endswith("_id")), None) or "id"
        ent_def = {
            "table": tbl["table"],
            "primary_key": pk,
            "grain": "one row per " + ent,
            "description": "",  # TODO: one sentence a business user would recognise
            "attributes": attrs,
            "metrics": {f"{ent}_count": {"agg": "count", "column": "*",
                                         "description": f"Number of {ent} rows."}},
        }
        for c in tbl["columns"]:
            if c.get("suggested_type") in {"date", "timestamp"}:
                ent_def["time_dimension"] = {"column": c["name"],
                                             "type": c["suggested_type"]}
                break
        entities[ent] = ent_def

    for tbl in prof["tables"]:
        for fk in tbl["foreign_keys"]:
            to_ent = names.get(fk["to_table"])
            if not to_ent:
                continue
            relationships.append({
                "name": f"{names[tbl['table']]}_to_{to_ent}",
                "from": names[tbl["table"]],
                "from_column": fk["from_column"],
                "to": to_ent,
                "to_column": fk["to_column"],
                "cardinality": "many_to_one",
            })

    return {
        "version": 1,
        "database": {"path": prof["database"], "default_limit": 200, "max_limit": 1000,
                     "max_seconds": 10},
        "entities": entities,
        "relationships": relationships,
        "glossary": {},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile a SQLite DB and draft a semantic model.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default="profiling.json")
    ap.add_argument("--draft", default="semantic/model.draft.yaml")
    ap.add_argument("--sample-limit", type=int, default=20_000)
    args = ap.parse_args()

    prof = profile(args.db, args.sample_limit)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(prof, indent=2, default=str), encoding="utf-8")

    draft = draft_model(prof)
    Path(args.draft).parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# DRAFT semantic model - generated by tools/introspect.py.\n"
        "# Edit by hand: descriptions, synonyms, metric definitions, caveats.\n"
        "# Never ship this file unedited.\n"
    )
    Path(args.draft).write_text(
        header + yaml.safe_dump(draft, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    print(f"profiled {len(prof['tables'])} tables -> {args.out}")
    print(f"draft model -> {args.draft}")


if __name__ == "__main__":
    main()
