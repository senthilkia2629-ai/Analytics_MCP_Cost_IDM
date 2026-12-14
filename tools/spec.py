"""Typed query spec — the one shape the LLM is allowed to produce.

Using a pydantic model here means the MCP client receives a real JSON schema
for the tool, instead of a free-form object it has to guess at.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Op = Literal["=", "!=", ">", ">=", "<", "<=", "in", "not_in", "like", "contains",
             "between", "is_null", "is_not_null"]


class Filter(BaseModel):
    field: str = Field(description="Attribute reference, e.g. 'order.status'.")
    op: Op = Field(default="=", description="Comparison operator.")
    value: Any = Field(default=None, description="Value, or a list for in/not_in/between.")


class TimeRange(BaseModel):
    start: str | None = Field(default=None, description="Inclusive start, 'YYYY-MM-DD'.")
    end: str | None = Field(default=None, description="Inclusive end, 'YYYY-MM-DD'.")
    field: str | None = Field(default=None, description="Time attribute; defaults to the entity's time dimension.")
    grain: Literal["day", "week", "month", "quarter", "year"] | None = Field(
        default=None, description="Bucket the time axis, e.g. 'month'.")


class OrderBy(BaseModel):
    field: str = Field(description="A selected metric or dimension name.")
    direction: Literal["asc", "desc"] = "asc"


class QuerySpec(BaseModel):
    """One semantic query."""

    entity: str = Field(description="Base entity, e.g. 'order'.")
    metrics: list[str] = Field(default_factory=list, description="Metric names on that entity.")
    dimensions: list[str] = Field(default_factory=list, description="'entity.attribute' groupings.")
    filters: list[Filter] = Field(default_factory=list)
    time_range: TimeRange | None = None
    order_by: list[OrderBy] = Field(default_factory=list)
    limit: int | None = Field(default=None, description="Rows to return; clamped by the model.")

    def to_dict(self) -> dict:
        return self.model_dump(exclude_none=True)
