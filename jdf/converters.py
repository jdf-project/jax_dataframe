"""Conversion utilities between JDF and Polars."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any, Optional
import polars as pl

if TYPE_CHECKING:
    from jdf.dataframe import DataFrame

def from_polars(df: pl.DataFrame, name: Optional[str] = None) -> DataFrame:
    """Convert a Polars DataFrame to JDF DataFrame.
    
    Args:
        df: Polars DataFrame to convert
        name: Optional name for the DataFrame (used when collecting with external data)
    """
    from jdf.dataframe import DataFrame
    return DataFrame(data=df, name=name)


def from_schema(schema: Any, name: str) -> DataFrame:
    """Create a JDF DataFrame from just a schema (no data).
    
    Args:
        schema: Schema defining columns and types
        name: Name for the DataFrame (required for collecting with external data)
    """
    from jdf.dataframe import DataFrame
    from jdf.types import Schema
    
    if not isinstance(schema, Schema):
        raise ValueError("schema must be a Schema instance")
    
    if name is None:
        raise ValueError("name is required when creating DataFrame from schema")
    
    return DataFrame(schema=schema, name=name)