"""Keyed table support for JDF, following KDB's model.

INTERNAL USE ONLY: This module is for internal optimization and should not be
used directly by users. Use the join methods with 'on' parameters instead:
    df.lj(right, on='column')  # Instead of right.xkey('column')

A keyed table is conceptually a dictionary mapping key columns to value columns.
This enables efficient joins and lookups with first-match semantics.
"""

from __future__ import annotations
from typing import List, Tuple, Optional, TYPE_CHECKING
from dataclasses import dataclass

if TYPE_CHECKING:
    from jdf.dataframe import DataFrame


@dataclass
class KeyedDataFrame:
    """DataFrame with designated key columns (like KDB keyed table).
    
    In KDB, a keyed table is a dictionary where:
    - Keys are a table of the key columns
    - Values are a table of the non-key columns
    
    This enables:
    - Efficient left joins (first match semantics)
    - Direct key lookups
    - Upsert operations
    
    Attributes:
        frame: The underlying DataFrame
        key_columns: List of column names that form the key
    """
    
    frame: DataFrame
    key_columns: List[str]
    
    def __post_init__(self):
        """Validate that key columns exist in the DataFrame."""
        if not self.key_columns:
            raise ValueError("KeyedDataFrame requires at least one key column")
        
        if self.frame.schema:
            missing = [k for k in self.key_columns if k not in self.frame.schema.columns]
            if missing:
                raise ValueError(f"Key columns {missing} not found in DataFrame schema")
    
    def to_dict_structure(self) -> Tuple[List[str], List[str]]:
        """Return (key_columns, value_columns) structure.
        
        Returns:
            Tuple of (key column names, value column names)
        """
        if not self.frame.schema:
            raise ValueError("Cannot determine dict structure without schema")
        
        value_cols = [c for c in self.frame.schema.columns if c not in self.key_columns]
        return self.key_columns, value_cols
    
    def get_key_frame(self) -> DataFrame:
        """Get DataFrame containing only key columns."""
        return self.frame.select(*self.key_columns)
    
    def get_value_frame(self) -> DataFrame:
        """Get DataFrame containing only value columns."""
        _, value_cols = self.to_dict_structure()
        if not value_cols:
            raise ValueError("No value columns in keyed DataFrame")
        return self.frame.select(*value_cols)
    
    def __repr__(self) -> str:
        """String representation of KeyedDataFrame."""
        return f"KeyedDataFrame(keys={self.key_columns}, frame={self.frame})"
    
    @property
    def schema(self):
        """Pass through to underlying frame's schema."""
        return self.frame.schema
    
    @property
    def name(self):
        """Pass through to underlying frame's name."""
        return self.frame.name
    
    def collect(self, data=None):
        """Collect the keyed DataFrame.
        
        Returns the underlying frame's collection result.
        """
        return self.frame.collect(data)