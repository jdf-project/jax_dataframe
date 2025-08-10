"""Type definitions and schemas for JDF."""

from __future__ import annotations
from typing import Any, Union, Literal, TypeAlias, Optional, Dict
from dataclasses import dataclass, field
import jax.numpy as jnp
import numpy as np
from jdf.dtypes import ColumnType, TemporalType

DType: TypeAlias = Union[
    type[int],
    type[float],
    type[bool],
    type[str],
    np.dtype,
    jnp.dtype,
]

ColumnName: TypeAlias = str
Value: TypeAlias = Any

@dataclass
class Schema:
    """Schema definition for a DataFrame with type metadata."""
    columns: list[str]
    dtypes: dict[str, DType]
    column_types: Dict[str, ColumnType] = field(default_factory=dict)
    
    def __repr__(self) -> str:
        items = []
        for col in self.columns:
            dtype = self.dtypes.get(col)
            col_type = self.column_types.get(col)
            if col_type and col_type.is_temporal:
                # Show temporal type
                items.append(f"{col}: {col_type.semantic_type.value}")
            elif col_type and col_type.is_string:
                items.append(f"{col}: string")
            else:
                items.append(f"{col}: {dtype}")
        return f"Schema({', '.join(items)})"
    
    def validate(self, data: dict[str, Any]) -> bool:
        """Validate that data matches this schema."""
        if set(data.keys()) != set(self.columns):
            return False
        return True
    
    def get_column_type(self, column: str) -> Optional[ColumnType]:
        """Get the column type for a given column."""
        return self.column_types.get(column)
    
    def is_temporal(self, column: str) -> bool:
        """Check if a column is temporal."""
        col_type = self.get_column_type(column)
        return col_type.is_temporal if col_type else False
    
    def is_string(self, column: str) -> bool:
        """Check if a column is a string."""
        col_type = self.get_column_type(column)
        return col_type.is_string if col_type else False

@dataclass  
class ColumnMetadata:
    """Metadata for a single column."""
    name: str
    dtype: DType
    column_type: Optional[ColumnType] = None
    nullable: bool = True
    categorical: bool = False
    
OpType = Literal[
    "select", "filter", "with_columns", "groupby", 
    "agg", "sort", "join", "collect"
]