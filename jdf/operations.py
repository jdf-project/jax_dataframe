"""DataFrame operations for JDF."""

from __future__ import annotations
from typing import Any, Sequence
from dataclasses import dataclass
from jdf.expression import Expr

# Import groupby operations for registration
from jdf.groupby import GroupByAgg

@dataclass
class Operation:
    """Base class for DataFrame operations."""
    pass

@dataclass
class Select(Operation):
    """Select columns operation."""
    expressions: Sequence[Expr]
    
    def __repr__(self) -> str:
        exprs = ", ".join(str(e) for e in self.expressions)
        return f"Select({exprs})"

@dataclass
class Filter(Operation):
    """Filter rows operation."""
    predicate: Expr
    
    def __repr__(self) -> str:
        return f"Filter({self.predicate})"

@dataclass
class WithColumns(Operation):
    """Add or modify columns operation.
    
    Can contain:
    - Expr objects for element-wise operations
    - ops.Operation objects from @op decorated functions for column-wise operations
    """
    expressions: Sequence[Any]  # Can be Expr or ops.Operation
    
    def __repr__(self) -> str:
        exprs = ", ".join(str(e) for e in self.expressions)
        return f"WithColumns({exprs})"


@dataclass
class Sort(Operation):
    """Sort operation."""
    by: Sequence[Expr]
    descending: bool = False
    
    def __repr__(self) -> str:
        by_str = ", ".join(str(e) for e in self.by)
        return f"Sort(by=[{by_str}], descending={self.descending})"

@dataclass
class Join(Operation):
    """Join operation."""
    other: Any
    on: Sequence[str]
    how: str = "inner"
    
    def __repr__(self) -> str:
        on_str = ", ".join(self.on)
        return f"Join(on=[{on_str}], how='{self.how}')"