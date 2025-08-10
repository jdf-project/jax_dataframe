"""Lazy expression system for JDF."""

from __future__ import annotations
from typing import Any, Optional, Union, Literal
from dataclasses import dataclass
import jax.numpy as jnp
import numpy as np

@dataclass
class Expr:
    """Base class for expressions in JDF."""
    
    def __add__(self, other: Union[Expr, Any]) -> Expr:
        return BinaryOp(self, "+", _ensure_expr(other))
    
    def __sub__(self, other: Union[Expr, Any]) -> Expr:
        return BinaryOp(self, "-", _ensure_expr(other))
    
    def __mul__(self, other: Union[Expr, Any]) -> Expr:
        return BinaryOp(self, "*", _ensure_expr(other))
    
    def __truediv__(self, other: Union[Expr, Any]) -> Expr:
        return BinaryOp(self, "/", _ensure_expr(other))
    
    def __eq__(self, other: Union[Expr, Any]) -> Expr:
        return BinaryOp(self, "==", _ensure_expr(other))
    
    def __ne__(self, other: Union[Expr, Any]) -> Expr:
        return BinaryOp(self, "!=", _ensure_expr(other))
    
    def __lt__(self, other: Union[Expr, Any]) -> Expr:
        return BinaryOp(self, "<", _ensure_expr(other))
    
    def __le__(self, other: Union[Expr, Any]) -> Expr:
        return BinaryOp(self, "<=", _ensure_expr(other))
    
    def __gt__(self, other: Union[Expr, Any]) -> Expr:
        return BinaryOp(self, ">", _ensure_expr(other))
    
    def __ge__(self, other: Union[Expr, Any]) -> Expr:
        return BinaryOp(self, ">=", _ensure_expr(other))
    
    def alias(self, name: str) -> Expr:
        """Rename the output of this expression."""
        return Alias(self, name)
    
    
    def rolling(self, window_size: Optional[int] = None, period: Optional[str] = None, 
                index_column: Optional[str] = None, min_periods: int = 1, 
                center: bool = False) -> 'RollingExpr':
        """Create a rolling window over this expression.
        
        Args:
            window_size: Size of the rolling window (for row-based windows)
            period: Time period for the window (e.g., "5m", "1h", "1d")
            index_column: Column containing timestamps for time-based windows
            min_periods: Minimum number of values in window
            center: Whether to center the window
            
        Returns:
            RollingExpr that supports .agg() and .over()
            
        Examples:
            # Row-based rolling
            col("price").rolling(window_size=20).agg(mean)
            
            # Time-based rolling
            col("price").rolling(period="5m", index_column="timestamp").agg(mean)
        """
        # Validate parameters
        if window_size is None and period is None:
            raise ValueError("Either window_size or period must be specified")
        if window_size is not None and period is not None:
            raise ValueError("Cannot specify both window_size and period")
        if period is not None and index_column is None:
            raise ValueError("index_column must be specified when using period")
            
        return RollingExpr(self, window_size=window_size, period=period, 
                          index_column=index_column, min_periods=min_periods, 
                          center=center)
    
    def cum(self) -> 'CumulativeExpr':
        """Create a cumulative/expanding window over this expression.
        
        Returns:
            CumulativeExpr that supports .agg() and .over()
        """
        return CumulativeExpr(self)
    
    def cumulative(self) -> 'CumulativeExpr':
        """Alias for cum() - create a cumulative/expanding window."""
        return self.cum()
    
    def over(self, *by: str) -> 'OverExpr':
        """Apply this expression over groups defined by columns.
        
        Args:
            by: Column names to partition by
            
        Returns:
            OverExpr representing a windowed operation
        """
        return OverExpr(self, list(by))
    

@dataclass
class Column(Expr):
    """Reference to a column."""
    name: str
    
    def __repr__(self) -> str:
        return f"col('{self.name}')"
    
    
    @property
    def dt(self):
        """Datetime accessor for this column."""
        from jdf.datetime import DatetimeAccessor
        return DatetimeAccessor(self)

@dataclass
class Literal(Expr):
    """Literal value."""
    value: Any
    
    def __repr__(self) -> str:
        return f"lit({self.value})"

@dataclass
class BinaryOp(Expr):
    """Binary operation between two expressions."""
    left: Expr
    op: str
    right: Expr
    
    def __repr__(self) -> str:
        return f"({self.left} {self.op} {self.right})"

@dataclass
class Alias(Expr):
    """Aliased expression."""
    expr: Expr
    name: str
    
    def __repr__(self) -> str:
        return f"{self.expr}.alias('{self.name}')"



def col(name: str) -> Column:
    """Create a column reference expression."""
    return Column(name)

def lit(value: Any) -> Literal:
    """Create a literal value expression."""
    return Literal(value)

def _ensure_expr(value: Union[Expr, Any]) -> Expr:
    """Ensure a value is an expression."""
    if isinstance(value, Expr):
        return value
    return lit(value)


@dataclass
class RollingExpr(Expr):
    """Expression representing a rolling window operation."""
    expr: Expr
    window_size: Optional[int] = None  # For row-based windows
    period: Optional[str] = None  # For time-based windows (e.g., "5m", "1h")
    index_column: Optional[str] = None  # Column containing timestamps
    min_periods: int = 1
    center: bool = False
    _agg_func: Optional[Any] = None
    _over_cols: Optional[list] = None
    
    def agg(self, func: Any) -> 'RollingExpr':
        """Apply an aggregation function to the rolling window.
        
        Args:
            func: Either an OpFunction from @op decorator (e.g., my_sum("col"))
                 or a raw function
            
        Returns:
            Self with aggregation function set
        """
        new_expr = RollingExpr(
            expr=self.expr,
            window_size=self.window_size,
            period=self.period,
            index_column=self.index_column,
            min_periods=self.min_periods,
            center=self.center,
            _agg_func=func,
            _over_cols=self._over_cols
        )
        return new_expr
    
    def over(self, *by: str) -> 'RollingExpr':
        """Apply rolling window partitioned by columns.
        
        Args:
            by: Column names to partition by
            
        Returns:
            Self with partition columns set
        """
        new_expr = RollingExpr(
            expr=self.expr,
            window_size=self.window_size,
            period=self.period,
            index_column=self.index_column,
            min_periods=self.min_periods,
            center=self.center,
            _agg_func=self._agg_func,
            _over_cols=list(by)
        )
        return new_expr
    
    def __repr__(self) -> str:
        parts = [f"{self.expr}.rolling("]
        if self.window_size is not None:
            parts.append(f"{self.window_size}")
        elif self.period is not None:
            parts.append(f'period="{self.period}", index_column="{self.index_column}"')
        parts.append(")")
        if self._agg_func:
            func_name = getattr(self._agg_func, '__name__', 'func')
            parts.append(f".agg({func_name})")
        if self._over_cols:
            parts.append(f".over({', '.join(self._over_cols)})")
        return ''.join(parts)


@dataclass
class CumulativeExpr(Expr):
    """Expression representing a cumulative/expanding window operation."""
    expr: Expr
    _agg_func: Optional[Any] = None
    _over_cols: Optional[list] = None
    
    def agg(self, func: Any) -> 'CumulativeExpr':
        """Apply an aggregation function to the cumulative window.
        
        Args:
            func: UDF function decorated with @op
            
        Returns:
            Self with aggregation function set
        """
        new_expr = CumulativeExpr(
            expr=self.expr,
            _agg_func=func,
            _over_cols=self._over_cols
        )
        return new_expr
    
    def over(self, *by: str) -> 'CumulativeExpr':
        """Apply cumulative window partitioned by columns.
        
        Args:
            by: Column names to partition by
            
        Returns:
            Self with partition columns set
        """
        new_expr = CumulativeExpr(
            expr=self.expr,
            _agg_func=self._agg_func,
            _over_cols=list(by)
        )
        return new_expr
    
    def __repr__(self) -> str:
        parts = [f"{self.expr}.cum()"]
        if self._agg_func:
            func_name = getattr(self._agg_func, '__name__', 'func')
            parts.append(f".agg({func_name})")
        if self._over_cols:
            parts.append(f".over({', '.join(self._over_cols)})")
        return ''.join(parts)


@dataclass  
class OverExpr(Expr):
    """Expression representing a windowed operation over groups."""
    expr: Expr
    by: list
    
    def __repr__(self) -> str:
        by_str = ', '.join(self.by)
        return f"{self.expr}.over({by_str})"


