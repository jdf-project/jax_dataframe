"""Operation decorators and classes for JDF."""

from __future__ import annotations
from typing import Callable, List, Union, Optional, Any, Tuple
from dataclasses import dataclass
import jax.numpy as jnp
from jdf.traceable import TraceableFunction, traceable


@dataclass
class OpFunction:
    """Represents a JAX function wrapped for use with column names.
    
    This wraps a pure JAX function with column specifications,
    created by the @op decorator.
    """
    func: Callable  # The pure JAX function
    inputs: tuple  # Column specifications
    output_name: Optional[str] = None
    _over_cols: Optional[list] = None  # Partition columns for window operations
    
    def alias(self, name: str) -> OpFunction:
        """Set the output column name."""
        # Create new instance to maintain immutability
        return OpFunction(
            func=self.func,
            inputs=self.inputs,
            output_name=name,
            _over_cols=self._over_cols
        )
    
    def over(self, *by: str) -> OpFunction:
        """Apply this operation over groups defined by columns.
        
        Args:
            by: Column names to partition by
            
        Returns:
            New OpFunction with partition columns set
            
        Example:
            >>> ols_residuals(["f1", "f2"], "target").over("date").alias("residuals")
        """
        # Create new instance to maintain immutability
        return OpFunction(
            func=self.func,
            inputs=self.inputs,
            output_name=self.output_name,
            _over_cols=list(by)
        )
    
    def __repr__(self) -> str:
        func_name = getattr(self.func, '__name__', 'func')
        output = self.output_name or f"{func_name}_result"
        repr_str = f"{func_name}{self.inputs} -> {output}"
        if self._over_cols:
            repr_str += f" over {self._over_cols}"
        return repr_str


def op(func: Callable) -> Callable:
    """Decorator that makes a JAX function work with column names.
    
    Usage:
        @op
        def zscore(x: jnp.ndarray) -> jnp.ndarray:
            return (x - jnp.mean(x)) / jnp.std(x)
        
        # Then use as:
        df.groupby("date").map(zscore("signal").alias("signal_z"))
    
    For multi-argument functions:
        @op
        def residualize(X: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
            beta = jnp.linalg.solve(X.T @ X, X.T @ y)
            return y - X @ beta
        
        # Use as:
        df.groupby("date").map(
            residualize(["factor1", "factor2"], "signal").alias("residual")
        )
    """
    # Make the function traceable
    if not isinstance(func, TraceableFunction):
        traceable_func = traceable(func.__name__)(func)
    else:
        traceable_func = func
    
    def make_operation(*args) -> OpFunction:
        """Factory function that creates an OpFunction with column specs."""
        return OpFunction(func=traceable_func, inputs=args)
    
    # Preserve function metadata
    make_operation.__name__ = func.__name__
    make_operation.__doc__ = func.__doc__
    make_operation._jax_func = traceable_func  # Store traceable function
    
    return make_operation


def prepare_inputs(data: dict[str, jnp.ndarray], inputs: tuple, mask: jnp.ndarray) -> list:
    """Prepare inputs for a JAX function based on column specifications.
    
    Args:
        data: Dictionary of column arrays
        inputs: Tuple specifying which columns to use
        mask: Boolean mask for selecting rows (for groupby)
    
    Returns:
        List of arguments to pass to the JAX function
    """
    prepared = []
    
    for input_spec in inputs:
        if isinstance(input_spec, str):
            # Single column
            prepared.append(data[input_spec][mask])
        elif isinstance(input_spec, list):
            # Multiple columns to stack into matrix
            arrays = [data[col][mask] for col in input_spec]
            prepared.append(jnp.column_stack(arrays))
        else:
            raise ValueError(f"Invalid input specification: {input_spec}")
    
    return prepared