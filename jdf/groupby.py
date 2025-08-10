"""GroupBy functionality for JDF."""

from __future__ import annotations
from typing import Sequence, TYPE_CHECKING, Callable, List, Dict, Any, Optional, Union
from dataclasses import dataclass
import jax.numpy as jnp
import numpy as np
from jdf.ops import OpFunction, prepare_inputs

if TYPE_CHECKING:
    from jdf.dataframe import DataFrame


@dataclass
class Map:
    """Map a single-column function for groupby operations."""
    func: Callable
    column: str
    output_name: Optional[str] = None
    
    def __call__(self, group_data: dict[str, jnp.ndarray]) -> jnp.ndarray:
        """Apply function to column."""
        return self.func(group_data[self.column])
    
    def alias(self, name: str) -> Map:
        """Set output column name."""
        self.output_name = name
        return self
    
    def __repr__(self) -> str:
        func_name = getattr(self.func, '__name__', 'func')
        return f"Map({func_name} on {self.column})"


@dataclass
class GroupBy:
    """GroupBy object for grouped operations.
    
    Supports two types of operations:
    - agg(): For reduction operations (sum, mean, custom reductions)
    - map(): For transformations within groups
    """
    
    frame: DataFrame
    by: Sequence[str]  # Column names to group by
    
    def agg(self, ops) -> DataFrame:
        """Aggregate using JAX reduction functions.
        
        Accepts a list of OpFunction objects.
        Each operation should reduce its group to a single value.
        
        Example:
            @op
            def sum_op(x: jnp.ndarray) -> jnp.ndarray:
                return jnp.sum(x)
            
            df.groupby("date").agg([
                sum_op("value").alias("total_value"),
                mean_op("volume").alias("avg_volume")
            ])
        """
        from jdf.dataframe import DataFrame
        from jdf.expression import Alias, Column
        
        if not ops:
            raise ValueError("agg() requires at least one operation")
        
        # Handle both list and single operation
        if not isinstance(ops, list):
            ops = [ops]
        
        # Convert expressions to operations
        operations = []
        for i, op in enumerate(ops):
            if isinstance(op, OpFunction):
                # Already an operation
                if op.output_name is None:
                    op.output_name = f"{op.func.__name__}_result_{i}"
                operations.append(op)
            elif isinstance(op, Alias):
                # Handle aliased expressions
                raise ValueError(f"Unsupported expression type in agg(): {type(op.expr)}")
            else:
                raise ValueError(f"agg() requires OpFunction objects, got {type(op)}")
        
        # Create new DataFrame with GroupByAgg operation
        new_frame = DataFrame(
            operations=self.frame._collect_all_operations().copy(),
            data=self.frame.data,  # Preserve original data if available
            schema=self.frame.schema,  # Keep original schema
            name=self.frame.name,
            _parent=self.frame,  # Link to parent frame
            _dependencies=self.frame._dependencies.copy()
        )
        
        op = GroupByAgg(by=self.by, operations=operations)
        new_frame.operations.append(op)
        return new_frame
    

    
    def cumulative(self) -> 'GroupByCumulative':
        """Create a cumulative view within each group.
        
        Cumulative operations accumulate values from the start of each group
        to the current position.
        
        Returns:
            GroupByCumulative object for applying cumulative operations
            
        Example:
            >>> @op
            >>> def sum(x: jnp.ndarray) -> jnp.ndarray:
            >>>     return jnp.sum(x)
            >>> 
            >>> df.groupby("group").cumulative().agg(sum("value").alias("group_running_total"))
        """
        from jdf.rolling import GroupByCumulative
        return GroupByCumulative(
            frame=self.frame,
            by=list(self.by)
        )


@dataclass
class GroupByAgg:
    """Aggregation operation for grouped data."""
    by: Sequence[str]
    operations: List[OpFunction]
    
    def __repr__(self) -> str:
        ops_str = ", ".join(str(op) for op in self.operations)
        return f"GroupByAgg(by={self.by}, ops=[{ops_str}])"




def execute_groupby_agg(
    data: Dict[str, Union[jnp.ndarray, np.ndarray]],
    op: GroupByAgg
) -> Dict[str, Union[jnp.ndarray, np.ndarray]]:
    """Execute a groupby aggregation operation.
    
    This reduces each group to a single value per operation.
    Handles both JAX arrays and numpy arrays (for strings/temporal columns).
    """
    # Get grouping columns
    group_arrays = [data[col] for col in op.by]
    
    # Find unique groups - handle both JAX and numpy arrays
    if len(group_arrays) == 1:
        arr = group_arrays[0]
        if isinstance(arr, np.ndarray) and arr.dtype == np.object_:
            # String or other object column - use numpy
            unique_vals, inverse_indices = np.unique(arr, return_inverse=True)
            n_groups = len(unique_vals)
            group_keys = {op.by[0]: unique_vals}
        else:
            # Numeric/temporal column - use JAX
            unique_vals, inverse_indices = jnp.unique(arr, return_inverse=True, size=None)
            n_groups = len(unique_vals)
            group_keys = {op.by[0]: unique_vals}
    else:
        # For multiple columns - handle mixed types
        arr = group_arrays[0]
        if isinstance(arr, np.ndarray) and arr.dtype == np.object_:
            unique_vals, inverse_indices = np.unique(arr, return_inverse=True)
        else:
            unique_vals, inverse_indices = jnp.unique(arr, return_inverse=True, size=None)
        n_groups = len(unique_vals)
        group_keys = {op.by[0]: unique_vals}
    
    # Result will have one row per group
    result = group_keys.copy()
    
    # Apply each operation
    for operation in op.operations:
        agg_results = []
        
        for group_id in range(n_groups):
            mask = inverse_indices == group_id
            
            # Apply the operation based on type
            
            try:
                if isinstance(operation, Map):
                    # Map operation - apply to single column
                    indices = jnp.where(mask)[0] if isinstance(mask, jnp.ndarray) else np.where(mask)[0]
                    column_data = data[operation.column][indices]
                    agg_value = operation.func(column_data)
                else:
                    # Regular operation with inputs
                    inputs = prepare_inputs(data, operation.inputs, mask)
                    agg_value = operation.func(*inputs)
                
                # Ensure it's a scalar (handle single-element arrays)
                if hasattr(agg_value, 'shape') and agg_value.shape != ():
                    if agg_value.shape == (1,):
                        # Single-element array, extract scalar
                        agg_value = agg_value.item()
                    else:
                        raise ValueError(
                            f"Aggregation '{operation.output_name}' must return a scalar, "
                            f"got shape {agg_value.shape}. Use map() for transformations."
                        )
                agg_results.append(agg_value)
            except Exception as e:
                raise ValueError(f"Error in aggregation '{operation.output_name}': {e}")
        
        result[operation.output_name] = jnp.array(agg_results)
    
    return result



def execute_window_agg(data: dict, expr, by_cols: list) -> jnp.ndarray:
    """Execute window aggregation (for over() expressions).
    
    This applies a UDF function over groups but returns 
    the result for each row (not collapsed like groupby).
    
    Args:
        data: Data dictionary
        expr: Expression to evaluate (can be Agg or any expression with a UDF)
        by_cols: Columns to partition by
    """
    import numpy as np
    from jdf.expression import Column
    from jdf.ops import OpFunction
    
    n_rows = len(next(iter(data.values())))
    
    # Determine what to apply
    if isinstance(expr, OpFunction):
        # User-defined function - can have single or multiple inputs
        agg_func = expr.func
        col_data = None  # Will be prepared per group
        # We'll handle input preparation in the group loop
    else:
        raise ValueError(f"Window aggregation requires OpFunction, got {type(expr)}")
    
    # Get grouping columns
    group_arrays = [data[col] for col in by_cols]
    
    # Find unique groups
    if len(group_arrays) == 1:
        arr = group_arrays[0]
        if isinstance(arr, np.ndarray) and arr.dtype == np.object_:
            unique_vals, inverse_indices = np.unique(arr, return_inverse=True)
        else:
            unique_vals, inverse_indices = jnp.unique(arr, return_inverse=True, size=None)
        n_groups = len(unique_vals)
    else:
        # Multiple grouping columns
        group_keys = []
        for i in range(n_rows):
            key = tuple(
                arr[i].item() if hasattr(arr[i], 'item') else arr[i]
                for arr in group_arrays
            )
            group_keys.append(key)
        
        unique_keys = list(set(group_keys))
        n_groups = len(unique_keys)
        key_to_group = {key: idx for idx, key in enumerate(unique_keys)}
        inverse_indices = jnp.array([key_to_group[key] for key in group_keys])
    
    # Create output array
    output = jnp.zeros(n_rows)
    
    # Apply function to each group
    for group_id in range(n_groups):
        mask = inverse_indices == group_id
        
        # Prepare inputs based on expression type
        if isinstance(expr, OpFunction):
            # User-defined function - may have multiple inputs
            from jdf.ops import prepare_inputs
            group_inputs = prepare_inputs(data, expr.inputs, mask)
            result = agg_func(*group_inputs)
        else:
            # Shouldn't reach here, but handle gracefully
            raise ValueError(f"Unexpected expression type: {type(expr)}")
        
        # Determine the expected output size for this group
        group_size = jnp.sum(mask)
        
        # Check if it's a transformation (vector) or aggregation (scalar)
        if hasattr(result, 'shape') and result.shape != ():
            # It has a shape and is not a scalar
            if len(result) == group_size:
                # Vector transformation - each element maps to its corresponding position
                # This handles functions like rank() that return a vector
                output = output.at[mask].set(result)
            else:
                # Try to extract scalar if it's a single-element array
                if result.size == 1:
                    scalar_value = result.item() if hasattr(result, 'item') else float(result)
                    output = output.at[mask].set(scalar_value)
                else:
                    raise ValueError(
                        f"Function returned {len(result)} values for {group_size} inputs. "
                        f"Window functions must return either a scalar (aggregation) or "
                        f"a vector of the same length as the input (transformation)."
                    )
        else:
            # Scalar result - broadcast to all rows in group
            output = output.at[mask].set(result)
    
    return output