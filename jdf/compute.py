"""JAX-based computation core for JDF."""

from __future__ import annotations
from typing import Any, Sequence, Dict
import jax
import jax.numpy as jnp
import numpy as np
from jdf.expression import Expr, Column, Literal, BinaryOp, Alias, RollingExpr, CumulativeExpr, OverExpr
from jdf.operations import Operation, Select, Filter, WithColumns

def execute_operations(
    data: dict[str, jnp.ndarray], 
    operations: Sequence[Operation]
) -> dict[str, jnp.ndarray]:
    """Execute a sequence of operations on data using JAX.
    
    This is the core computation phase that should be fully traceable.
    """
    result = data
    for op in operations:
        result = execute_operation(result, op)
    return result

def execute_operation(
    data: dict[str, jnp.ndarray], 
    op: Operation
) -> dict[str, jnp.ndarray]:
    """Execute a single operation."""
    if isinstance(op, Select):
        return execute_select(data, op)
    elif isinstance(op, Filter):
        return execute_filter(data, op)
    elif isinstance(op, WithColumns):
        return execute_with_columns(data, op)
    else:
        # Check for GroupBy operations
        from jdf.groupby import GroupByAgg, execute_groupby_agg
        if isinstance(op, GroupByAgg):
            return execute_groupby_agg(data, op)
        
        # Check for Rolling operations
        from jdf.rolling import (RollingAgg, DynamicGroupByAgg, CumulativeAgg, 
                                execute_rolling_agg, execute_dynamic_groupby_agg, 
                                execute_cumulative_agg)
        if isinstance(op, RollingAgg):
            return execute_rolling_agg(data, op)
        elif isinstance(op, DynamicGroupByAgg):
            return execute_dynamic_groupby_agg(data, op)
        elif isinstance(op, CumulativeAgg):
            return execute_cumulative_agg(data, op)
        
        # UDF operations removed - use @op decorator instead
        
        # Check for Join operations
        from jdf.joins import LeftJoin, AsofJoin, InnerJoin
        if isinstance(op, LeftJoin):
            return execute_left_join(data, op)
        elif isinstance(op, AsofJoin):
            return execute_asof_join(data, op)
        elif isinstance(op, InnerJoin):
            return execute_inner_join(data, op)
        
        raise NotImplementedError(f"Operation {type(op)} not implemented")

def execute_select(
    data: dict[str, jnp.ndarray], 
    op: Select
) -> dict[str, jnp.ndarray]:
    """Execute select operation."""
    result = {}
    for expr in op.expressions:
        if isinstance(expr, Column):
            result[expr.name] = data[expr.name]
        elif isinstance(expr, Alias):
            value = evaluate_expr(data, expr.expr)
            result[expr.name] = value
        else:
            value = evaluate_expr(data, expr)
            name = _get_expr_name(expr)
            result[name] = value
    return result

def execute_filter(
    data: dict[str, jnp.ndarray], 
    op: Filter
) -> dict[str, jnp.ndarray]:
    """Execute filter operation."""
    mask = evaluate_expr(data, op.predicate)
    result = {}
    for col_name, col_data in data.items():
        # Use JAX-compatible filtering with where
        indices = jnp.where(mask)[0]
        result[col_name] = col_data[indices]
    return result

def execute_with_columns(
    data: dict[str, jnp.ndarray], 
    op: WithColumns
) -> dict[str, jnp.ndarray]:
    """Execute with_columns operation.
    
    Handles both:
    - Expr objects for element-wise operations
    - ops.Operation objects from @op decorated functions for column-wise operations
    - RollingExpr and CumulativeExpr with their agg functions
    """
    result = data.copy()
    
    for expr in op.expressions:
        # Check if it's an OpFunction from @op decorator
        if hasattr(expr, '__class__') and expr.__class__.__name__ == 'OpFunction' and hasattr(expr, 'func'):
            # It's an OpFunction from @op decorator
            from jdf.ops import prepare_inputs
            from jdf.groupby import execute_window_agg
            
            # Check if it has .over() applied
            if hasattr(expr, '_over_cols') and expr._over_cols:
                # Apply as window function over groups
                output = execute_window_agg(data, expr, expr._over_cols)
                output_name = expr.output_name
                if not output_name:
                    # Generate default name
                    func_name = getattr(expr.func, '__name__', 'result')
                    output_name = f"{func_name}_over_result"
            else:
                # Apply to whole columns (original behavior)
                n_rows = len(next(iter(data.values())))
                full_mask = jnp.ones(n_rows, dtype=bool)
                inputs = prepare_inputs(data, expr.inputs, full_mask)
                
                # Apply the function
                output = expr.func(*inputs)
                
                # Generate default name if needed
                output_name = expr.output_name
                if not output_name:
                    func_name = getattr(expr.func, '__name__', 'result')
                    if len(expr.inputs) == 1 and isinstance(expr.inputs[0], str):
                        output_name = f"{expr.inputs[0]}_{func_name}"
                    else:
                        output_name = f"{func_name}_result"
            
            result[output_name] = output
            
        elif isinstance(expr, Alias):
            # Handle aliased expressions - check if inner is rolling/cumulative
            inner_expr = expr.expr
            if isinstance(inner_expr, (RollingExpr, CumulativeExpr)):
                value = _execute_window_expr(data, inner_expr)
                result[expr.name] = value
            elif isinstance(inner_expr, OverExpr):
                # Over expression on aggregation
                value = _execute_over_expr(data, inner_expr)
                result[expr.name] = value
            else:
                value = evaluate_expr(data, inner_expr)
                result[expr.name] = value
        elif isinstance(expr, (RollingExpr, CumulativeExpr)):
            # Direct rolling/cumulative without alias
            value = _execute_window_expr(data, expr)
            name = _get_window_expr_name(expr)
            result[name] = value
        elif isinstance(expr, OverExpr):
            # Direct over expression
            value = _execute_over_expr(data, expr)
            name = _get_over_expr_name(expr)
            result[name] = value
        else:
            value = evaluate_expr(data, expr)
            name = _get_expr_name(expr)
            result[name] = value
    
    return result


def _execute_window_expr(data: dict[str, jnp.ndarray], expr: Union[RollingExpr, CumulativeExpr]) -> jnp.ndarray:
    """Execute a rolling or cumulative window expression."""
    from jdf.rolling import RollingAgg, CumulativeAgg, execute_rolling_agg, execute_cumulative_agg
    from jdf.ops import OpFunction
    
    # Get the column name from the expression
    if isinstance(expr.expr, Column):
        col_name = expr.expr.name
    else:
        raise ValueError(f"Window expressions must be applied to columns, got {type(expr.expr)}")
    
    # Check if we have an aggregation function
    if expr._agg_func is None:
        raise ValueError(f"Window expression requires .agg() with a UDF function")
    
    # Determine what type of function we have
    agg_func = expr._agg_func
    
    # Check if it's an @op decorated factory function
    if hasattr(agg_func, '_jax_func'):
        # It's an @op decorated function, extract the JAX function
        actual_func = agg_func._jax_func
        op_func = OpFunction(
            func=actual_func,
            inputs=[col_name],
            output_name="result"
        )
    elif hasattr(agg_func, '__class__') and agg_func.__class__.__name__ == 'OpFunction':
        # Already an OpFunction instance (shouldn't happen with new API)
        op_func = agg_func
        # Update inputs to use the column
        op_func.inputs = [col_name]
        op_func.output_name = "result"
    else:
        # Raw function, wrap it
        op_func = OpFunction(
            func=agg_func,
            inputs=[col_name],
            output_name="result"
        )
    
    if isinstance(expr, RollingExpr):
        # Create RollingAgg operation
        rolling_op = RollingAgg(
            window_size=expr.window_size,
            window_period=expr.period,
            by=expr._over_cols or [],
            order_by=expr.index_column,
            min_periods=expr.min_periods,
            center=expr.center,
            operations=[op_func]
        )
        result_dict = execute_rolling_agg(data, rolling_op)
    else:  # CumulativeExpr
        # Create CumulativeAgg operation
        cumulative_op = CumulativeAgg(
            by=expr._over_cols or [],
            operations=[op_func]
        )
        result_dict = execute_cumulative_agg(data, cumulative_op)
    
    return result_dict["result"]


def _execute_over_expr(data: dict[str, jnp.ndarray], expr: OverExpr) -> jnp.ndarray:
    """Execute an over expression (window function)."""
    from jdf.ops import OpFunction
    from jdf.groupby import execute_window_agg
    
    # Over expressions work with UDFs
    inner = expr.expr
    
    if hasattr(inner, '__class__') and inner.__class__.__name__ == 'OpFunction':
        # User-defined function over groups
        return execute_window_agg(data, inner, expr.by)
    else:
        raise ValueError(f"Over expressions support OpFunction, got {type(inner)}")


def _get_window_expr_name(expr: Union[RollingExpr, CumulativeExpr]) -> str:
    """Get a default name for a window expression."""
    if isinstance(expr.expr, Column):
        col_name = expr.expr.name
        if isinstance(expr, RollingExpr):
            return f"{col_name}_rolling"
        else:
            return f"{col_name}_cumulative"
    return "window_result"


def _get_over_expr_name(expr: OverExpr) -> str:
    """Get a default name for an over expression."""
    if isinstance(expr.expr, Column):
        return f"{expr.expr.name}_over"
    return "over_result"




def evaluate_expr(data: dict[str, jnp.ndarray], expr: Expr) -> jnp.ndarray:
    """Evaluate an expression to produce a JAX array."""
    if isinstance(expr, Column):
        return data[expr.name]
    elif isinstance(expr, Literal):
        first_col = next(iter(data.values()))
        shape = first_col.shape
        return jnp.full(shape, expr.value)
    elif isinstance(expr, BinaryOp):
        left = evaluate_expr(data, expr.left)
        right = evaluate_expr(data, expr.right)
        
        if expr.op == "+":
            return left + right
        elif expr.op == "-":
            return left - right
        elif expr.op == "*":
            return left * right
        elif expr.op == "/":
            return left / right
        elif expr.op == "==":
            return left == right
        elif expr.op == "!=":
            return left != right
        elif expr.op == "<":
            return left < right
        elif expr.op == "<=":
            return left <= right
        elif expr.op == ">":
            return left > right
        elif expr.op == ">=":
            return left >= right
        else:
            raise NotImplementedError(f"Binary op {expr.op} not implemented")
    elif isinstance(expr, Alias):
        return evaluate_expr(data, expr.expr)
    elif isinstance(expr, RollingExpr):
        # Rolling expressions should be converted to operations in with_columns
        raise ValueError("RollingExpr should be handled in execute_with_columns")
    elif isinstance(expr, CumulativeExpr):
        # Cumulative expressions should be converted to operations in with_columns
        raise ValueError("CumulativeExpr should be handled in execute_with_columns")
    elif isinstance(expr, OverExpr):
        # Over expressions modify other expressions
        raise ValueError("OverExpr should be handled in execute_with_columns")
    else:
        # Check for datetime expressions
        from jdf.datetime import DateExtractExpr, extract_date_component
        if isinstance(expr, DateExtractExpr):
            # Extract datetime component
            dt_array = data[expr.column.name]
            return extract_date_component(dt_array, expr.component)
        
        # Check if it's an OpFunction from @op decorator
        from jdf.ops import OpFunction
        if isinstance(expr, OpFunction):
            # Execute the operation without mask (full data)
            inputs = []
            for inp in expr.inputs:
                if inp in data:
                    inputs.append(data[inp])
                else:
                    raise KeyError(f"Column '{inp}' not found in data")
            return expr.func(*inputs)
        else:
            raise NotImplementedError(f"Expression type {type(expr)} not implemented")

def _get_expr_name(expr: Expr) -> str:
    """Get a default name for an expression."""
    if isinstance(expr, Column):
        return expr.name
    elif isinstance(expr, Alias):
        return expr.name
    else:
        return "expr"


def execute_left_join(
    left_data: dict[str, jnp.ndarray],
    op: 'LeftJoin'
) -> dict[str, jnp.ndarray]:
    """Execute KDB-style left join with keyed right table.
    
    Args:
        left_data: Left table data
        op: LeftJoin operation with keyed right table
        
    Returns:
        Joined data dictionary
    """
    from jdf.joins import lj_kernel
    from jdf.dtypes import convert_to_jax
    
    # Get right keyed table
    right_keyed = op.right_keyed
    key_cols, value_cols = right_keyed.to_dict_structure()
    
    # Get right table data
    if right_keyed.frame.data is not None:
        # Right frame has embedded data - convert to JAX
        right_pl = right_keyed.frame.data
        right_source = {}
        
        for col_name in right_pl.columns:
            series = right_pl[col_name]
            # Use proper type conversion
            if right_keyed.frame.schema and col_name in right_keyed.frame.schema.column_types:
                col_type = right_keyed.frame.schema.column_types[col_name]
            else:
                from jdf.dtypes import infer_column_type
                col_type = infer_column_type(series)
            right_source[col_name] = convert_to_jax(series, col_type)
        
        # Execute right frame's operations
        right_result = execute_operations(right_source, right_keyed.frame._collect_all_operations())
    else:
        # Right frame needs external data - will be handled at collect() level
        raise ValueError("Right frame requires external data - provide via collect(data={...})")
    
    # Split into key and value data
    right_key_data = {k: right_result[k] for k in key_cols}
    right_value_data = {k: right_result[k] for k in value_cols}
    
    # Perform the join
    return lj_kernel(left_data, right_key_data, right_value_data, key_cols)


def execute_asof_join(
    left_data: dict[str, jnp.ndarray],
    op: 'AsofJoin'
) -> dict[str, jnp.ndarray]:
    """Execute KDB-style as-of join.
    
    Args:
        left_data: Left table data
        op: AsofJoin operation
        
    Returns:
        Joined data dictionary
    """
    from jdf.joins import aj_kernel
    from jdf.dtypes import convert_to_jax
    
    # Get right table data
    if op.right_frame.data is not None:
        # Right frame has embedded data
        right_pl = op.right_frame.data
        right_source = {}
        
        for col_name in right_pl.columns:
            series = right_pl[col_name]
            # Use proper type conversion
            if op.right_frame.schema and col_name in op.right_frame.schema.column_types:
                col_type = op.right_frame.schema.column_types[col_name]
            else:
                from jdf.dtypes import infer_column_type
                col_type = infer_column_type(series)
            right_source[col_name] = convert_to_jax(series, col_type)
        
        # Execute right frame's operations
        right_result = execute_operations(right_source, op.right_frame._collect_all_operations())
    else:
        # Right frame needs external data
        raise ValueError("Right frame requires external data - provide via collect(data={...})")
    
    # Perform the as-of join
    return aj_kernel(left_data, right_result, op.key_columns, op.time_column)


def execute_inner_join(
    left_data: dict[str, jnp.ndarray],
    op: 'InnerJoin'
) -> dict[str, jnp.ndarray]:
    """Execute KDB-style inner join with keyed right table.
    
    Args:
        left_data: Left table data
        op: InnerJoin operation
        
    Returns:
        Joined data with only matching rows
    """
    from jdf.joins import ij_kernel
    from jdf.dtypes import convert_to_jax
    
    # Get right keyed table
    right_keyed = op.right_keyed
    key_cols, value_cols = right_keyed.to_dict_structure()
    
    # Get right table data
    if right_keyed.frame.data is not None:
        # Right frame has embedded data
        right_pl = right_keyed.frame.data
        right_source = {}
        
        for col_name in right_pl.columns:
            series = right_pl[col_name]
            # Use proper type conversion
            if right_keyed.frame.schema and col_name in right_keyed.frame.schema.column_types:
                col_type = right_keyed.frame.schema.column_types[col_name]
            else:
                from jdf.dtypes import infer_column_type
                col_type = infer_column_type(series)
            right_source[col_name] = convert_to_jax(series, col_type)
        
        # Execute right frame's operations
        right_result = execute_operations(right_source, right_keyed.frame._collect_all_operations())
    else:
        raise ValueError("Right frame requires external data - provide via collect(data={...})")
    
    # Split into key and value data
    right_key_data = {k: right_result[k] for k in key_cols}
    right_value_data = {k: right_result[k] for k in value_cols}
    
    # Perform the join
    return ij_kernel(left_data, right_key_data, right_value_data, key_cols)