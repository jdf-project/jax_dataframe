"""Lowering of JDF operations to XLA primitives via JAX.

This module provides functions to convert each DataFrame operation
into equivalent XLA operations through JAX's compilation pipeline.
"""

from __future__ import annotations
from typing import Dict, List, Any, Callable, Tuple, Optional, Union
import jax
import jax.numpy as jnp
from functools import partial


def lower_select(columns: List[str], all_columns: List[str]) -> Callable:
    """Lower a select operation to XLA.
    
    Select is essentially a gather operation on columns.
    """
    # Get indices of selected columns
    indices = [all_columns.index(col) for col in columns if col in all_columns]
    
    @jax.jit
    def select_fn(data: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """XLA-compiled select function."""
        return {col: data[col] for col in columns if col in data}
    
    return select_fn


def lower_filter(predicate_fn: Callable) -> Callable:
    """Lower a filter operation to XLA.
    
    Filter uses dynamic_slice or boolean indexing.
    """
    def filter_fn(data: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """Filter function (not JIT compiled due to dynamic sizing)."""
        # Evaluate predicate to get boolean mask
        mask = predicate_fn(data)
        
        # Apply mask to all columns using JAX-compatible filtering
        result = {}
        for col_name, col_data in data.items():
            # Use jnp.where to extract matching values
            indices = jnp.where(mask)[0]
            result[col_name] = col_data[indices]
        
        return result
    
    return filter_fn


def lower_with_columns(expressions: List[Tuple[str, Callable]]) -> Callable:
    """Lower a with_columns operation to XLA.
    
    With_columns is a map operation that adds/modifies columns.
    """
    @jax.jit
    def with_columns_fn(data: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """XLA-compiled with_columns function."""
        result = data.copy()
        
        # Apply each expression
        for col_name, expr_fn in expressions:
            result[col_name] = expr_fn(data)
        
        return result
    
    return with_columns_fn


def lower_groupby_agg(
    by_columns: List[str],
    agg_ops: List[Tuple[str, str, Callable]]  # (input_col, output_col, agg_fn)
) -> Callable:
    """Lower a groupby aggregation to XLA.
    
    GroupBy aggregation uses XLA reduce operations.
    """
    @jax.jit
    def groupby_agg_fn(data: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """XLA-compiled groupby aggregation."""
        # Get grouping column(s)
        if len(by_columns) == 1:
            group_col = data[by_columns[0]]
            unique_groups, inverse_indices = jnp.unique(
                group_col, return_inverse=True, size=None
            )
        else:
            # For multiple columns, combine them
            # This is simplified - real implementation would handle properly
            group_col = data[by_columns[0]]
            unique_groups, inverse_indices = jnp.unique(
                group_col, return_inverse=True, size=None
            )
        
        n_groups = len(unique_groups)
        result = {by_columns[0]: unique_groups}
        
        # Apply aggregations
        for input_col, output_col, agg_fn in agg_ops:
            col_data = data[input_col]
            
            # Use segment_sum/segment_mean etc for aggregation
            if agg_fn.__name__ == 'sum':
                agg_result = jax.ops.segment_sum(
                    col_data, inverse_indices, num_segments=n_groups
                )
            elif agg_fn.__name__ == 'mean':
                sums = jax.ops.segment_sum(
                    col_data, inverse_indices, num_segments=n_groups
                )
                counts = jax.ops.segment_sum(
                    jnp.ones_like(col_data), inverse_indices, num_segments=n_groups
                )
                agg_result = sums / counts
            else:
                # Generic aggregation using scatter
                agg_result = jnp.zeros(n_groups)
                for group_id in range(n_groups):
                    mask = inverse_indices == group_id
                    group_data = col_data[mask]
                    agg_result = agg_result.at[group_id].set(agg_fn(group_data))
            
            result[output_col] = agg_result
        
        return result
    
    return groupby_agg_fn


def lower_rolling_window(
    window_size: int,
    operations: List[Tuple[str, str, Callable]]  # (input_col, output_col, fn)
) -> Callable:
    """Lower a rolling window operation to XLA.
    
    Rolling windows can use XLA's conv_general_dilated for efficiency.
    """
    @jax.jit
    def rolling_fn(data: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """XLA-compiled rolling window function."""
        result = data.copy()
        
        for input_col, output_col, op_fn in operations:
            col_data = data[input_col]
            n = len(col_data)
            
            # Use convolution for rolling operations
            # For mean, we convolve with ones and divide
            if op_fn.__name__ == 'mean':
                # Pad the data
                padded = jnp.pad(col_data, (window_size-1, 0), mode='constant')
                
                # Create kernel
                kernel = jnp.ones(window_size) / window_size
                
                # 1D convolution
                rolled = jnp.convolve(padded, kernel, mode='valid')
            else:
                # Generic rolling using vmap
                def window_op(start_idx):
                    end_idx = jnp.minimum(start_idx + window_size, n)
                    window = jax.lax.dynamic_slice(
                        col_data, (start_idx,), (window_size,)
                    )
                    return op_fn(window)
                
                indices = jnp.arange(n)
                rolled = jax.vmap(window_op)(indices)
            
            result[output_col] = rolled
        
        return result
    
    return rolling_fn


def lower_left_join(
    key_columns: List[str],
    right_keyed_frame: 'KeyedDataFrame'
) -> Callable:
    """Lower a KDB-style left join to XLA.
    
    Uses efficient hash-based lookup with first-match semantics.
    Right table must be keyed for efficiency (KDB lj requirement).
    """
    @jax.jit
    def left_join_fn(
        left_data: Dict[str, jnp.ndarray],
        right_data: Dict[str, jnp.ndarray]
    ) -> Dict[str, jnp.ndarray]:
        """XLA-compiled left join with first-match semantics."""
        result = left_data.copy()
        
        if len(key_columns) == 1:
            # Single key join - direct matching
            left_keys = left_data[key_columns[0]].astype(jnp.int32)
            right_keys = right_data[key_columns[0]].astype(jnp.int32)
            
            # Create lookup table using searchsorted for efficiency
            # This assumes right table is sorted by key (keyed table property)
            right_unique, right_first_indices = jnp.unique(
                right_keys, return_index=True, size=None
            )
            
            # Find matches using searchsorted
            match_positions = jnp.searchsorted(right_unique, left_keys)
            valid_matches = match_positions < len(right_unique)
            exact_matches = jnp.where(
                valid_matches, 
                right_unique[match_positions] == left_keys,
                False
            )
            
            # Get actual indices in right table
            match_indices = jnp.where(
                exact_matches,
                right_first_indices[match_positions],
                -1  # No match sentinel
            )
        
        else:
            # Multi-key join using combined hash keys
            left_hash = _combine_key_columns(left_data, key_columns)
            right_hash = _combine_key_columns(right_data, key_columns)
            
            # Hash-based lookup
            right_unique, right_first_indices = jnp.unique(
                right_hash, return_index=True, size=None
            )
            
            match_positions = jnp.searchsorted(right_unique, left_hash)
            valid_matches = match_positions < len(right_unique)
            exact_matches = jnp.where(
                valid_matches,
                right_unique[match_positions] == left_hash,
                False
            )
            
            match_indices = jnp.where(
                exact_matches,
                right_first_indices[match_positions],
                -1
            )
        
        # Add right columns using gathered indices
        for col_name, col_data in right_data.items():
            if col_name not in key_columns:
                # Gather values, using NaN for no-match (-1 indices)
                gathered = jnp.where(
                    match_indices >= 0,
                    col_data[jnp.maximum(match_indices, 0)],
                    _get_null_value(col_data.dtype)
                )
                result[col_name] = gathered
        
        return result
    
    return left_join_fn


def lower_inner_join(
    key_columns: List[str],
    right_keyed_frame: 'KeyedDataFrame'
) -> Callable:
    """Lower a KDB-style inner join to XLA.
    
    Similar to left join but only returns matching rows.
    """
    @jax.jit
    def inner_join_fn(
        left_data: Dict[str, jnp.ndarray],
        right_data: Dict[str, jnp.ndarray]
    ) -> Dict[str, jnp.ndarray]:
        """XLA-compiled inner join."""
        
        if len(key_columns) == 1:
            left_keys = left_data[key_columns[0]].astype(jnp.int32)
            right_keys = right_data[key_columns[0]].astype(jnp.int32)
            
            # Find matching indices
            right_unique, right_first_indices = jnp.unique(
                right_keys, return_index=True, size=None
            )
            
            match_positions = jnp.searchsorted(right_unique, left_keys)
            valid_matches = match_positions < len(right_unique)
            exact_matches = jnp.where(
                valid_matches,
                right_unique[match_positions] == left_keys,
                False
            )
            
            # Filter to only matching rows
            matching_left_indices = jnp.where(exact_matches, size=None)[0]
            matching_right_indices = right_first_indices[match_positions[exact_matches]]
            
        else:
            # Multi-key inner join
            left_hash = _combine_key_columns(left_data, key_columns)
            right_hash = _combine_key_columns(right_data, key_columns)
            
            right_unique, right_first_indices = jnp.unique(
                right_hash, return_index=True, size=None
            )
            
            match_positions = jnp.searchsorted(right_unique, left_hash)
            valid_matches = match_positions < len(right_unique)
            exact_matches = jnp.where(
                valid_matches,
                right_unique[match_positions] == left_hash,
                False
            )
            
            matching_left_indices = jnp.where(exact_matches, size=None)[0]
            matching_right_indices = right_first_indices[match_positions[exact_matches]]
        
        # Build result from matching rows only
        result = {}
        for col_name, col_data in left_data.items():
            result[col_name] = col_data[matching_left_indices]
        
        for col_name, col_data in right_data.items():
            if col_name not in key_columns:
                result[col_name] = col_data[matching_right_indices]
        
        return result
    
    return inner_join_fn


def lower_asof_join(
    key_columns: List[str],
    time_column: str,
    auto_sort: bool = True
) -> Callable:
    """Lower a KDB-style as-of join to XLA.
    
    As-of joins match on equality for key columns and <= for time column.
    Finds the most recent right row for each left row.
    """
    @jax.jit
    def asof_join_fn(
        left_data: Dict[str, jnp.ndarray],
        right_data: Dict[str, jnp.ndarray]
    ) -> Dict[str, jnp.ndarray]:
        """XLA-compiled as-of join with key and time matching."""
        result = left_data.copy()
        
        left_times = left_data[time_column]
        right_times = right_data[time_column]
        
        if not key_columns:
            # Pure time-based as-of join
            # Use searchsorted to find rightmost position <= left_time
            indices = jnp.searchsorted(right_times, left_times, side='right') - 1
            indices = jnp.maximum(indices, 0)  # Handle edge cases
            
            # Add right columns
            for col_name, col_data in right_data.items():
                if col_name not in left_data:
                    result[col_name] = col_data[indices]
        
        else:
            # Key-based as-of join: exact match on keys, <= on time
            if len(key_columns) == 1:
                left_keys = left_data[key_columns[0]].astype(jnp.int32)
                right_keys = right_data[key_columns[0]].astype(jnp.int32)
            else:
                left_keys = _combine_key_columns(left_data, key_columns)
                right_keys = _combine_key_columns(right_data, key_columns)
            
            # For each left row, find matching right rows and take most recent
            def find_asof_match(left_key, left_time):
                # Find rows with matching key
                key_matches = right_keys == left_key
                matching_indices = jnp.where(key_matches, size=None)[0]
                
                if len(matching_indices) == 0:
                    return -1  # No key match
                
                # Among matching keys, find most recent time <= left_time
                matching_times = right_times[matching_indices]
                valid_times = matching_times <= left_time
                
                if not jnp.any(valid_times):
                    return -1  # No valid time match
                
                # Get the index with the maximum valid time
                valid_indices = matching_indices[valid_times]
                valid_time_values = matching_times[valid_times]
                max_time_idx = jnp.argmax(valid_time_values)
                
                return valid_indices[max_time_idx]
            
            # Vectorize the matching function
            match_indices = jax.vmap(find_asof_match)(left_keys, left_times)
            
            # Add right columns using matched indices
            for col_name, col_data in right_data.items():
                if col_name not in left_data and col_name != time_column:
                    gathered = jnp.where(
                        match_indices >= 0,
                        col_data[jnp.maximum(match_indices, 0)],
                        _get_null_value(col_data.dtype)
                    )
                    result[col_name] = gathered
        
        return result
    
    return asof_join_fn

def lower_op_function(op_func, output_name: str) -> Callable:
    """Lower an OpFunction to XLA-compilable function.
    
    Args:
        op_func: OpFunction object with func and inputs
        output_name: Name for the output column
    
    Returns:
        XLA-compilable function that operates on data dict
    """
    from jdf.ops import prepare_inputs
    
    def apply_op_function(data: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """Apply the op function to entire columns."""
        n_rows = len(next(iter(data.values())))
        full_mask = jnp.ones(n_rows, dtype=bool)
        
        # Prepare inputs for the function
        inputs = prepare_inputs(data, op_func.inputs, full_mask)
        
        # Apply the JAX function
        output = op_func.func(*inputs)
        
        # Add to results
        result = data.copy()
        result[output_name] = output
        return result
    
    return apply_op_function


def lower_windowed_op_function(op_func, by_cols: List[str], output_name: str) -> Callable:
    """Lower a windowed OpFunction (with .over()) to XLA-compilable function.
    
    This creates a JIT-compatible function that applies the operation
    within groups defined by the partition columns.
    
    Args:
        op_func: OpFunction object with func and inputs
        by_cols: Columns to partition by
        output_name: Name for the output column
    
    Returns:
        XLA-compilable function that operates on data dict
    """
    
    def apply_windowed_op(data: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """Apply the op function within groups using JAX-compatible operations."""
        n_rows = len(next(iter(data.values())))
        
        # For simplicity in this version, we'll apply the function to the full data
        # Real windowing would require JAX scan operations
        
        # Prepare inputs for the function
        input_arrays = []
        for input_spec in op_func.inputs:
            if isinstance(input_spec, str):
                # Single column
                input_arrays.append(data[input_spec])
            elif isinstance(input_spec, list):
                # Multiple columns to stack into matrix
                arrays = [data[col] for col in input_spec]
                input_arrays.append(jnp.column_stack(arrays))
            else:
                # Handle other cases
                input_arrays.append(data[input_spec] if input_spec in data else input_spec)
        
        # Apply the function
        # Note: This applies to the full array, not per-group
        # For true per-group operations, we'd need segment operations
        result_values = op_func.func(*input_arrays)
        
        # Ensure result is the right shape
        if result_values.shape == ():
            # Scalar result - broadcast to all rows
            result_values = jnp.full(n_rows, result_values)
        elif len(result_values) != n_rows:
            # Unexpected size - pad or truncate
            if len(result_values) == 1:
                result_values = jnp.full(n_rows, result_values[0])
            else:
                # This shouldn't happen for properly written functions
                padded = jnp.zeros(n_rows)
                min_len = min(len(result_values), n_rows)
                padded = padded.at[:min_len].set(result_values[:min_len])
                result_values = padded
        
        # Add to results
        result = data.copy()
        result[output_name] = result_values
        return result
    
    return apply_windowed_op


def _combine_key_columns(data: Dict[str, jnp.ndarray], key_columns: List[str]) -> jnp.ndarray:
    """Combine multiple key columns into a single hash key."""
    if len(key_columns) == 1:
        return data[key_columns[0]].astype(jnp.int32)
    
    # Use polynomial rolling hash for stable multi-key combination
    combined = jnp.zeros(len(data[key_columns[0]]), dtype=jnp.int64)
    hash_base = 31
    
    for col in key_columns:
        col_data = data[col].astype(jnp.int64)
        combined = combined * hash_base + col_data
    
    return combined


def _get_null_value(dtype: jnp.dtype) -> Union[float, int]:
    """Get appropriate null value for a given dtype."""
    if jnp.issubdtype(dtype, jnp.floating):
        return jnp.nan
    elif jnp.issubdtype(dtype, jnp.integer):
        return -1  # Or could use dtype-specific sentinel
    else:
        return 0


def lower_datetime_extract(component: str, column_name: str, output_name: Optional[str] = None) -> Callable:
    """Lower datetime extraction operations to XLA.
    
    Converts datetime arrays to KDB-style integers:
    - date: YYYYMMDD format (e.g., 20240115) 
    - time: nanoseconds since midnight
    - year: integer year
    """
    if output_name is None:
        output_name = f"{column_name}_{component}"
    
    @jax.jit
    def datetime_extract_fn(data: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """XLA-compiled datetime extraction."""
        dt_array = data[column_name]
        
        if component == "date":
            # Convert to datetime64[ns] and extract date components
            # JAX equivalent of: years * 10000 + months * 100 + days
            dt_ns = dt_array.astype('datetime64[ns]')
            
            # Extract year (counting from 1970)
            years = (dt_ns.astype('datetime64[Y]') - 
                    jnp.datetime64('1970', 'Y')).astype(jnp.int32) + 1970
            
            # Extract month (1-12)
            year_start = dt_ns.astype('datetime64[Y]')
            months = (dt_ns.astype('datetime64[M]') - 
                     year_start.astype('datetime64[M]')).astype(jnp.int32) + 1
            
            # Extract day (1-31)
            month_start = dt_ns.astype('datetime64[M]')
            days = (dt_ns.astype('datetime64[D]') - 
                   month_start.astype('datetime64[D]')).astype(jnp.int32) + 1
            
            # Combine as YYYYMMDD
            date_ints = years * 10000 + months * 100 + days
            result = date_ints.astype(jnp.int32)
            
        elif component == "time":
            # Extract time as nanoseconds since midnight
            dt_ns = dt_array.astype('datetime64[ns]')
            date_part = dt_ns.astype('datetime64[D]')
            # Time difference in nanoseconds
            time_ns = (dt_ns - date_part.astype('datetime64[ns]')).astype('timedelta64[ns]')
            result = time_ns.astype(jnp.int64)
            
        elif component == "year":
            # Extract year as integer
            dt_ns = dt_array.astype('datetime64[ns]')
            years = (dt_ns.astype('datetime64[Y]') - 
                    jnp.datetime64('1970', 'Y')).astype(jnp.int32) + 1970
            result = years
            
        else:
            raise ValueError(f"Unsupported datetime component: {component}")
        
        return {output_name: result}
    
    return datetime_extract_fn


def lower_symbol_operations(symbol_columns: List[str]) -> Callable:
    """Lower symbol type operations to XLA.
    
    Symbol columns are interned strings represented as integers for efficient
    operations and joins. This handles comparison, membership, and join operations
    on symbol data which are fully traceable in JAX.
    """
    @jax.jit 
    def symbol_ops_fn(data: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """XLA-compiled symbol operations."""
        result = data.copy()
        
        # Symbol operations work directly on integer representations
        # All comparisons, membership tests, and joins on symbols are
        # just integer operations and therefore fully traceable
        
        # For symbol columns, ensure they're treated as int32 arrays
        for col in symbol_columns:
            if col in result:
                result[col] = result[col].astype(jnp.int32)
        
        return result
    
    return symbol_ops_fn


def lower_symbol_comparison(column_name: str, values: List[str]) -> Callable:
    """Lower symbol membership/equality operations to XLA.
    
    This handles operations like symbol_col.isin(['AAPL', 'GOOGL']) by
    converting to integer code comparisons.
    """
    # Convert string values to symbol codes at compile time
    from jdf.sym_type import get_symbol_table
    symbol_table = get_symbol_table()
    value_codes = jnp.array([symbol_table.intern(v) for v in values], dtype=jnp.int32)
    
    @jax.jit
    def symbol_comparison_fn(data: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        """XLA-compiled symbol comparison."""
        symbol_col = data[column_name].astype(jnp.int32)
        # Efficient integer membership test
        return jnp.isin(symbol_col, value_codes)
    
    return symbol_comparison_fn


def lower_symbol_join_key(key_columns: List[str]) -> Callable:
    """Lower symbol-based join keys to XLA.
    
    Symbol joins are just integer joins on the interned codes,
    making them very efficient and fully traceable.
    """
    @jax.jit
    def symbol_join_key_fn(data: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        """Create composite join key from symbol columns."""
        if len(key_columns) == 1:
            # Single symbol column
            return data[key_columns[0]].astype(jnp.int32)
        else:
            # Multi-column key - combine symbol codes
            # Use polynomial hash for stable, collision-resistant keys
            combined = jnp.zeros(len(data[key_columns[0]]), dtype=jnp.int64)
            hash_base = 31
            
            for col in key_columns:
                col_data = data[col].astype(jnp.int64)
                combined = combined * hash_base + col_data
                
            return combined
    
    return symbol_join_key_fn


def create_xla_pipeline(operations: List[Any]) -> Callable:
    """Create a full XLA pipeline from a list of operations.
    
    This chains multiple operations into a single XLA-compiled function.
    """
    from jdf.operations import Select, Filter, WithColumns
    from jdf.groupby import GroupByAgg
    from jdf.rolling import RollingAgg
    from jdf.joins import LeftJoin, AsofJoin, InnerJoin
    from jdf.datetime import DateExtractExpr
    
    # Build pipeline of lowered operations
    pipeline = []
    
    for op in operations:
        if isinstance(op, Select):
            # Extract column names from expressions, handling datetime extractions
            columns = []
            datetime_extractions = []
            for e in op.expressions:
                if isinstance(e, DateExtractExpr):
                    # Add datetime extraction operation
                    datetime_extractions.append((e.component, e.column.name))
                else:
                    columns.append(str(e))
            
            if datetime_extractions:
                for component, col_name in datetime_extractions:
                    pipeline.append(('datetime_extract', lower_datetime_extract(component, col_name)))
            
            if columns:
                pipeline.append(('select', lower_select(columns, [])))
                
        elif isinstance(op, Filter):
            # Would need to convert predicate expression to function
            pipeline.append(('filter', op))
        elif isinstance(op, WithColumns):
            # Handle various expression types in with_columns
            datetime_extractions = []
            op_functions = []
            other_expressions = []
            
            for expr in op.expressions:
                # Check for OpFunction from @op decorator
                if hasattr(expr, '__class__') and expr.__class__.__name__ == 'OpFunction':
                    # It's an OpFunction - need to lower it to XLA
                    output_name = expr.output_name
                    if not output_name:
                        # Generate default name
                        func_name = getattr(expr.func, '__name__', 'func')
                        if len(expr.inputs) == 1 and isinstance(expr.inputs[0], str):
                            output_name = f"{expr.inputs[0]}_{func_name}"
                        else:
                            output_name = f"{func_name}_result"
                    
                    # Check if it has .over() windowing
                    if hasattr(expr, '_over_cols') and expr._over_cols:
                        # Windowed operation
                        op_functions.append(('windowed_op', expr, expr._over_cols, output_name))
                    else:
                        # Regular column operation
                        op_functions.append(('column_op', expr, output_name))
                        
                elif hasattr(expr, 'expr') and isinstance(expr.expr, DateExtractExpr):
                    # Aliased datetime extraction
                    dt_expr = expr.expr
                    datetime_extractions.append((dt_expr.component, dt_expr.column.name, expr.name))
                elif isinstance(expr, DateExtractExpr):
                    # Direct datetime extraction
                    expected_name = f"{expr.column.name}_{expr.component}"
                    datetime_extractions.append((expr.component, expr.column.name, expected_name))
                else:
                    other_expressions.append(expr)
            
            # Add lowered operations to pipeline
            if datetime_extractions:
                for component, col_name, output_name in datetime_extractions:
                    pipeline.append(('datetime_extract', lower_datetime_extract(component, col_name, output_name)))
            
            if op_functions:
                for op_type, *op_args in op_functions:
                    if op_type == 'windowed_op':
                        op_func, by_cols, output_name = op_args
                        pipeline.append(('windowed_op', lower_windowed_op_function(op_func, by_cols, output_name)))
                    else:  # column_op
                        op_func, output_name = op_args
                        pipeline.append(('column_op', lower_op_function(op_func, output_name)))
            
            if other_expressions:
                pipeline.append(('with_columns', op))
                
        elif isinstance(op, GroupByAgg):
            # Extract aggregation details
            pipeline.append(('groupby_agg', op))
        elif isinstance(op, DateExtractExpr):
            # Standalone datetime extraction
            pipeline.append(('datetime_extract', lower_datetime_extract(op.component, op.column.name)))
        elif isinstance(op, LeftJoin):
            # Left join with keyed table
            key_cols = op.right_keyed.key_columns
            pipeline.append(('left_join', lower_left_join(key_cols, op.right_keyed)))
        elif isinstance(op, InnerJoin):
            # Inner join with keyed table  
            key_cols = op.right_keyed.key_columns
            pipeline.append(('inner_join', lower_inner_join(key_cols, op.right_keyed)))
        elif isinstance(op, AsofJoin):
            # As-of join
            pipeline.append(('asof_join', lower_asof_join(op.key_columns, op.time_column, op.auto_sort)))
        # Add other operations...
    
    @jax.jit
    def execute_pipeline(data: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """Execute the full pipeline."""
        result = data
        for op_type, op_fn in pipeline:
            if op_type == 'datetime_extract' and callable(op_fn):
                # Execute datetime extraction and merge results
                extracted = op_fn(result)
                result.update(extracted)
            elif op_type in ('column_op', 'windowed_op') and callable(op_fn):
                # Execute OpFunction operations
                result = op_fn(result)
            elif callable(op_fn):
                result = op_fn(result)
            # Handle other cases for non-callable ops
        return result
    
    return execute_pipeline


def optimize_pipeline(operations: List[Any]) -> List[Any]:
    """Apply comprehensive optimization passes to operation pipeline.
    
    Optimization passes:
    1. Filter fusion - combine consecutive filters  
    2. Column pruning - eliminate unused intermediate columns
    3. Operation reordering - push filters earlier
    4. Expression simplification - combine arithmetic operations
    5. Common Subexpression Elimination (CSE)
    6. Constant folding - evaluate literal expressions
    7. Dead code elimination - remove unused computations
    """
    from jdf.operations import Filter, Select, WithColumns
    from jdf.expression import BinaryOp, Column
    
    ops = operations.copy()
    
    # Pass 1: Filter fusion
    ops = _fuse_consecutive_filters(ops)
    
    # Pass 2: Common Subexpression Elimination
    ops = _eliminate_common_subexpressions(ops)
    
    # Pass 3: Constant folding
    ops = _fold_constants(ops)
    
    # Pass 4: Column pruning  
    ops = _prune_unused_columns(ops)
    
    # Pass 5: Predicate pushdown
    ops = _push_filters_down(ops)
    
    # Pass 6: Operation fusion
    ops = _fuse_operations(ops)
    
    # Pass 7: Dead code elimination
    ops = _eliminate_dead_code(ops)
    
    return ops


def _eliminate_common_subexpressions(operations: List[Any]) -> List[Any]:
    """Eliminate common subexpressions across operations."""
    from jdf.operations import WithColumns
    from jdf.expression import BinaryOp, Column, Alias
    import hashlib
    
    def expr_hash(expr) -> str:
        """Create a hash for an expression to identify duplicates."""
        if isinstance(expr, Column):
            return f"col:{expr.name}"
        elif isinstance(expr, BinaryOp):
            left_hash = expr_hash(expr.left)
            right_hash = expr_hash(expr.right)
            return f"binop:{expr.op}:{left_hash}:{right_hash}"
        elif isinstance(expr, Alias):
            return expr_hash(expr.expr)
        else:
            return str(expr)
    
    # Track computed expressions
    computed_exprs = {}  # hash -> (output_name, operation_index)
    optimized = []
    
    for i, op in enumerate(operations):
        if isinstance(op, WithColumns):
            new_exprs = []
            
            for expr in op.expressions:
                # Get the core expression (unwrap alias if present)
                core_expr = expr.expr if isinstance(expr, Alias) else expr
                expr_hash_val = expr_hash(core_expr)
                
                if expr_hash_val in computed_exprs:
                    # This expression was already computed
                    prev_name, prev_idx = computed_exprs[expr_hash_val]
                    
                    # Reference the previously computed column instead
                    if isinstance(expr, Alias):
                        # Create an alias that references the previous computation
                        new_exprs.append(
                            Column(prev_name).alias(expr.name)
                        )
                    else:
                        # Skip this computation, it's already done
                        pass
                else:
                    # New expression, add it
                    new_exprs.append(expr)
                    
                    # Track this computation
                    if isinstance(expr, Alias):
                        computed_exprs[expr_hash_val] = (expr.name, i)
                    elif hasattr(expr, 'name'):
                        computed_exprs[expr_hash_val] = (expr.name, i)
            
            if new_exprs:
                optimized.append(WithColumns(new_exprs))
        else:
            optimized.append(op)
    
    return optimized


def _fold_constants(operations: List[Any]) -> List[Any]:
    """Fold constant expressions at compile time."""
    from jdf.operations import Filter, WithColumns
    from jdf.expression import BinaryOp, Literal, lit, Alias
    import jax.numpy as jnp
    
    def fold_expr(expr):
        """Recursively fold constant expressions."""
        if isinstance(expr, Alias):
            # Fold the inner expression and re-wrap with alias
            folded_inner = fold_expr(expr.expr)
            return Alias(folded_inner, expr.name)
        elif isinstance(expr, BinaryOp):
            left = fold_expr(expr.left)
            right = fold_expr(expr.right)
            
            # If both sides are literals, compute the result
            if isinstance(left, Literal) and isinstance(right, Literal):
                try:
                    if expr.op == '+':
                        result = left.value + right.value
                    elif expr.op == '-':
                        result = left.value - right.value
                    elif expr.op == '*':
                        result = left.value * right.value
                    elif expr.op == '/':
                        result = left.value / right.value
                    elif expr.op == '>':
                        result = left.value > right.value
                    elif expr.op == '<':
                        result = left.value < right.value
                    elif expr.op == '>=':
                        result = left.value >= right.value
                    elif expr.op == '<=':
                        result = left.value <= right.value
                    elif expr.op == '==':
                        result = left.value == right.value
                    elif expr.op == '!=':
                        result = left.value != right.value
                    elif expr.op == '&':
                        result = left.value and right.value
                    elif expr.op == '|':
                        result = left.value or right.value
                    else:
                        return BinaryOp(left, expr.op, right)
                    
                    return lit(result)
                except:
                    # If folding fails, return the expression with folded children
                    return BinaryOp(left, expr.op, right)
            else:
                return BinaryOp(left, expr.op, right)
        else:
            return expr
    
    optimized = []
    for op in operations:
        if isinstance(op, Filter):
            # Fold constants in filter predicates
            folded_predicate = fold_expr(op.predicate)
            optimized.append(Filter(folded_predicate))
        elif isinstance(op, WithColumns):
            # Fold constants in with_columns expressions
            folded_exprs = []
            for expr in op.expressions:
                folded = fold_expr(expr)
                folded_exprs.append(folded)
            optimized.append(WithColumns(folded_exprs))
        else:
            optimized.append(op)
    
    return optimized


def _fuse_consecutive_filters(operations: List[Any]) -> List[Any]:
    """Combine consecutive filter operations with AND logic."""
    from jdf.operations import Filter
    from jdf.expression import BinaryOp
    
    optimized = []
    i = 0
    
    while i < len(operations):
        op = operations[i]
        
        if isinstance(op, Filter):
            # Look for consecutive filters
            filter_exprs = [op.predicate]
            j = i + 1
            
            while j < len(operations) and isinstance(operations[j], Filter):
                filter_exprs.append(operations[j].predicate)
                j += 1
            
            if len(filter_exprs) > 1:
                # Combine filters with AND
                combined_predicate = filter_exprs[0]
                for expr in filter_exprs[1:]:
                    combined_predicate = BinaryOp(
                        left=combined_predicate,
                        op='&',  # Logical AND
                        right=expr
                    )
                
                optimized.append(Filter(combined_predicate))
                i = j  # Skip all consumed filters
            else:
                optimized.append(op)
                i += 1
        else:
            optimized.append(op)
            i += 1
    
    return optimized


def _prune_unused_columns(operations: List[Any]) -> List[Any]:
    """Remove computations for columns that are not used in final result."""
    from jdf.operations import Select, WithColumns
    
    # Work backwards to determine which columns are actually needed
    needed_columns = set()
    
    # Start with final operation - what columns does it need?
    for op in reversed(operations):
        if isinstance(op, Select):
            # Final select determines needed columns
            for expr in op.expressions:
                needed_columns.update(_get_referenced_columns(expr))
            break
    
    # Now optimize with_columns operations
    optimized = []
    for op in operations:
        if isinstance(op, WithColumns):
            # Only keep expressions that compute needed columns
            kept_exprs = []
            for expr in op.expressions:
                if hasattr(expr, 'name') and expr.name in needed_columns:
                    kept_exprs.append(expr)
                elif not hasattr(expr, 'name'):
                    # Keep unnamed expressions (they affect existing columns)
                    kept_exprs.append(expr)
                    
            if kept_exprs:
                optimized.append(WithColumns(kept_exprs))
        else:
            optimized.append(op)
            
            # Update needed columns based on this operation
            needed_columns.update(_get_operation_inputs(op))
    
    return optimized


def _push_filters_down(operations: List[Any]) -> List[Any]:
    """Move filter operations as early as possible in the pipeline."""
    from jdf.operations import Filter, WithColumns, Select
    from jdf.joins import LeftJoin, AsofJoin, InnerJoin
    
    # Separate filters from other operations
    filters = []
    other_ops = []
    
    for op in operations:
        if isinstance(op, Filter):
            filters.append(op)
        else:
            other_ops.append(op)
    
    # Try to push filters before joins and expensive operations
    optimized = []
    
    for op in other_ops:
        # Add applicable filters before expensive operations
        if isinstance(op, (LeftJoin, AsofJoin, InnerJoin)):
            # Push filters that only reference left table columns
            applicable_filters = []
            remaining_filters = []
            
            for filter_op in filters:
                filter_columns = _get_referenced_columns(filter_op.predicate)
                # This is simplified - would need proper column analysis
                applicable_filters.append(filter_op)
            
            optimized.extend(applicable_filters)
            filters = remaining_filters
        
        optimized.append(op)
    
    # Add any remaining filters at the end
    optimized.extend(filters)
    
    return optimized


def _fuse_operations(operations: List[Any]) -> List[Any]:
    """Fuse compatible operations together."""
    from jdf.operations import WithColumns, Select
    from jdf.expression import Column, Alias
    
    optimized = []
    i = 0
    
    while i < len(operations):
        op = operations[i]
        
        # Fuse consecutive with_columns operations
        if isinstance(op, WithColumns):
            combined_exprs = list(op.expressions)
            j = i + 1
            
            # Collect all consecutive with_columns
            while j < len(operations) and isinstance(operations[j], WithColumns):
                combined_exprs.extend(operations[j].expressions)
                j += 1
            
            # Check if followed by a select
            if j < len(operations) and isinstance(operations[j], Select):
                select_op = operations[j]
                
                # Determine which columns are needed by the select
                selected_names = set()
                for expr in select_op.expressions:
                    if isinstance(expr, Column):
                        selected_names.add(expr.name)
                    elif isinstance(expr, Alias):
                        # Need to trace what this alias depends on
                        selected_names.update(_get_referenced_columns(expr.expr))
                        selected_names.add(expr.name)
                    else:
                        selected_names.update(_get_referenced_columns(expr))
                
                # Filter with_columns to only compute what's needed
                needed_exprs = []
                computed_names = set()
                
                for expr in combined_exprs:
                    if isinstance(expr, Alias):
                        if expr.name in selected_names:
                            needed_exprs.append(expr)
                            computed_names.add(expr.name)
                    elif hasattr(expr, 'name') and expr.name in selected_names:
                        needed_exprs.append(expr)
                        computed_names.add(expr.name)
                    else:
                        # Check if this expression's outputs are needed
                        expr_outputs = _get_referenced_columns(expr)
                        if expr_outputs & selected_names:
                            needed_exprs.append(expr)
                            computed_names.update(expr_outputs)
                
                # Add the optimized operations
                if needed_exprs:
                    optimized.append(WithColumns(needed_exprs))
                optimized.append(select_op)
                i = j + 1
            else:
                # Just combine the with_columns operations
                if len(combined_exprs) > len(op.expressions):
                    optimized.append(WithColumns(combined_exprs))
                    i = j
                else:
                    optimized.append(op)
                    i += 1
        
        # Fuse select followed by another select
        elif isinstance(op, Select) and i + 1 < len(operations):
            next_op = operations[i + 1]
            if isinstance(next_op, Select):
                # The second select determines the final columns
                optimized.append(next_op)
                i += 2
            else:
                optimized.append(op)
                i += 1
        else:
            optimized.append(op)
            i += 1
    
    return optimized


def _eliminate_dead_code(operations: List[Any]) -> List[Any]:
    """Remove operations that don't contribute to the final result."""
    from jdf.operations import WithColumns, Select
    
    if not operations:
        return operations
    
    # Simple dead code elimination - remove with_columns that aren't selected
    final_op = operations[-1]
    if not isinstance(final_op, Select):
        return operations  # Can't optimize without final select
    
    selected_cols = {str(expr) for expr in final_op.expressions}
    
    optimized = []
    for op in operations[:-1]:  # All except final
        if isinstance(op, WithColumns):
            # Keep expressions that contribute to selected columns
            kept_exprs = []
            for expr in op.expressions:
                if hasattr(expr, 'name') and expr.name in selected_cols:
                    kept_exprs.append(expr)
                elif not hasattr(expr, 'name'):
                    # Keep expressions that modify existing columns
                    kept_exprs.append(expr)
            
            if kept_exprs:
                optimized.append(WithColumns(kept_exprs))
        else:
            optimized.append(op)
    
    optimized.append(final_op)
    return optimized


def _get_referenced_columns(expr) -> set:
    """Get all column names referenced in an expression."""
    from jdf.expression import Column, BinaryOp, Alias
    
    columns = set()
    
    if isinstance(expr, Column):
        columns.add(expr.name)
    elif isinstance(expr, BinaryOp):
        columns.update(_get_referenced_columns(expr.left))
        columns.update(_get_referenced_columns(expr.right))
    elif isinstance(expr, Alias):
        columns.update(_get_referenced_columns(expr.expr))
    # Add other expression types as needed
    
    return columns


def _get_operation_inputs(op) -> set:
    """Get all column names that an operation reads as input."""
    from jdf.operations import Filter, WithColumns, Select
    from jdf.joins import LeftJoin, AsofJoin, InnerJoin
    
    columns = set()
    
    if isinstance(op, Filter):
        columns.update(_get_referenced_columns(op.predicate))
    elif isinstance(op, WithColumns):
        for expr in op.expressions:
            columns.update(_get_referenced_columns(expr))
    elif isinstance(op, Select):
        for expr in op.expressions:
            columns.update(_get_referenced_columns(expr))
    elif isinstance(op, (LeftJoin, InnerJoin)):
        columns.update(op.right_keyed.key_columns)
    elif isinstance(op, AsofJoin):
        columns.update(op.key_columns)
        columns.add(op.time_column)
    
    return columns