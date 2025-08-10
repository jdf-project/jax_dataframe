"""Rolling window operations for JDF.

Provides rolling window functionality similar to Polars, but with JAX UDFs.
"""

from __future__ import annotations
from typing import Optional, Callable, Union, List, Dict, Any, TYPE_CHECKING
from dataclasses import dataclass
import jax.numpy as jnp
import numpy as np
from jdf.ops import OpFunction

if TYPE_CHECKING:
    from jdf.dataframe import DataFrame


@dataclass
class RollingWindow:
    """Rolling window specification for operations.
    
    Supports both time-based and count-based windows.
    """
    
    frame: DataFrame
    window_size: int  # For count-based windows
    window_period: Optional[str] = None  # For time-based windows (e.g., "5m", "1h", "1d")
    by: Optional[List[str]] = None  # Columns to group by before rolling
    order_by: Optional[str] = None  # Column to order by (typically datetime)
    min_periods: int = 1  # Minimum number of observations required
    center: bool = False  # Whether to center the window
    
    def map(self, *ops: OpFunction) -> DataFrame:
        """Apply rolling operations to the window.
        
        Args:
            ops: OpFunction objects created with @op decorator
            
        Returns:
            DataFrame with rolling operations applied
        """
        from jdf.dataframe import DataFrame
        
        if not ops:
            raise ValueError("rolling.map() requires at least one operation")
        
        # Validate operations have output names
        for i, operation in enumerate(ops):
            if not isinstance(operation, OpFunction):
                raise ValueError(f"rolling.map() requires Operation objects, got {type(operation)}")
            if operation.output_name is None:
                operation.output_name = f"rolling_{operation.func.__name__}_{i}"
        
        # Create new DataFrame with RollingAgg operation
        new_frame = DataFrame(
            operations=self.frame._collect_all_operations().copy(),
            data=self.frame.data,
            schema=self.frame.schema,
            name=self.frame.name,
            _parent=None,
            _dependencies=self.frame._dependencies.copy()
        )
        
        op = RollingAgg(
            window_size=self.window_size,
            window_period=self.window_period,
            by=self.by or [],
            order_by=self.order_by,
            min_periods=self.min_periods,
            center=self.center,
            operations=list(ops)
        )
        new_frame.operations.append(op)
        return new_frame
    
    def agg(self, *ops: OpFunction) -> DataFrame:
        """Apply aggregation operations to rolling window.
        
        This is an alias for map() for consistency with groupby API.
        """
        return self.map(*ops)
    


@dataclass
class RollingAgg:
    """Operation for aggregating functions over rolling windows."""
    window_size: int
    window_period: Optional[str]
    by: List[str]
    order_by: Optional[str]
    min_periods: int
    center: bool
    operations: List[OpFunction]
    
    def __repr__(self) -> str:
        window_str = f"period={self.window_period}" if self.window_period else f"size={self.window_size}"
        ops_str = ", ".join(str(op) for op in self.operations)
        return f"RollingAgg({window_str}, by={self.by}, ops=[{ops_str}])"


def execute_rolling_agg(
    data: Dict[str, Union[jnp.ndarray, np.ndarray]],
    op: RollingAgg
) -> Dict[str, Union[jnp.ndarray, np.ndarray]]:
    """Execute a rolling window operation.
    
    Applies the specified operations to rolling windows of the data.
    Supports both count-based and time-based windows.
    """
    from jdf.ops import prepare_inputs
    from jdf.time_utils import time_period_to_nanoseconds
    
    result = data.copy()
    n_rows = len(next(iter(data.values())))
    
    # Determine if this is time-based or count-based
    is_time_based = op.window_period is not None
    
    if is_time_based and op.order_by:
        # Time-based rolling window
        window_ns = time_period_to_nanoseconds(op.window_period)
        time_column = data[op.order_by]
        
        # Convert time column to nanoseconds if it's not already
        # Assuming it's already in the right format (int64 nanoseconds)
        
        if op.by:
            # Group by columns before applying time-based rolling
            result = _apply_time_based_rolling_grouped(
                data, op, time_column, window_ns
            )
        else:
            # Apply time-based rolling to entire dataset
            result = _apply_time_based_rolling(
                data, op, time_column, window_ns
            )
    else:
        # Count-based rolling window (existing implementation)
        # If grouping by columns, handle each group separately
        if op.by:
            # Get grouping columns
            group_arrays = [data[col] for col in op.by]
            
            # Find unique groups
            if len(group_arrays) == 1:
                arr = group_arrays[0]
                if isinstance(arr, np.ndarray) and arr.dtype == np.object_:
                    unique_vals, inverse_indices = np.unique(arr, return_inverse=True)
                else:
                    unique_vals, inverse_indices = jnp.unique(arr, return_inverse=True, size=None)
                n_groups = len(unique_vals)
            else:
                # For multiple columns, properly combine them
                # For multiple columns, we need to create composite group keys
                # Handle mixed types (numeric and string/symbol columns)
                n_rows = len(group_arrays[0])
                
                # Convert all arrays to a common format for comparison
                group_keys = []
                for i in range(n_rows):
                    key = tuple(
                        arr[i].item() if hasattr(arr[i], 'item') else arr[i] 
                        for arr in group_arrays
                    )
                    group_keys.append(key)
                
                # Find unique group combinations
                unique_keys = list(set(group_keys))
                n_groups = len(unique_keys)
                
                # Create inverse indices mapping each row to its group
                key_to_group = {key: idx for idx, key in enumerate(unique_keys)}
                inverse_indices = jnp.array([key_to_group[key] for key in group_keys])
            
            # Apply rolling operations within each group
            for operation in op.operations:
                output = jnp.zeros(n_rows)
                
                for group_id in range(n_groups):
                    mask = inverse_indices == group_id
                    indices = jnp.where(mask)[0]
                    
                    # Apply rolling window within this group
                    group_output = _apply_rolling_to_indices(
                        data, operation, indices, op.window_size, op.min_periods, op.center
                    )
                    output = output.at[indices].set(group_output)
                
                result[operation.output_name] = output
        else:
            # No grouping - apply rolling to entire dataset
            for operation in op.operations:
                indices = jnp.arange(n_rows)
                output = _apply_rolling_to_indices(
                    data, operation, indices, op.window_size, op.min_periods, op.center
                )
                result[operation.output_name] = output
    
    return result


def _apply_time_based_rolling(
    data: dict,
    op: RollingAgg,
    time_column: jnp.ndarray,
    window_ns: int
) -> dict:
    """Apply time-based rolling window to entire dataset."""
    from jdf.ops import prepare_inputs
    
    result = data.copy()
    n_rows = len(time_column)
    
    for operation in op.operations:
        output = jnp.zeros(n_rows)
        
        for i in range(n_rows):
            current_time = time_column[i]
            
            # Calculate time window boundaries
            if op.center:
                half_window = window_ns // 2
                start_time = current_time - half_window
                end_time = current_time + half_window + (window_ns % 2)
            else:
                # Backward-looking window - inclusive of current point
                # 5 minute window means include all points from (current - 5min) to current, inclusive
                start_time = current_time - window_ns
                end_time = current_time
            
            # Find indices within time window (inclusive on both ends for backward-looking)
            # Use > start_time to exclude the point exactly 5 minutes ago
            window_mask = (time_column > start_time) & (time_column <= end_time)
            window_indices = jnp.where(window_mask)[0]
            
            # Check minimum periods
            if len(window_indices) < op.min_periods:
                output = output.at[i].set(jnp.nan)
                continue
            
            # Prepare inputs for this window
            inputs = prepare_inputs(data, operation.inputs, window_mask)
            
            # Apply the operation
            try:
                result_val = operation.func(*inputs)
                
                # For rolling, we expect a scalar result
                if hasattr(result_val, 'shape') and result_val.shape != ():
                    # If array returned, take the appropriate value
                    if not op.center:
                        result_val = result_val[-1] if len(result_val) > 0 else jnp.nan
                    else:
                        # For centered window, take middle value
                        result_val = result_val[len(result_val) // 2] if len(result_val) > 0 else jnp.nan
                
                output = output.at[i].set(result_val)
            except Exception as e:
                # Set NaN on error
                output = output.at[i].set(jnp.nan)
        
        result[operation.output_name] = output
    
    return result


def _apply_time_based_rolling_grouped(
    data: dict,
    op: RollingAgg,
    time_column: jnp.ndarray,
    window_ns: int
) -> dict:
    """Apply time-based rolling window with grouping."""
    from jdf.ops import prepare_inputs
    
    result = data.copy()
    n_rows = len(time_column)
    
    # Get grouping columns
    group_arrays = [data[col] for col in op.by]
    
    # Find unique groups (simplified for single column)
    if len(group_arrays) == 1:
        arr = group_arrays[0]
        if isinstance(arr, np.ndarray) and arr.dtype == np.object_:
            unique_vals, inverse_indices = np.unique(arr, return_inverse=True)
        else:
            unique_vals, inverse_indices = jnp.unique(arr, return_inverse=True, size=None)
        n_groups = len(unique_vals)
    else:
        # Handle multiple grouping columns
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
    
    # Apply rolling operations within each group
    for operation in op.operations:
        output = jnp.zeros(n_rows)
        
        for group_id in range(n_groups):
            group_mask = inverse_indices == group_id
            group_indices = jnp.where(group_mask)[0]
            group_times = time_column[group_indices]
            
            # Apply time-based rolling within this group
            for local_idx, global_idx in enumerate(group_indices):
                current_time = group_times[local_idx]
                
                # Calculate time window boundaries
                if op.center:
                    half_window = window_ns // 2
                    start_time = current_time - half_window
                    end_time = current_time + half_window + (window_ns % 2)
                    # Find indices within time window AND within group
                    time_mask = (group_times >= start_time) & (group_times < end_time)
                else:
                    # Backward-looking window - inclusive of current point
                    # 5 minute window means include all points from (current - 5min) to current, inclusive
                    start_time = current_time - window_ns
                    end_time = current_time
                    # Find indices within time window AND within group (inclusive)
                    # Use > start_time to exclude the point exactly 5 minutes ago
                    time_mask = (group_times > start_time) & (group_times <= end_time)
                window_local_indices = jnp.where(time_mask)[0]
                window_global_indices = group_indices[window_local_indices]
                
                # Check minimum periods
                if len(window_global_indices) < op.min_periods:
                    output = output.at[global_idx].set(jnp.nan)
                    continue
                
                # Create mask for window
                window_mask = jnp.zeros(n_rows, dtype=bool)
                window_mask = window_mask.at[window_global_indices].set(True)
                
                # Prepare inputs for this window
                inputs = prepare_inputs(data, operation.inputs, window_mask)
                
                # Apply the operation
                try:
                    result_val = operation.func(*inputs)
                    
                    # For rolling, we expect a scalar result
                    if hasattr(result_val, 'shape') and result_val.shape != ():
                        if not op.center:
                            result_val = result_val[-1] if len(result_val) > 0 else jnp.nan
                        else:
                            result_val = result_val[len(result_val) // 2] if len(result_val) > 0 else jnp.nan
                    
                    output = output.at[global_idx].set(result_val)
                except Exception:
                    output = output.at[global_idx].set(jnp.nan)
        
        result[operation.output_name] = output
    
    return result


def _apply_rolling_to_indices(
    data: dict,
    operation: OpFunction,
    indices: jnp.ndarray,
    window_size: int,
    min_periods: int,
    center: bool
) -> jnp.ndarray:
    """Apply rolling operation to specific indices with streaming optimization."""
    from jdf.ops import prepare_inputs
    from jdf.incremental_analyzer import RollingIncrementalAnalyzer, IncrementalPattern
    
    n_indices = len(indices)
    output = jnp.zeros(n_indices)
    
    # Try to use streaming optimization first
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(operation.func)
    
    if strategy.pattern != IncrementalPattern.NOT_INCREMENTABLE and not center:
        # Use streaming approach for non-centered windows with incrementable operations
        return _apply_streaming_rolling(
            data, operation, indices, window_size, min_periods, strategy
        )
    else:
        # Fallback to traditional window computation
        return _apply_traditional_rolling(
            data, operation, indices, window_size, min_periods, center
        )


def _apply_streaming_rolling(
    data: dict,
    operation: OpFunction,
    indices: jnp.ndarray,
    window_size: int,
    min_periods: int,
    strategy
) -> jnp.ndarray:
    """Apply rolling operation using streaming/incremental approach (O(n) complexity)."""
    from jdf.ops import prepare_inputs
    import collections
    
    n_indices = len(indices)
    output = jnp.zeros(n_indices)
    
    # Get the data array once (more efficient than prepare_inputs each time)
    if not operation.inputs:
        return output
    
    # Extract the column data efficiently
    column_name = operation.inputs[0]  # Assume single column for now
    if column_name not in data:
        return output
        
    full_data = data[column_name]
    
    # Extract values for our indices only
    input_values = full_data[indices] if len(indices) < len(full_data) else full_data
    
    # True O(n) streaming implementation using incremental state
    if strategy.pattern.value == "sum":
        # O(n) sum using sliding window
        current_sum = 0.0
        window_queue = collections.deque()
        
        for i in range(n_indices):
            # Add new value to window
            new_value = input_values[i]
            if not jnp.isnan(new_value):
                current_sum += new_value
                window_queue.append(new_value)
            else:
                window_queue.append(jnp.nan)
            
            # Remove old values if window is full
            while len(window_queue) > window_size:
                old_value = window_queue.popleft()
                if not jnp.isnan(old_value):
                    current_sum -= old_value
            
            # Check minimum periods
            valid_count = sum(1 for val in window_queue if not jnp.isnan(val))
            if valid_count < min_periods:
                output = output.at[i].set(jnp.nan)
            else:
                output = output.at[i].set(current_sum)
                
    elif strategy.pattern.value == "mean":
        # O(n) mean using sliding window
        current_sum = 0.0
        valid_count = 0
        window_queue = collections.deque()
        
        for i in range(n_indices):
            # Add new value to window
            new_value = input_values[i]
            if not jnp.isnan(new_value):
                current_sum += new_value
                valid_count += 1
                window_queue.append(new_value)
            else:
                window_queue.append(jnp.nan)
            
            # Remove old values if window is full
            while len(window_queue) > window_size:
                old_value = window_queue.popleft()
                if not jnp.isnan(old_value):
                    current_sum -= old_value
                    valid_count -= 1
            
            # Check minimum periods and compute mean
            if valid_count < min_periods:
                output = output.at[i].set(jnp.nan)
            else:
                output = output.at[i].set(current_sum / valid_count if valid_count > 0 else jnp.nan)
                
    elif strategy.pattern.value in ["max", "min"]:
        # For min/max, we can't easily do incremental updates when removing elements
        # Fall back to O(w) per window (still better than O(n*w) with prepare_inputs)
        for i in range(n_indices):
            start_idx = max(0, i - window_size + 1)
            end_idx = i + 1
            
            if (end_idx - start_idx) < min_periods:
                output = output.at[i].set(jnp.nan)
                continue
                
            window_data = input_values[start_idx:end_idx]
            valid_data = window_data[~jnp.isnan(window_data)]
            
            if len(valid_data) == 0:
                output = output.at[i].set(jnp.nan)
            else:
                if strategy.pattern.value == "max":
                    result = jnp.max(valid_data)
                else:  # min
                    result = jnp.min(valid_data)
                output = output.at[i].set(result)
    else:
        # For other patterns or fallback, use optimized direct computation
        # Still faster than traditional because we avoid prepare_inputs overhead
        for i in range(n_indices):
            start_idx = max(0, i - window_size + 1)
            end_idx = i + 1
            
            if (end_idx - start_idx) < min_periods:
                output = output.at[i].set(jnp.nan)
                continue
                
            window_data = input_values[start_idx:end_idx]
            valid_data = window_data[~jnp.isnan(window_data)]
            
            if len(valid_data) == 0:
                output = output.at[i].set(jnp.nan)
            else:
                # Use the strategy functions for other patterns
                try:
                    result = operation.func(valid_data)
                    if hasattr(result, 'shape') and result.shape != ():
                        result = result[0] if len(result) > 0 else jnp.nan
                    output = output.at[i].set(result)
                except Exception:
                    output = output.at[i].set(jnp.nan)
    
    return output


def _apply_traditional_rolling(
    data: dict,
    operation: OpFunction, 
    indices: jnp.ndarray,
    window_size: int,
    min_periods: int,
    center: bool
) -> jnp.ndarray:
    """Apply rolling operation using traditional window-by-window computation (O(n*w) complexity)."""
    from jdf.ops import prepare_inputs
    
    n_indices = len(indices)
    output = jnp.zeros(n_indices)
    
    # Determine window offset based on centering
    if center:
        offset_start = -(window_size // 2)
        offset_end = window_size // 2 + (window_size % 2)
    else:
        offset_start = -(window_size - 1)
        offset_end = 1
    
    for i in range(n_indices):
        # Calculate window boundaries
        start_idx = max(0, i + offset_start)
        end_idx = min(n_indices, i + offset_end)
        window_indices = indices[start_idx:end_idx]
        
        # Check minimum periods
        if len(window_indices) < min_periods:
            output = output.at[i].set(jnp.nan)
            continue
        
        # Create mask for window
        window_mask = jnp.zeros(len(next(iter(data.values()))), dtype=bool)
        window_mask = window_mask.at[window_indices].set(True)
        
        # Prepare inputs for this window
        inputs = prepare_inputs(data, operation.inputs, window_mask)
        
        # Apply the operation
        try:
            result = operation.func(*inputs)
            
            # For rolling, we expect a scalar result
            if hasattr(result, 'shape') and result.shape != ():
                # If array returned, take the appropriate value (e.g., last for current)
                if not center:
                    result = result[-1] if len(result) > 0 else jnp.nan
                else:
                    # For centered window, take middle value
                    result = result[len(result) // 2] if len(result) > 0 else jnp.nan
            
            output = output.at[i].set(result)
        except Exception as e:
            # Set NaN on error
            output = output.at[i].set(jnp.nan)
    
    return output


@dataclass
class GroupByDynamic:
    """Dynamic groupby for time series data.
    
    Similar to Polars' group_by_dynamic, groups data into time windows.
    """
    
    frame: DataFrame
    index_column: str  # Datetime column to use as index
    every: str  # Window size (e.g., "1h", "1d", "1w")
    period: Optional[str] = None  # Period size for overlapping windows
    offset: Optional[str] = None  # Offset from start
    by: Optional[List[str]] = None  # Additional grouping columns
    closed: str = "left"  # Whether intervals are closed on left/right/both/neither
    
    def agg(self, *ops: OpFunction) -> DataFrame:
        """Aggregate using operations over dynamic time windows."""
        from jdf.dataframe import DataFrame
        
        if not ops:
            raise ValueError("group_by_dynamic.agg() requires at least one operation")
        
        # Validate operations
        for i, operation in enumerate(ops):
            if not isinstance(operation, OpFunction):
                raise ValueError(f"agg() requires Operation objects, got {type(operation)}")
            if operation.output_name is None:
                operation.output_name = f"dynamic_{operation.func.__name__}_{i}"
        
        # Create new DataFrame with DynamicGroupByAgg operation
        new_frame = DataFrame(
            operations=self.frame._collect_all_operations().copy(),
            data=self.frame.data,
            schema=None,  # Schema changes after aggregation
            name=self.frame.name,
            _parent=None,
            _dependencies=self.frame._dependencies.copy()
        )
        
        op = DynamicGroupByAgg(
            index_column=self.index_column,
            every=self.every,
            period=self.period,
            offset=self.offset,
            by=self.by or [],
            closed=self.closed,
            operations=list(ops)
        )
        new_frame.operations.append(op)
        return new_frame


@dataclass
class DynamicGroupByAgg:
    """Operation for dynamic time-based groupby aggregation."""
    index_column: str
    every: str
    period: Optional[str]
    offset: Optional[str]
    by: List[str]
    closed: str
    operations: List[OpFunction]
    
    def __repr__(self) -> str:
        ops_str = ", ".join(str(op) for op in self.operations)
        return f"DynamicGroupByAgg(index={self.index_column}, every={self.every}, ops=[{ops_str}])"


def parse_duration(duration_str: str) -> int:
    """Parse duration string to nanoseconds.
    
    Supports formats like:
    - "5m" -> 5 minutes
    - "1h" -> 1 hour  
    - "1d" -> 1 day
    - "1w" -> 1 week
    """
    if not duration_str:
        raise ValueError("Duration string cannot be empty")
    
    # Extract number and unit
    import re
    match = re.match(r'^(\d+)([smhdw])$', duration_str)
    if not match:
        raise ValueError(f"Invalid duration format: {duration_str}")
    
    number = int(match.group(1))
    unit = match.group(2)
    
    # Convert to nanoseconds
    multipliers = {
        's': 1_000_000_000,  # seconds
        'm': 60_000_000_000,  # minutes
        'h': 3_600_000_000_000,  # hours
        'd': 86_400_000_000_000,  # days
        'w': 604_800_000_000_000,  # weeks
    }
    
    return number * multipliers[unit]


def execute_dynamic_groupby_agg(
    data: Dict[str, Union[jnp.ndarray, np.ndarray]],
    op: DynamicGroupByAgg
) -> Dict[str, Union[jnp.ndarray, np.ndarray]]:
    """Execute dynamic time-based groupby aggregation.
    
    Groups data into time windows and applies aggregation operations.
    """
    from jdf.ops import prepare_inputs
    
    # Get the datetime index column
    if op.index_column not in data:
        raise ValueError(f"Index column '{op.index_column}' not found in data")
    
    datetime_array = data[op.index_column]
    
    # Parse window parameters - everything in nanoseconds
    window_ns = parse_duration(op.every)
    period_ns = parse_duration(op.period) if op.period else window_ns
    offset_ns = parse_duration(op.offset) if op.offset else 0
    
    # Datetime is already in nanoseconds (our standard)
    if isinstance(datetime_array, np.ndarray):
        time_ns = datetime_array.astype(np.int64)
    else:
        time_ns = datetime_array.astype(jnp.int64)
    
    # Calculate window boundaries
    min_time = jnp.min(time_ns) + offset_ns
    max_time = jnp.max(time_ns)
    
    # Generate window starts
    window_starts = []
    current = min_time
    while current <= max_time:
        window_starts.append(current)
        current += period_ns
    
    # Create result arrays
    result = {}
    
    # Add window start times to result
    result['window_start'] = jnp.array(window_starts)
    
    # If additional groupby columns, handle them
    if op.by:
        # For now, simplified - just use first additional groupby column
        # In full implementation, would need to handle multiple groupby columns
        pass
    
    # Apply operations to each window
    for operation in op.operations:
        window_results = []
        
        for window_start in window_starts:
            window_end = window_start + window_ns
            
            # Create mask for this window
            if op.closed == "left":
                mask = (time_ns >= window_start) & (time_ns < window_end)
            elif op.closed == "right":
                mask = (time_ns > window_start) & (time_ns <= window_end)
            elif op.closed == "both":
                mask = (time_ns >= window_start) & (time_ns <= window_end)
            else:  # neither
                mask = (time_ns > window_start) & (time_ns < window_end)
            
            # Prepare inputs for this window
            inputs = prepare_inputs(data, operation.inputs, mask)
            
            # Apply operation
            if jnp.any(mask):
                try:
                    agg_value = operation.func(*inputs)
                    # Ensure scalar
                    if hasattr(agg_value, 'shape') and agg_value.shape != ():
                        raise ValueError(f"Aggregation must return scalar, got shape {agg_value.shape}")
                    window_results.append(agg_value)
                except Exception as e:
                    window_results.append(jnp.nan)
            else:
                window_results.append(jnp.nan)
        
        result[operation.output_name] = jnp.array(window_results)
    
    return result


@dataclass
class CumulativeWindow:
    """Cumulative window specification for operations.
    
    Cumulative operations are like rolling windows with unbounded size,
    accumulating values from the start to the current position.
    """
    
    frame: DataFrame
    by: Optional[List[str]] = None  # Columns to group by before cumulative
    
    def agg(self, *ops: OpFunction) -> DataFrame:
        """Aggregate cumulatively using operations.
        
        Each row gets the aggregation of all rows from start to current position.
        
        Args:
            ops: OpFunction objects created with @op decorator
            
        Returns:
            DataFrame with cumulative aggregations applied
            
        Example:
            >>> @op
            >>> def sum(x: jnp.ndarray) -> jnp.ndarray:
            >>>     return jnp.sum(x)
            >>> 
            >>> df.cumulative().agg(sum("value").alias("running_total"))
        """
        from jdf.dataframe import DataFrame
        
        if not ops:
            raise ValueError("cumulative.agg() requires at least one operation")
        
        # Validate operations have output names
        for i, operation in enumerate(ops):
            if not isinstance(operation, OpFunction):
                raise ValueError(f"cumulative.agg() requires OpFunction objects, got {type(operation)}")
            if operation.output_name is None:
                operation.output_name = f"cumulative_{operation.func.__name__}_{i}"
        
        # Create new DataFrame with CumulativeApply operation
        new_frame = DataFrame(
            operations=self.frame._collect_all_operations().copy(),
            data=self.frame.data,
            schema=self.frame.schema,
            name=self.frame.name,
            _parent=None,
            _dependencies=self.frame._dependencies.copy()
        )
        
        op = CumulativeAgg(
            by=self.by or [],
            operations=list(ops)
        )
        new_frame.operations.append(op)
        return new_frame
    
    def map(self, *ops: OpFunction) -> DataFrame:
        """Apply operations over expanding windows.
        
        Maps functions over cumulative windows.
        """
        return self.agg(*ops)
    


@dataclass
class GroupByCumulative:
    """Cumulative operations within groups.
    
    Like CumulativeWindow but respects group boundaries.
    """
    
    frame: DataFrame
    by: List[str]  # Grouping columns
    
    def agg(self, *ops: OpFunction) -> DataFrame:
        """Aggregate cumulatively within each group.
        
        Args:
            ops: OpFunction objects for cumulative aggregations
            
        Returns:
            DataFrame with cumulative aggregations applied within groups
            
        Example:
            >>> @op
            >>> def max(x: jnp.ndarray) -> jnp.ndarray:
            >>>     return jnp.max(x)
            >>> 
            >>> df.groupby("group").cumulative().agg(max("price").alias("running_max"))
        """
        from jdf.dataframe import DataFrame
        
        if not ops:
            raise ValueError("groupby.cumulative.agg() requires at least one operation")
        
        # Validate operations
        for i, operation in enumerate(ops):
            if not isinstance(operation, OpFunction):
                raise ValueError(f"cumulative.agg() requires OpFunction objects, got {type(operation)}")
            if operation.output_name is None:
                operation.output_name = f"cumulative_{operation.func.__name__}_{i}"
        
        # Reuse CumulativeApply with groupby columns
        new_frame = DataFrame(
            operations=self.frame._collect_all_operations().copy(),
            data=self.frame.data,
            schema=self.frame.schema,
            name=self.frame.name,
            _parent=None,
            _dependencies=self.frame._dependencies.copy()
        )
        
        op = CumulativeAgg(
            by=self.by,
            operations=list(ops)
        )
        new_frame.operations.append(op)
        return new_frame
    
    def map(self, *ops: OpFunction) -> DataFrame:
        """Apply operations cumulatively within groups.
        
        Maps functions over cumulative windows within each group.
        """
        return self.agg(*ops)
    


@dataclass
class CumulativeAgg:
    """Operation for aggregating cumulative functions."""
    by: List[str]  # Grouping columns (empty for no grouping)
    operations: List[OpFunction]
    
    def __repr__(self) -> str:
        ops_str = ", ".join(str(op) for op in self.operations)
        by_str = f"by={self.by}, " if self.by else ""
        return f"CumulativeAgg({by_str}ops=[{ops_str}])"


def execute_cumulative_agg(
    data: Dict[str, Union[jnp.ndarray, np.ndarray]],
    op: CumulativeAgg
) -> Dict[str, Union[jnp.ndarray, np.ndarray]]:
    """Execute cumulative operations.
    
    Applies cumulative functions that accumulate values from start to current position.
    """
    from jdf.ops import prepare_inputs
    
    result = data.copy()
    n_rows = len(next(iter(data.values())))
    
    if op.by:
        # Grouped cumulative operations
        group_arrays = [data[col] for col in op.by]
        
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
        
        # Apply cumulative operations within each group
        for operation in op.operations:
            output = jnp.zeros(n_rows)
            
            for group_id in range(n_groups):
                group_mask = inverse_indices == group_id
                group_indices = jnp.where(group_mask)[0]
                
                # Apply cumulative operation within this group
                group_output = _apply_cumulative_to_indices(
                    data, operation, group_indices
                )
                output = output.at[group_indices].set(group_output)
            
            result[operation.output_name] = output
    else:
        # No grouping - apply cumulative to entire dataset
        for operation in op.operations:
            indices = jnp.arange(n_rows)
            output = _apply_cumulative_to_indices(data, operation, indices)
            result[operation.output_name] = output
    
    return result


def _apply_cumulative_to_indices(
    data: dict,
    operation: OpFunction,
    indices: jnp.ndarray
) -> jnp.ndarray:
    """Apply cumulative operation to specific indices.
    
    This creates an expanding window from start to current position.
    """
    from jdf.ops import prepare_inputs
    
    n_indices = len(indices)
    output = jnp.zeros(n_indices)
    
    for i in range(n_indices):
        # Cumulative window: from start to current position (inclusive)
        window_indices = indices[:i+1]
        
        # Create mask for window
        window_mask = jnp.zeros(len(next(iter(data.values()))), dtype=bool)
        window_mask = window_mask.at[window_indices].set(True)
        
        # Prepare inputs for this window
        inputs = prepare_inputs(data, operation.inputs, window_mask)
        
        # Apply the operation
        try:
            result = operation.func(*inputs)
            
            # For cumulative, we expect either:
            # 1. A scalar (aggregation over window)
            # 2. An array where we take the last value
            if hasattr(result, 'shape') and result.shape != ():
                # Array returned - take last value for cumulative
                result = result[-1] if len(result) > 0 else jnp.nan
            
            output = output.at[i].set(result)
        except Exception:
            # Set NaN on error
            output = output.at[i].set(jnp.nan)
    
    return output