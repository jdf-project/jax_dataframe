"""Join operations for JDF, following KDB's efficient algorithms.

Implements KDB-style joins with:
- First-match semantics for duplicate keys
- Efficient as-of joins for time series
- Traceable JAX operations throughout
"""

from __future__ import annotations
from typing import Dict, List, Optional, Union, TYPE_CHECKING, Tuple
from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from jdf.dataframe import DataFrame
    from jdf.keyed import KeyedDataFrame


@dataclass
class LeftJoin:
    """Left join operation requiring keyed right table (KDB lj).
    
    Attributes:
        right_keyed: KeyedDataFrame to join with
        use_first_match: If True, use first match only (KDB semantics)
    """
    right_keyed: KeyedDataFrame
    use_first_match: bool = True
    
    def __repr__(self) -> str:
        return f"LeftJoin(keys={self.right_keyed.key_columns})"


@dataclass
class AsofJoin:
    """As-of join operation for time series (KDB aj).
    
    Does NOT require keyed tables, but assumes sorted data.
    
    Attributes:
        right_frame: DataFrame to join with
        key_columns: Columns to match exactly
        time_column: Column for as-of matching (<=)
        auto_sort: Whether to automatically sort data
    """
    right_frame: DataFrame
    key_columns: List[str]
    time_column: str
    auto_sort: bool = True
    
    def __repr__(self) -> str:
        return f"AsofJoin(keys={self.key_columns}, time={self.time_column})"


@dataclass
class InnerJoin:
    """Inner join operation requiring keyed right table (KDB ij)."""
    right_keyed: KeyedDataFrame
    use_first_match: bool = True
    
    def __repr__(self) -> str:
        return f"InnerJoin(keys={self.right_keyed.key_columns})"


def sort_by_columns(
    data: Dict[str, Union[jnp.ndarray, np.ndarray]], 
    columns: List[str]
) -> Tuple[Dict[str, Union[jnp.ndarray, np.ndarray]], Union[jnp.ndarray, np.ndarray]]:
    """Multi-column sort handling both JAX and numpy arrays.
    
    Args:
        data: Dictionary of column arrays (JAX or numpy)
        columns: Column names to sort by
    
    Returns:
        Tuple of (sorted data dict, sort indices)
    """
    if not columns:
        n = len(next(iter(data.values())))
        return data, np.arange(n)
    
    n = len(data[columns[0]])
    indices = np.arange(n)
    
    # Stable sort from last to first column (for correct multi-column sorting)
    for col in reversed(columns):
        if col in data:
            arr = data[col]
            # Handle both numpy and JAX arrays
            if isinstance(arr, np.ndarray):
                # String or other numpy array
                sorted_idx = np.argsort(arr[indices], kind='stable')
            else:
                # JAX array - convert to numpy for sorting
                arr_np = np.array(arr)
                sorted_idx = np.argsort(arr_np[indices], kind='stable')
            indices = indices[sorted_idx]
    
    # Apply sort to all columns
    sorted_data = {}
    for col, arr in data.items():
        if isinstance(arr, np.ndarray):
            sorted_data[col] = arr[indices]
        else:
            # JAX array
            sorted_data[col] = arr[indices]
    
    return sorted_data, indices


def lj_kernel(
    left_data: Dict[str, Union[jnp.ndarray, np.ndarray]],
    right_key_data: Dict[str, Union[jnp.ndarray, np.ndarray]], 
    right_value_data: Dict[str, Union[jnp.ndarray, np.ndarray]],
    key_columns: List[str]
) -> Dict[str, Union[jnp.ndarray, np.ndarray]]:
    """Left join kernel with first-match semantics (KDB-style).
    
    Performs a linear search through keys, returning first match only.
    This matches KDB's behavior where duplicate keys return first occurrence.
    
    Args:
        left_data: Left table data
        right_key_data: Right table key columns
        right_value_data: Right table value columns
        key_columns: Column names to join on
    
    Returns:
        Joined data dictionary
    """
    n_left = len(left_data[list(left_data.keys())[0]])
    n_right = len(right_key_data[key_columns[0]]) if key_columns else 0
    
    # Start with all left columns
    result = left_data.copy()
    
    # For each column in right table (both key and value columns)
    # Right columns will replace left columns if they overlap
    all_right_data = {**right_key_data, **right_value_data}
    
    for val_col, val_array in all_right_data.items():
        # Skip if this is a key column that's already in left data
        # (key columns are used for matching but don't get duplicated)
        if val_col in key_columns and val_col in left_data:
            continue
        
        # For overlapping non-key columns, replace entirely with right column's type
        # This ensures type consistency (right table takes precedence)
        
        # Initialize column with right table's type (will be replaced with matches)
        if isinstance(val_array, np.ndarray) and val_array.dtype == np.object_:
            # String column - keep as numpy
            result[val_col] = np.full(n_left, None, dtype=object)
        elif hasattr(val_array, 'dtype') and val_array.dtype in [jnp.int32, jnp.int64]:
            # For integer columns, use a sentinel value
            result[val_col] = jnp.full(n_left, -1, dtype=val_array.dtype)
        else:
            result[val_col] = jnp.full(n_left, jnp.nan, dtype=val_array.dtype if hasattr(val_array, 'dtype') else jnp.float32)
        
        # For single key column (common case)
        if len(key_columns) == 1:
            key = key_columns[0]
            left_keys = left_data[key]
            right_keys = right_key_data[key]
            
            # Check if this is a string column (not symbol)
            if isinstance(left_keys, np.ndarray) and left_keys.dtype == np.object_:
                # String comparison (non-traceable)
                for i in range(n_left):
                    for j in range(n_right):
                        if left_keys[i] == right_keys[j]:
                            # First match found
                            if isinstance(val_array, np.ndarray):
                                result[val_col][i] = val_array[j]
                            else:
                                result[val_col] = result[val_col].at[i].set(val_array[j])
                            break
            else:
                # Numeric/Symbol comparison - vectorized approach (traceable)
                for i in range(n_left):
                    # Find first match (linear search, KDB-style)
                    matches = right_keys == left_keys[i]
                    match_indices = jnp.where(matches)[0]
                    
                    if len(match_indices) > 0:
                        # Take first match only
                        first_idx = match_indices[0]
                        if isinstance(val_array, np.ndarray):
                            result[val_col][i] = val_array[first_idx]
                        else:
                            result[val_col] = result[val_col].at[i].set(val_array[first_idx])
        
        else:
            # Multiple key columns - need to match all
            for i in range(n_left):
                # Check each right row for match
                for j in range(n_right):
                    all_match = True
                    for key in key_columns:
                        if left_data[key][i] != right_key_data[key][j]:
                            all_match = False
                            break
                    
                    if all_match:
                        # First match found - take value and stop
                        result[val_col] = result[val_col].at[i].set(val_array[j])
                        break  # First match only!
    
    return result


def aj_kernel(
    left_data: Dict[str, Union[jnp.ndarray, np.ndarray]],
    right_data: Dict[str, Union[jnp.ndarray, np.ndarray]],
    key_columns: List[str],
    time_column: str
) -> Dict[str, Union[jnp.ndarray, np.ndarray]]:
    """As-of join kernel with automatic sorting (KDB aj).
    
    For each row in left table, finds the most recent matching row
    in right table where keys match and time <= left time.
    
    Args:
        left_data: Left table data
        right_data: Right table data  
        key_columns: Columns to match exactly
        time_column: Column for as-of time matching
    
    Returns:
        Joined data dictionary
    """
    # Sort both tables by (keys, time) if needed
    sort_cols = key_columns + [time_column]
    left_sorted, _ = sort_by_columns(left_data, sort_cols)
    right_sorted, _ = sort_by_columns(right_data, sort_cols)
    
    n_left = len(left_sorted[time_column])
    
    # Initialize result with all left columns
    result = left_sorted.copy()
    
    # Get value columns from right (those not in keys or time)
    right_value_cols = [c for c in right_sorted.keys() 
                        if c not in key_columns and c != time_column]
    
    # Handle single key column case (most common)
    if len(key_columns) == 1:
        key_col = key_columns[0]
        left_keys = left_sorted[key_col]
        right_keys = right_sorted[key_col]
        left_times = left_sorted[time_column]
        right_times = right_sorted[time_column]
        
        # Get unique keys (handle string columns)
        if isinstance(left_keys, np.ndarray) and left_keys.dtype == np.object_:
            unique_keys = np.unique(left_keys)
        else:
            unique_keys = jnp.unique(left_keys)
        
        for val_col in right_value_cols:
            right_vals = right_sorted[val_col]
            
            # Initialize result column
            if right_vals.dtype in [jnp.int32, jnp.int64]:
                result[val_col] = jnp.full(n_left, -1, dtype=right_vals.dtype)
            else:
                result[val_col] = jnp.full(n_left, jnp.nan, dtype=right_vals.dtype)
            
            # Process each key group
            for key_val in unique_keys:
                # Get masks for this key (handle strings)
                if isinstance(left_keys, np.ndarray) and left_keys.dtype == np.object_:
                    left_mask = left_keys == key_val
                    right_mask = right_keys == key_val
                else:
                    left_mask = left_keys == key_val
                    right_mask = right_keys == key_val
                
                # Get indices where masks are true
                if isinstance(left_mask, np.ndarray):
                    left_indices = np.where(left_mask)[0]
                    right_indices = np.where(right_mask)[0]
                else:
                    left_indices = jnp.where(left_mask)[0]
                    right_indices = jnp.where(right_mask)[0]
                
                if len(right_indices) > 0:
                    # Times and values for this key group
                    right_times_key = right_times[right_indices]
                    right_vals_key = right_vals[right_indices]
                    
                    # For each left row with this key
                    for left_idx in left_indices:
                        left_time = left_times[left_idx]
                        
                        # Binary search for most recent time <= left_time
                        # searchsorted with side='right' gives first element > left_time
                        # so we subtract 1 to get last element <= left_time
                        pos = jnp.searchsorted(right_times_key, left_time, side='right') - 1
                        
                        if pos >= 0:
                            # Found a valid as-of match
                            result[val_col] = result[val_col].at[left_idx].set(
                                right_vals_key[pos]
                            )
    
    elif len(key_columns) == 0:
        # No key columns - just time-based join
        left_times = left_sorted[time_column]
        right_times = right_sorted[time_column]
        
        for val_col in right_value_cols:
            right_vals = right_sorted[val_col]
            
            # Binary search for each left time
            indices = jnp.searchsorted(right_times, left_times, side='right') - 1
            indices = jnp.clip(indices, -1, len(right_times) - 1)
            
            # Set values where valid match found
            valid = indices >= 0
            if right_vals.dtype in [jnp.int32, jnp.int64]:
                result[val_col] = jnp.where(valid, right_vals[indices], -1)
            else:
                result[val_col] = jnp.where(valid, right_vals[indices], jnp.nan)
    
    else:
        # Multiple key columns - more complex but same principle
        # For simplicity, we'll handle this with a loop approach
        # In production, this could be optimized further
        left_times = left_sorted[time_column]
        right_times = right_sorted[time_column]
        
        for val_col in right_value_cols:
            right_vals = right_sorted[val_col]
            
            if right_vals.dtype in [jnp.int32, jnp.int64]:
                result[val_col] = jnp.full(n_left, -1, dtype=right_vals.dtype)
            else:
                result[val_col] = jnp.full(n_left, jnp.nan, dtype=right_vals.dtype)
            
            # Check each left row
            for i in range(n_left):
                best_time = -jnp.inf
                best_val = None
                
                # Find best match in right table
                for j in range(len(right_times)):
                    # Check if all keys match
                    keys_match = all(
                        left_sorted[k][i] == right_sorted[k][j]
                        for k in key_columns
                    )
                    
                    if keys_match and right_times[j] <= left_times[i]:
                        if right_times[j] > best_time:
                            best_time = right_times[j]
                            best_val = right_vals[j]
                
                if best_val is not None:
                    result[val_col] = result[val_col].at[i].set(best_val)
    
    return result


def ij_kernel(
    left_data: Dict[str, jnp.ndarray],
    right_key_data: Dict[str, jnp.ndarray],
    right_value_data: Dict[str, jnp.ndarray],
    key_columns: List[str]
) -> Dict[str, jnp.ndarray]:
    """Inner join kernel with first-match semantics.
    
    Only returns rows where keys match in both tables.
    
    Args:
        left_data: Left table data
        right_key_data: Right table key columns
        right_value_data: Right table value columns
        key_columns: Column names to join on
    
    Returns:
        Joined data dictionary with only matching rows
    """
    n_left = len(left_data[list(left_data.keys())[0]])
    
    # Track which left rows have matches
    has_match = jnp.zeros(n_left, dtype=bool)
    
    # First pass: determine which rows match
    if len(key_columns) == 1:
        key = key_columns[0]
        left_keys = left_data[key]
        right_keys = right_key_data[key]
        
        for i in range(n_left):
            matches = right_keys == left_keys[i]
            if jnp.any(matches):
                has_match = has_match.at[i].set(True)
    else:
        # Multiple keys - check all
        n_right = len(right_key_data[key_columns[0]])
        for i in range(n_left):
            for j in range(n_right):
                all_match = all(
                    left_data[k][i] == right_key_data[k][j]
                    for k in key_columns
                )
                if all_match:
                    has_match = has_match.at[i].set(True)
                    break
    
    # Build result with only matching rows
    match_indices = jnp.where(has_match)[0]
    result = {}
    
    # Copy left columns for matching rows
    for col, arr in left_data.items():
        result[col] = arr[match_indices]
    
    # Add right value columns for matching rows
    for val_col, val_array in right_value_data.items():
        matched_vals = jnp.zeros(len(match_indices), dtype=val_array.dtype)
        
        # Find value for each matching row
        for idx, left_idx in enumerate(match_indices):
            # Find first match in right table
            if len(key_columns) == 1:
                key = key_columns[0]
                matches = right_key_data[key] == left_data[key][left_idx]
                match_pos = jnp.where(matches)[0]
                if len(match_pos) > 0:
                    matched_vals = matched_vals.at[idx].set(val_array[match_pos[0]])
            else:
                # Multiple keys
                n_right = len(right_key_data[key_columns[0]])
                for j in range(n_right):
                    all_match = all(
                        left_data[k][left_idx] == right_key_data[k][j]
                        for k in key_columns
                    )
                    if all_match:
                        matched_vals = matched_vals.at[idx].set(val_array[j])
                        break
        
        result[val_col] = matched_vals
    
    return result