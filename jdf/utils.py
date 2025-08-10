"""Utility functions for JDF."""

from __future__ import annotations
import jax.numpy as jnp


def unique_rows_with_inverse(arr: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Get unique rows and inverse indices for reconstruction.
    
    This function finds unique combinations across multiple columns and returns
    the inverse mapping needed to reconstruct the original grouping structure.
    
    Args:
        arr: 2D array where each row represents a combination of groupby values
        
    Returns:
        tuple of (unique_rows, inverse_indices) where:
        - unique_rows: Array of unique row combinations
        - inverse_indices: Maps each original row to its unique group index
    """
    if arr.size == 0:
        return jnp.array([]), jnp.array([], dtype=jnp.int32)
    
    n_rows, n_cols = arr.shape
    
    if n_cols == 0:
        return jnp.array([]), jnp.zeros(n_rows, dtype=jnp.int32)
    
    if n_cols == 1:
        # Single column case - use built-in unique
        return jnp.unique(arr[:, 0], return_inverse=True, size=None)
    
    # Multi-column case: hash each row to create unique identifiers
    # Use polynomial rolling hash for better distribution
    hash_base = 31
    row_hashes = jnp.zeros(n_rows, dtype=jnp.int64)
    
    for col_idx in range(n_cols):
        col_data = arr[:, col_idx].astype(jnp.int64)
        row_hashes = row_hashes * hash_base + col_data
    
    # Find unique hashes and their inverse mapping
    unique_hashes, inverse_indices = jnp.unique(
        row_hashes, return_inverse=True, size=None
    )
    
    # Reconstruct unique rows from the original array
    # For each unique hash, find the first occurrence and extract that row
    unique_rows = []
    for hash_val in unique_hashes:
        # Find first occurrence of this hash
        first_occurrence = jnp.where(row_hashes == hash_val, size=1)[0][0]
        unique_rows.append(arr[first_occurrence])
    
    unique_rows_array = jnp.stack(unique_rows, axis=0)
    
    return unique_rows_array, inverse_indices