"""Tests for cumulative operations."""

import pytest
import polars as pl
import jax.numpy as jnp
import numpy as np
from jdf import DataFrame
from jdf.ops import op
from jdf.expression import col


def test_cumulative_sum():
    """Test basic cumulative sum operation."""
    # Create test data
    data = pl.DataFrame({
        "value": [1, 2, 3, 4, 5],
        "group": ["A", "A", "B", "B", "B"]
    })
    
    df = DataFrame(data=data)
    
    @op
    def cumsum(x: jnp.ndarray) -> jnp.ndarray:
        """Cumulative sum."""
        return jnp.sum(x)
    
    # Apply cumulative sum
    result = df.with_columns(
        col("value").cum().agg(cumsum).alias("cumulative_sum")
    ).collect()
    
    # Check results - cumulative sum should be [1, 3, 6, 10, 15]
    assert "cumulative_sum" in result.columns
    expected = [1, 3, 6, 10, 15]
    np.testing.assert_array_equal(result["cumulative_sum"], expected)


def test_grouped_cumulative():
    """Test cumulative operations within groups."""
    # Create test data
    data = pl.DataFrame({
        "value": [1, 2, 3, 4, 5, 6],
        "group": ["A", "A", "A", "B", "B", "B"]
    })
    
    df = DataFrame(data=data)
    
    @op
    def cumsum(x: jnp.ndarray) -> jnp.ndarray:
        """Cumulative sum."""
        return jnp.sum(x)
    
    # Apply grouped cumulative sum
    result = df.with_columns(
        col("value").cum().agg(cumsum).over("group").alias("group_cumsum")
    ).collect()
    
    # Check results
    # Group A: [1, 3, 6]
    # Group B: [4, 9, 15]
    assert "group_cumsum" in result.columns
    expected = [1, 3, 6, 4, 9, 15]
    np.testing.assert_array_equal(result["group_cumsum"], expected)


def test_groupby_cumulative():
    """Test cumulative via groupby interface."""
    # Create test data
    data = pl.DataFrame({
        "value": [10, 20, 30, 40, 50, 60],
        "group": ["X", "X", "Y", "Y", "Z", "Z"]
    })
    
    df = DataFrame(data=data)
    
    @op
    def cummax(x: jnp.ndarray) -> jnp.ndarray:
        """Cumulative maximum."""
        return jnp.max(x)
    
    # Apply cumulative via groupby
    result = df.groupby("group").cumulative().map(
        cummax("value").alias("running_max")
    ).collect()
    
    # Check results
    # Group X: [10, 20]
    # Group Y: [30, 40]  
    # Group Z: [50, 60]
    assert "running_max" in result.columns
    expected = [10, 20, 30, 40, 50, 60]
    np.testing.assert_array_equal(result["running_max"], expected)


def test_cumulative_product():
    """Test cumulative product operation."""
    # Create test data
    data = pl.DataFrame({
        "value": [2, 3, 4, 5],
        "category": ["A", "A", "B", "B"]
    })
    
    df = DataFrame(data=data)
    
    @op
    def cumprod(x: jnp.ndarray) -> jnp.ndarray:
        """Cumulative product."""
        return jnp.prod(x)
    
    # Apply cumulative product
    result = df.with_columns(
        col("value").cum().agg(cumprod).alias("cumulative_prod")
    ).collect()
    
    # Check results - cumulative product should be [2, 6, 24, 120]
    assert "cumulative_prod" in result.columns
    expected = [2, 6, 24, 120]
    np.testing.assert_array_equal(result["cumulative_prod"], expected)


def test_multiple_cumulative_operations():
    """Test multiple cumulative operations in one call."""
    # Create test data
    data = pl.DataFrame({
        "value1": [1, 2, 3, 4, 5],
        "value2": [10, 20, 30, 40, 50]
    })
    
    df = DataFrame(data=data)
    
    @op
    def cumsum(x: jnp.ndarray) -> jnp.ndarray:
        """Cumulative sum."""
        return jnp.sum(x)
    
    @op
    def cummax(x: jnp.ndarray) -> jnp.ndarray:
        """Cumulative maximum."""
        return jnp.max(x)
    
    # Apply multiple cumulative operations
    result = df.with_columns([
        col("value1").cum().agg(cumsum).alias("cumsum1"),
        col("value2").cum().agg(cummax).alias("cummax2")
    ]).collect()
    
    # Check results
    assert "cumsum1" in result.columns
    assert "cummax2" in result.columns
    
    expected_sum = [1, 3, 6, 10, 15]
    expected_max = [10, 20, 30, 40, 50]
    
    np.testing.assert_array_equal(result["cumsum1"], expected_sum)
    np.testing.assert_array_equal(result["cummax2"], expected_max)


def test_cumulative_with_nan():
    """Test cumulative operations with NaN values."""
    # Create test data with NaN
    data = pl.DataFrame({
        "value": [1.0, float('nan'), 3.0, 4.0, 5.0]
    })
    
    df = DataFrame(data=data)
    
    @op
    def cumsum_skipnan(x: jnp.ndarray) -> jnp.ndarray:
        """Cumulative sum skipping NaN."""
        return jnp.nansum(x)
    
    # Apply cumulative sum skipping NaN
    result = df.with_columns(
        col("value").cum().agg(cumsum_skipnan).alias("cumsum_no_nan")
    ).collect()
    
    # Check results - should skip NaN: [1, 1, 4, 8, 13]
    assert "cumsum_no_nan" in result.columns
    expected = [1, 1, 4, 8, 13]
    np.testing.assert_array_equal(result["cumsum_no_nan"], expected)


def test_cumulative_mean():
    """Test cumulative mean (running average)."""
    # Create test data
    data = pl.DataFrame({
        "value": [10, 20, 30, 40, 50]
    })
    
    df = DataFrame(data=data)
    
    @op
    def cummean(x: jnp.ndarray) -> jnp.ndarray:
        """Cumulative mean."""
        return jnp.mean(x)
    
    # Apply cumulative mean
    result = df.with_columns(
        col("value").cum().agg(cummean).alias("running_avg")
    ).collect()
    
    # Check results - cumulative mean should be [10, 15, 20, 25, 30]
    assert "running_avg" in result.columns
    expected = [10, 15, 20, 25, 30]
    np.testing.assert_array_equal(result["running_avg"], expected)


def test_cumulative_custom_function():
    """Test cumulative with custom function."""
    # Create test data
    data = pl.DataFrame({
        "value": [1, 2, 3, 4, 5]
    })
    
    df = DataFrame(data=data)
    
    @op
    def cumulative_zscore(x: jnp.ndarray) -> jnp.ndarray:
        """Compute z-score using all values up to current point."""
        if len(x) == 1:
            return jnp.array(0.0)
        mean = jnp.mean(x)
        std = jnp.std(x)
        if std == 0:
            return jnp.array(0.0)
        # Return z-score of last value relative to all previous
        return (x[-1] - mean) / std
    
    # Apply custom cumulative function
    result = df.with_columns(
        col("value").cum().agg(cumulative_zscore).alias("cumulative_z")
    ).collect()
    
    # Check that it produces results
    assert "cumulative_z" in result.columns
    assert len(result["cumulative_z"]) == 5