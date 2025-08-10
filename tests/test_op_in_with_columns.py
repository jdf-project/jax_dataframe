#!/usr/bin/env python3
"""Test @op decorated functions working with with_columns."""

import numpy as np
import polars as pl
import jax.numpy as jnp
from jdf import from_polars
from jdf.ops import op
from jdf.expression import col
import pytest


def test_rank_entire_column():
    """Test ranking an entire column without groupby."""
    # Create sample data
    data = pl.DataFrame({
        'symbol': ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'META'],
        'value': [150.0, 200.0, 175.0, 125.0, 180.0]
    })
    
    df = from_polars(data)
    
    @op
    def rank(x: jnp.ndarray) -> jnp.ndarray:
        """Rank values from 1 to N."""
        return jnp.argsort(jnp.argsort(x)) + 1
    
    # Apply ranking to entire column using with_columns
    result = df.with_columns(
        rank("value").alias("value_rank")
    ).collect()
    
    # Expected ranks: values [150, 200, 175, 125, 180]
    # Sorted: [125, 150, 175, 180, 200] -> positions [4, 1, 3, 5, 2]
    # So ranks are: [2, 5, 3, 1, 4]
    expected_ranks = [2, 5, 3, 1, 4]
    assert result["value_rank"].to_list() == expected_ranks
    assert len(result) == 5
    assert "value" in result.columns
    assert "value_rank" in result.columns


def test_zscore_entire_column():
    """Test z-score normalization of entire column."""
    data = pl.DataFrame({
        'x': [1.0, 2.0, 3.0, 4.0, 5.0]
    })
    
    df = from_polars(data)
    
    @op
    def zscore(x: jnp.ndarray) -> jnp.ndarray:
        """Compute z-scores."""
        return (x - jnp.mean(x)) / jnp.std(x)
    
    result = df.with_columns(
        zscore("x").alias("x_zscore")
    ).collect()
    
    # Mean should be ~0, std should be ~1
    z_values = result["x_zscore"].to_numpy()
    assert np.abs(np.mean(z_values)) < 1e-10
    assert np.abs(np.std(z_values) - 1.0) < 1e-10


def test_uniform_distribution_transform():
    """Test transforming to uniform distribution [-1, 1]."""
    data = pl.DataFrame({
        'feature': [10.0, 30.0, 20.0, 50.0, 40.0]
    })
    
    df = from_polars(data)
    
    @op
    def to_uniform(x: jnp.ndarray) -> jnp.ndarray:
        """Transform to uniform distribution [-1, 1]."""
        ranks = jnp.argsort(jnp.argsort(x)) + 1
        n = len(ranks)
        return 2 * ((ranks - 1) / (n - 1)) - 1
    
    result = df.with_columns(
        to_uniform("feature").alias("uniform")
    ).collect()
    
    uniform_values = result["uniform"].to_list()
    # Sorted values should be [-1, -0.5, 0, 0.5, 1]
    assert len(uniform_values) == 5
    assert min(uniform_values) == -1.0
    assert max(uniform_values) == 1.0
    # Check that we have 5 evenly spaced values
    sorted_uniform = sorted(uniform_values)
    expected = [-1.0, -0.5, 0.0, 0.5, 1.0]
    np.testing.assert_array_almost_equal(sorted_uniform, expected)


def test_multiple_ops_in_with_columns():
    """Test multiple @op operations in single with_columns."""
    data = pl.DataFrame({
        'a': [1.0, 2.0, 3.0, 4.0],
        'b': [4.0, 3.0, 2.0, 1.0]
    })
    
    df = from_polars(data)
    
    @op
    def normalize(x: jnp.ndarray) -> jnp.ndarray:
        """Min-max normalization to [0, 1]."""
        min_val = jnp.min(x)
        max_val = jnp.max(x)
        return (x - min_val) / (max_val - min_val)
    
    @op
    def percentile_rank(x: jnp.ndarray) -> jnp.ndarray:
        """Compute percentile ranks."""
        ranks = jnp.argsort(jnp.argsort(x))
        return ranks / (len(x) - 1) * 100
    
    result = df.with_columns([
        normalize("a").alias("a_norm"),
        percentile_rank("b").alias("b_pct")
    ]).collect()
    
    # Check normalization of 'a' [1,2,3,4] -> [0, 0.33, 0.67, 1]
    a_norm = result["a_norm"].to_numpy()
    expected_a = np.array([0, 1/3, 2/3, 1])
    np.testing.assert_array_almost_equal(a_norm, expected_a)
    
    # Check percentile ranks of 'b' [4,3,2,1] -> [100, 66.67, 33.33, 0]
    b_pct = result["b_pct"].to_numpy()
    expected_b = np.array([100, 200/3, 100/3, 0])
    np.testing.assert_array_almost_equal(b_pct, expected_b, decimal=2)


def test_mix_expr_and_op_in_with_columns():
    """Test mixing Expr and @op Operation in with_columns."""
    data = pl.DataFrame({
        'x': [10, 20, 30, 40, 50]
    })
    
    df = from_polars(data)
    
    @op
    def rank(x: jnp.ndarray) -> jnp.ndarray:
        """Rank values."""
        return jnp.argsort(jnp.argsort(x)) + 1
    
    @op
    def center(x: jnp.ndarray) -> jnp.ndarray:
        """Center values around mean."""
        return x - jnp.mean(x)
    
    result = df.with_columns([
        (col("x") * 2).alias("x_doubled"),  # Expr
        rank("x").alias("x_rank"),          # Operation from @op
        center("x").alias("x_centered")     # Another @op operation
    ]).collect()
    
    assert result["x_doubled"].to_list() == [20, 40, 60, 80, 100]
    assert result["x_rank"].to_list() == [1, 2, 3, 4, 5]
    assert result["x_centered"].to_list() == [-20, -10, 0, 10, 20]


def test_winsorize_column():
    """Test winsorizing values in a column."""
    data = pl.DataFrame({
        'values': [1.0, 2.0, 3.0, 100.0, 4.0, 5.0, -50.0]  # Has outliers
    })
    
    df = from_polars(data)
    
    @op
    def winsorize(x: jnp.ndarray) -> jnp.ndarray:
        """Winsorize at 10th and 90th percentiles."""
        p10 = jnp.percentile(x, 10)
        p90 = jnp.percentile(x, 90)
        return jnp.clip(x, p10, p90)
    
    result = df.with_columns(
        winsorize("values").alias("winsorized")
    ).collect()
    
    winsorized = result["winsorized"].to_numpy()
    # Outliers should be clipped
    assert winsorized.max() < 100  # 100 should be clipped
    assert winsorized.min() > -50  # -50 should be clipped


def test_multi_input_op_in_with_columns():
    """Test @op function with multiple inputs in with_columns."""
    data = pl.DataFrame({
        'x': [1.0, 2.0, 3.0, 4.0],
        'y': [2.0, 4.0, 6.0, 8.0],
        'z': [1.0, 1.0, 1.0, 1.0]
    })
    
    df = from_polars(data)
    
    @op
    def weighted_sum(a: jnp.ndarray, b: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
        """Compute weighted sum of two arrays."""
        return (a * w + b * w) / 2
    
    # This applies the operation to entire columns
    result = df.with_columns(
        weighted_sum("x", "y", "z").alias("weighted_avg")
    ).collect()
    
    # With weight=1: (x + y) / 2
    expected = [(1+2)/2, (2+4)/2, (3+6)/2, (4+8)/2]
    assert result["weighted_avg"].to_list() == expected


def test_op_with_list_input():
    """Test @op function with list input for multiple columns."""
    data = pl.DataFrame({
        'factor1': [1.0, 2.0, 3.0],
        'factor2': [0.5, 1.0, 1.5],
        'signal': [10.0, 20.0, 30.0]
    })
    
    df = from_polars(data)
    
    @op
    def residualize(X: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        """Compute residuals from linear regression."""
        XtX = X.T @ X
        Xty = X.T @ y
        beta = jnp.linalg.solve(XtX, Xty)
        return y - X @ beta
    
    # Apply to entire columns
    result = df.with_columns(
        residualize(["factor1", "factor2"], "signal").alias("residual")
    ).collect()
    
    # Should have residuals after regression
    assert "residual" in result.columns
    assert len(result["residual"]) == 3
    # Residuals should not be identical to original signal
    assert not np.allclose(result["residual"].to_numpy(), result["signal"].to_numpy())


def test_chained_with_columns_with_ops():
    """Test chaining multiple with_columns with @op operations."""
    data = pl.DataFrame({
        'x': [5.0, 2.0, 8.0, 1.0, 9.0]
    })
    
    df = from_polars(data)
    
    @op
    def rank(x: jnp.ndarray) -> jnp.ndarray:
        """Rank values."""
        return jnp.argsort(jnp.argsort(x)) + 1
    
    @op
    def normalize(x: jnp.ndarray) -> jnp.ndarray:
        """Normalize to [0, 1]."""
        min_val = jnp.min(x)
        max_val = jnp.max(x) 
        return (x - min_val) / (max_val - min_val)
    
    result = (df
        .with_columns(rank("x").alias("rank"))
        .with_columns(normalize("rank").alias("rank_norm"))
        .collect())
    
    # Check ranks: [1, 2, 5, 8, 9] -> [3, 2, 4, 1, 5]
    assert result["rank"].to_list() == [3, 2, 4, 1, 5]
    
    # Normalized ranks should be in [0, 1]
    rank_norm = result["rank_norm"].to_numpy()
    assert rank_norm.min() == 0.0
    assert rank_norm.max() == 1.0


def test_error_on_invalid_input():
    """Test that invalid inputs raise appropriate errors."""
    data = pl.DataFrame({
        'x': [1, 2, 3]
    })
    
    df = from_polars(data)
    
    @op
    def some_op(x: jnp.ndarray) -> jnp.ndarray:
        return x * 2
    
    # Should handle missing columns gracefully
    with pytest.raises(KeyError):
        df.with_columns(
            some_op("nonexistent").alias("result")
        ).collect()


def test_compare_groupby_vs_with_columns():
    """Compare @op in groupby vs with_columns to show the difference."""
    data = pl.DataFrame({
        'group': ['A', 'A', 'B', 'B'],
        'value': [1.0, 3.0, 2.0, 4.0]
    })
    
    df = from_polars(data)
    
    @op
    def rank(x: jnp.ndarray) -> jnp.ndarray:
        """Rank values."""
        return jnp.argsort(jnp.argsort(x)) + 1
    
    # With .over() - ranks within groups
    grouped_result = df.with_columns([
        rank("value").over("group").alias("rank_grouped")
    ]).collect()
    
    # With with_columns - ranks across entire column
    column_result = df.with_columns(
        rank("value").alias("rank_column")
    ).collect()
    
    # Group A: [1, 3] -> ranks [1, 2]
    # Group B: [2, 4] -> ranks [1, 2]
    assert grouped_result["rank_grouped"].to_list() == [1, 2, 1, 2]
    
    # Entire column: [1, 3, 2, 4] -> ranks [1, 3, 2, 4]
    assert column_result["rank_column"].to_list() == [1, 3, 2, 4]


if __name__ == "__main__":
    # Run tests
    test_rank_entire_column()
    test_zscore_entire_column()
    test_uniform_distribution_transform()
    test_multiple_ops_in_with_columns()
    test_mix_expr_and_op_in_with_columns()
    test_winsorize_column()
    test_multi_input_op_in_with_columns()
    test_op_with_list_input()
    test_chained_with_columns_with_ops()
    test_error_on_invalid_input()
    test_compare_groupby_vs_with_columns()
    
    print("All tests passed!")