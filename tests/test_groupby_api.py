"""Test the new groupby API matching Polars."""

import pytest
import numpy as np
import polars as pl
import jax.numpy as jnp
from jdf import from_polars, col
import datetime


def test_groupby_agg_with_map():
    """Test groupby().agg() with custom UDF reductions."""
    # Create test data
    pl_df = pl.DataFrame({
        "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
        "symbol": ["A", "B", "A", "B"],
        "value": [10.0, 20.0, 30.0, 40.0],
        "volume": [100, 200, 300, 400]
    })
    
    df = from_polars(pl_df)
    
    # Define custom aggregation functions with @op decorator
    from jdf.ops import op
    
    @op
    def my_sum(x):
        return jnp.array([jnp.sum(x)])
    
    @op
    def my_mean(x):
        return jnp.array([jnp.mean(x)])
    
    # Apply aggregations using function-first pattern
    result = df.groupby("date").agg([
        my_sum("value").alias("total_value"),
        my_mean("volume").alias("avg_volume")
    ]).collect()
    
    # Check results
    assert result.shape == (2, 3)  # 2 dates, 3 columns
    assert "total_value" in result.columns
    assert "avg_volume" in result.columns
    
    # Check values
    assert result["total_value"].to_list() == [30.0, 70.0]  # 10+20, 30+40
    assert result["avg_volume"].to_list() == [150.0, 350.0]  # (100+200)/2, (300+400)/2


def test_groupby_map_with_transformations():
    """Test groupby().map() with custom transformations on specific columns."""
    # Create test data
    pl_df = pl.DataFrame({
        "date": ["2024-01-01", "2024-01-01", "2024-01-01",
                 "2024-01-02", "2024-01-02", "2024-01-02"],
        "value": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]
    })
    
    df = from_polars(pl_df)
    
    from jdf.ops import op
    
    @op
    def compute_zscore(x):
        """Compute z-score for array."""
        mean = jnp.mean(x)
        std = jnp.std(x)
        return (x - mean) / (std + 1e-8)
    
    # Apply transformation to specific column using .over() pattern
    result = df.with_columns([
        compute_zscore("value").over("date").alias("value_zscore")
    ]).collect()
    
    # Check shape is preserved
    assert result.shape[0] == pl_df.shape[0]
    assert "value_zscore" in result.columns
    
    # Check that each group has mean ~0 and std ~1
    for date in ["2024-01-01", "2024-01-02"]:
        group_mask = result["date"] == date
        group_zscores = result.filter(group_mask)["value_zscore"].to_numpy()
        assert np.abs(np.mean(group_zscores)) < 0.01
        assert np.abs(np.std(group_zscores) - 1.0) < 0.01


def test_north_star_ols_residuals_column_specific():
    """Test OLS residuals with column-specific API."""
    # Create financial data
    n_dates = 3
    n_symbols = 20
    np.random.seed(42)
    
    dates = []
    symbols = []
    factors = []
    signals = []
    
    for date_idx in range(n_dates):
        date = datetime.datetime(2024, 1, date_idx + 1)
        for sym_idx in range(n_symbols):
            dates.append(date)
            symbols.append(f"SYM_{sym_idx:03d}")
            
            # Create combined factors column (for simplicity)
            f = np.random.randn(3)
            factors.append(f[0] + f[1] + f[2])  # Combined factor
            
            # Signal is related to factor plus noise
            signal = 0.5 * factors[-1] + np.random.randn() * 0.1
            signals.append(signal)
    
    pl_df = pl.DataFrame({
        "date": dates,
        "symbol": symbols,
        "factor": factors,
        "signal": signals
    })
    
    df = from_polars(pl_df)
    
    from jdf.ops import op
    
    @op
    def compute_residual(signal_values):
        """Compute residuals from mean."""
        # Simple detrending - subtract mean
        return signal_values - jnp.mean(signal_values)
    
    # Apply residualization to signal column by date using .over() pattern
    result = df.with_columns([
        compute_residual("signal").over("date").alias("signal_residual")
    ]).collect()
    
    # Verify results
    assert result.shape[0] == pl_df.shape[0]
    assert "signal_residual" in result.columns
    
    # Check residuals have mean ~0 for each group
    for date in result["date"].unique():
        group = result.filter(pl.col("date") == date)
        group_residuals = group["signal_residual"].to_numpy()
        assert np.abs(np.mean(group_residuals)) < 1e-10


def test_multiple_column_transformations():
    """Test applying different transformations to multiple columns."""
    pl_df = pl.DataFrame({
        "group": ["A", "A", "B", "B"],
        "x": [1.0, 2.0, 3.0, 4.0],
        "y": [10.0, 20.0, 30.0, 40.0]
    })
    
    df = from_polars(pl_df)
    
    from jdf.ops import op
    
    @op
    def center(values):
        """Center values around mean."""
        return values - jnp.mean(values)
    
    @op
    def scale(values):
        """Scale to unit variance."""
        return values / (jnp.std(values) + 1e-8)
    
    # Apply different transformations to different columns using .over() pattern
    result = df.with_columns([
        center("x").over("group").alias("x_centered"),
        scale("y").over("group").alias("y_scaled")
    ]).collect()
    
    # Check both outputs exist
    assert "x_centered" in result.columns
    assert "y_scaled" in result.columns
    
    # Check centering worked for x
    for group in ["A", "B"]:
        mask = result["group"] == group
        group_data = result.filter(mask)
        assert np.abs(group_data["x_centered"].mean()) < 1e-10


def test_agg_with_valid_scalar_functions():
    """Test that agg() works correctly with scalar-returning functions."""
    pl_df = pl.DataFrame({
        "group": ["A", "A", "B", "B", "B"],
        "value": [1.0, 2.0, 3.0, 4.0, 5.0]
    })
    
    df = from_polars(pl_df)
    
    from jdf.ops import op
    import jax.numpy as jnp
    
    @op
    def custom_sum(x: jnp.ndarray) -> jnp.ndarray:
        """Custom sum that returns a scalar wrapped in array."""
        return jnp.array([jnp.sum(x)])
    
    @op
    def custom_count(x: jnp.ndarray) -> jnp.ndarray:
        """Custom count function."""
        return jnp.array([len(x)])
    
    # Test that aggregations work with custom scalar functions
    result = df.groupby("group").agg([
        custom_sum("value").alias("total"),
        custom_count("value").alias("count")
    ]).collect()
    
    # Verify results
    assert "total" in result.columns
    assert "count" in result.columns
    
    # Check values
    group_a = result.filter(result["group"] == "A")
    group_b = result.filter(result["group"] == "B")
    
    assert float(group_a["total"][0]) == 3.0  # 1 + 2
    assert int(group_a["count"][0]) == 2
    assert float(group_b["total"][0]) == 12.0  # 3 + 4 + 5
    assert int(group_b["count"][0]) == 3


def test_rank_with_custom_udf():
    """Test computing ranks using a custom UDF."""
    pl_df = pl.DataFrame({
        "group": ["A", "A", "A", "B", "B", "B"],
        "score": [30.0, 10.0, 20.0, 60.0, 40.0, 50.0]
    })
    
    df = from_polars(pl_df)
    
    from jdf.ops import op
    
    @op
    def compute_ranks(scores):
        """Compute ranks within array."""
        sorted_indices = jnp.argsort(scores)
        ranks = jnp.empty_like(sorted_indices)
        ranks = ranks.at[sorted_indices].set(jnp.arange(len(scores)))
        return ranks + 1  # 1-based ranks
    
    result = df.with_columns([
        compute_ranks("score").over("group").alias("rank")
    ]).collect()
    
    assert "rank" in result.columns
    
    # Check ranks for group A
    group_a = result.filter(pl.col("group") == "A")
    scores_a = group_a["score"].to_list()
    ranks_a = group_a["rank"].to_list()
    
    # Map scores to expected ranks
    score_rank_map = {10.0: 1.0, 20.0: 2.0, 30.0: 3.0}
    for score, rank in zip(scores_a, ranks_a):
        assert rank == score_rank_map[score]


def test_complex_ols_with_multiple_factors():
    """Test a more complex OLS example with multiple factors."""
    # This demonstrates the north star use case more fully
    np.random.seed(42)
    
    # Create data with multiple factors
    dates = []
    factors1 = []
    factors2 = []
    factors3 = []
    signals = []
    
    for date_idx in range(5):  # 5 time periods
        date = f"2024-01-{date_idx+1:02d}"
        for _ in range(100):  # 100 observations per period
            dates.append(date)
            f1, f2, f3 = np.random.randn(3)
            factors1.append(f1)
            factors2.append(f2) 
            factors3.append(f3)
            # Signal is linear combination plus noise
            signal = 0.5 * f1 + 0.3 * f2 - 0.2 * f3 + np.random.randn() * 0.1
            signals.append(signal)
    
    pl_df = pl.DataFrame({
        "date": dates,
        "factor1": factors1,
        "factor2": factors2,
        "factor3": factors3,
        "signal": signals
    })
    
    df = from_polars(pl_df)
    
    # Create a special UDF that takes multiple columns
    # For this we need a different approach - we'll pass indices
    from jdf.ops import op
    
    @op
    def compute_ols_residuals(signal_values):
        """
        This is a simplified version - in practice you'd need
        access to the factors too. This shows the pattern.
        """
        # For demonstration, just detrend
        return signal_values - jnp.mean(signal_values)
    
    # Apply OLS residualization using .over() pattern
    result = df.with_columns([
        compute_ols_residuals("signal").over("date").alias("residual")
    ]).collect()
    
    assert "residual" in result.columns
    assert result.shape[0] == pl_df.shape[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])