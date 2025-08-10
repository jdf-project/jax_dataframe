"""Test rolling correlation between two columns."""

import pytest
import numpy as np
import polars as pl
import jax.numpy as jnp
from jdf import from_polars, col
from jdf.ops import op


@op 
def correlation(xy: jnp.ndarray) -> jnp.ndarray:
    """Compute correlation between two columns.
    
    This demonstrates the power of function-first pattern for multi-column operations.
    When passed as ["x", "y"], the columns are stacked into a matrix.
    Returns a scalar correlation value.
    """
    # Extract the two columns from the stacked matrix
    if xy.ndim != 2 or xy.shape[1] != 2:
        return jnp.array(0.0)
    
    x = xy[:, 0]
    y = xy[:, 1]
    
    # Handle empty arrays
    if len(x) == 0 or len(y) == 0:
        return jnp.array(0.0)
    
    # Standardize both arrays
    x_mean = jnp.mean(x)
    y_mean = jnp.mean(y)
    x_std = jnp.std(x)
    y_std = jnp.std(y)
    
    # Prevent division by zero
    if x_std == 0 or y_std == 0:
        return jnp.array(0.0)
    
    x_normalized = (x - x_mean) / x_std
    y_normalized = (y - y_mean) / y_std
    
    # Compute correlation
    corr = jnp.mean(x_normalized * y_normalized)
    return jnp.array(corr)  # Return as array for consistency


def test_simple_correlation():
    """Test basic correlation computation between two columns."""
    
    # Create perfectly correlated data for validation
    pl_df = pl.DataFrame({
        "symbol": ["A"] * 10 + ["B"] * 10,
        "x": list(range(10)) + list(range(10, 20)),
        "y": [2 * i for i in range(10)] + [2 * i for i in range(10, 20)]  # Perfect linear relationship
    })
    
    df = from_polars(pl_df)
    
    # Compute correlation by symbol
    result = df.groupby("symbol").agg(
        correlation(["x", "y"]).alias("corr")
    ).collect()
    
    # For perfectly correlated data, correlation should be 1.0
    correlations = result["corr"].to_numpy()
    
    # Both groups should have correlation very close to 1.0
    for i, corr_val in enumerate(correlations):
        assert abs(corr_val - 1.0) < 0.01, f"Expected correlation ~1.0 for group {i}, got {corr_val}"


def test_correlation_by_date():
    """Test computing correlation between two columns grouped by date."""
    
    # Create sample data with multiple dates
    np.random.seed(42)
    
    dates = []
    col1_data = []
    col2_data = []
    
    # Generate data for 5 dates
    for date_idx in range(5):
        date = f"2024-01-{date_idx+1:02d}"
        
        # Generate 20 observations per date
        for i in range(20):
            dates.append(date)
            
            # Create correlated data with some noise
            base = np.sin(i * 0.3 + date_idx)
            col1_data.append(base + np.random.randn() * 0.1)
            col2_data.append(base * 0.8 + np.random.randn() * 0.15)  # Correlated but noisy
    
    pl_df = pl.DataFrame({
        "date": dates,
        "col1": col1_data,
        "col2": col2_data
    })
    
    # Convert to JDF
    df = from_polars(pl_df)
    
    # Compute correlation by date using function-first pattern
    result = df.groupby("date").agg(
        correlation(["col1", "col2"]).alias("daily_corr")
    ).collect()
    
    # Verify results
    assert "daily_corr" in result.columns
    assert result.shape[0] == 5  # One correlation per date
    
    # Check that correlations are in valid range [-1, 1]
    correlations = result["daily_corr"].to_numpy()
    assert np.all(correlations >= -1.0)
    assert np.all(correlations <= 1.0)
    
    # Since we created correlated data, average correlation should be positive
    avg_correlation = np.mean(correlations)
    assert avg_correlation > 0.3, f"Expected positive average correlation, got {avg_correlation}"


def test_multi_symbol_correlation():
    """Test correlation computation for multiple symbols."""
    
    # Create more complex data
    np.random.seed(123)
    
    symbols = []
    price1 = []
    price2 = []
    
    for symbol in ["AAPL", "GOOGL", "MSFT"]:
        # 90 observations per symbol (covering 3 days worth)
        for i in range(90):
            symbols.append(symbol)
            
            # Different correlation patterns per symbol
            if symbol == "AAPL":
                # Strong positive correlation
                base = np.sin(i * 0.2)
                price1.append(base + np.random.randn() * 0.05)
                price2.append(base * 0.9 + np.random.randn() * 0.05)
            elif symbol == "GOOGL":
                # Weak correlation
                price1.append(np.random.randn())
                price2.append(np.random.randn())
            else:  # MSFT
                # Negative correlation
                base = np.cos(i * 0.15)
                price1.append(base + np.random.randn() * 0.05)
                price2.append(-base * 0.8 + np.random.randn() * 0.05)
    
    pl_df = pl.DataFrame({
        "symbol": symbols,
        "price1": price1,
        "price2": price2
    })
    
    df = from_polars(pl_df)
    
    # Compute correlation by symbol only (single-column groupby)
    result = df.groupby("symbol").agg(
        correlation(["price1", "price2"]).alias("corr")
    ).collect()
    
    # Should have 3 correlations (one per symbol)
    assert result.shape[0] == 3
    
    # Check AAPL has positive correlation
    aapl_data = result.filter(pl.col("symbol") == "AAPL")
    aapl_corr = aapl_data["corr"].to_numpy()[0]
    assert aapl_corr > 0.8, f"Expected AAPL to have positive correlation, got {aapl_corr}"
    
    # Check MSFT has negative correlation
    msft_data = result.filter(pl.col("symbol") == "MSFT")
    msft_corr = msft_data["corr"].to_numpy()[0]
    assert msft_corr < -0.7, f"Expected MSFT to have negative correlation, got {msft_corr}"


def test_window_correlation():
    """Test correlation as a window function over groups."""
    
    # Create sample data
    pl_df = pl.DataFrame({
        "group": ["A", "A", "A", "B", "B", "B"] * 5,
        "x": list(range(30)),
        "y": [i * 2 + (i % 3) for i in range(30)]
    })
    
    df = from_polars(pl_df)
    
    # Compute correlation as a window function (same value for all rows in group)
    result = df.with_columns(
        correlation(["x", "y"]).over("group").alias("group_corr")
    ).collect()
    
    # Check that all rows in the same group have the same correlation
    for group in ["A", "B"]:
        group_data = result.filter(pl.col("group") == group)
        group_corrs = group_data["group_corr"].to_numpy()
        
        # All values in the group should be the same
        assert np.allclose(group_corrs, group_corrs[0]), \
            f"Group {group} should have constant correlation value"
        
        # Correlation should be high (since y is mostly linear with x)
        assert group_corrs[0] > 0.8, f"Expected high correlation for group {group}, got {group_corrs[0]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])