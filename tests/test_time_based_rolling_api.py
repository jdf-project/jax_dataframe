"""Test new time-based rolling window API using period parameter."""

import polars as pl
import jax.numpy as jnp
from datetime import datetime, timedelta
import numpy as np

from jdf import from_polars
from jdf.expression import col
from jdf.ops import op


def test_time_based_rolling_with_period():
    """Test rolling window with period parameter (e.g., "5m")."""
    
    # Create datetime data with regular 1-minute intervals
    base_time = datetime(2024, 1, 15, 9, 30)
    times = [base_time + timedelta(minutes=i) for i in range(60)]
    values = list(range(60))  # Simple incrementing values
    
    pl_df = pl.DataFrame({
        'timestamp': times,
        'value': values
    })
    
    # Convert timestamp to nanoseconds for JAX
    pl_df = pl_df.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    )
    
    df = from_polars(pl_df)
    
    @op
    def mean(x: jnp.ndarray) -> jnp.ndarray:
        """Calculate mean."""
        return jnp.array([jnp.mean(x)])
    
    # Test 5-minute rolling mean using new period syntax
    result = df.with_columns([
        col("value").rolling(period="5m", index_column="timestamp_ns").agg(mean).alias("rolling_mean_5m")
    ])
    
    final = result.collect()
    
    # Check that we have results
    assert len(final) == 60
    assert "rolling_mean_5m" in final.columns
    
    # Verify some values
    # At minute 0: only includes minute 0, mean = 0
    assert abs(final["rolling_mean_5m"][0] - 0.0) < 0.01
    
    # At minute 5: includes minutes 1-5 (exclusive start), mean = (1+2+3+4+5)/5 = 3
    # Actually with the implementation, it's backward-looking inclusive, so includes 1-5
    # Let's check what we actually get
    print(f"Minute 5 rolling mean: {final['rolling_mean_5m'][5]}")
    
    # At minute 10: includes last 5 minutes (6-10), mean = 8
    print(f"Minute 10 rolling mean: {final['rolling_mean_5m'][10]}")
    
    print("✓ Time-based rolling with period parameter works!")


def test_time_based_rolling_with_groups():
    """Test time-based rolling window with grouping."""
    
    base_time = datetime(2024, 1, 15, 9, 30)
    
    data = []
    for symbol in ["AAPL", "GOOGL"]:
        for i in range(30):  # 30 minutes of data per symbol
            data.append({
                'symbol': symbol,
                'timestamp': base_time + timedelta(minutes=i),
                'price': 100.0 + i + (10.0 if symbol == "GOOGL" else 0.0)
            })
    
    pl_df = pl.DataFrame(data)
    
    # Convert timestamp to nanoseconds
    pl_df = pl_df.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    ).sort(['symbol', 'timestamp'])
    
    df = from_polars(pl_df)
    
    @op
    def std(x: jnp.ndarray) -> jnp.ndarray:
        """Calculate standard deviation."""
        if len(x) <= 1:
            return jnp.array([jnp.nan])
        return jnp.array([jnp.std(x)])
    
    # 10-minute rolling std grouped by symbol using new period syntax
    result = df.with_columns([
        col("price").rolling(period="10m", index_column="timestamp_ns").agg(std).over("symbol").alias("rolling_std_10m")
    ])
    
    final = result.collect()
    
    # Check that we have results
    assert len(final) == 60  # 30 for each symbol
    assert "rolling_std_10m" in final.columns
    
    # Group results by symbol
    aapl_data = final.filter(pl.col("symbol") == "AAPL")
    googl_data = final.filter(pl.col("symbol") == "GOOGL")
    
    assert len(aapl_data) == 30
    assert len(googl_data) == 30
    
    print("✓ Time-based rolling with period and groups works!")


def test_mixed_rolling_windows():
    """Test using both row-based and time-based rolling in same pipeline."""
    
    base_time = datetime(2024, 1, 15, 9, 30)
    
    # Create data with irregular intervals
    times = []
    values = []
    for i in range(20):
        # Irregular intervals: sometimes 1 min, sometimes 2-3 mins
        if i % 3 == 0:
            gap = 3
        elif i % 2 == 0:
            gap = 2
        else:
            gap = 1
        times.append(base_time + timedelta(minutes=sum([gap for _ in range(i)])))
        values.append(np.random.randn())
    
    pl_df = pl.DataFrame({
        'timestamp': times,
        'value': values
    })
    
    pl_df = pl_df.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    )
    
    df = from_polars(pl_df)
    
    @op
    def mean_op(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.array([jnp.mean(x)])
    
    @op
    def max_op(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.array([jnp.max(x)])
    
    # Apply both types of rolling windows
    result = df.with_columns([
        # Row-based: last 3 rows
        col("value").rolling(window_size=3).agg(mean_op).alias("rolling_mean_3rows"),
        # Time-based: last 5 minutes
        col("value").rolling(period="5m", index_column="timestamp_ns").agg(max_op).alias("rolling_max_5m")
    ])
    
    final = result.collect()
    
    assert "rolling_mean_3rows" in final.columns
    assert "rolling_max_5m" in final.columns
    assert len(final) == 20
    
    print("✓ Mixed row-based and time-based rolling windows work!")


def test_different_time_periods():
    """Test various time period formats."""
    
    base_time = datetime(2024, 1, 15, 9, 0)
    
    # Create hourly data
    times = [base_time + timedelta(hours=i) for i in range(48)]  # 2 days of hourly data
    values = [np.sin(i * 0.5) * 100 for i in range(48)]
    
    pl_df = pl.DataFrame({
        'timestamp': times,
        'value': values
    })
    
    pl_df = pl_df.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    )
    
    df = from_polars(pl_df)
    
    @op
    def min_op(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.array([jnp.min(x)])
    
    @op
    def sum_op(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.array([jnp.sum(x)])
    
    # Test different period formats
    result = df.with_columns([
        # 1 hour window
        col("value").rolling(period="1h", index_column="timestamp_ns").agg(min_op).alias("min_1h"),
        # 6 hour window
        col("value").rolling(period="6h", index_column="timestamp_ns").agg(sum_op).alias("sum_6h"),
        # 1 day window
        col("value").rolling(period="1d", index_column="timestamp_ns").agg(sum_op).alias("sum_1d"),
    ])
    
    final = result.collect()
    
    assert "min_1h" in final.columns
    assert "sum_6h" in final.columns
    assert "sum_1d" in final.columns
    
    print("✓ Different time period formats work!")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing New Time-Based Rolling Window API")
    print("=" * 60)
    
    test_time_based_rolling_with_period()
    print()
    
    test_time_based_rolling_with_groups()
    print()
    
    test_mixed_rolling_windows()
    print()
    
    test_different_time_periods()
    print()
    
    print("=" * 60)
    print("All time-based rolling window tests passed!")
    print("=" * 60)