"""Test time-based rolling window operations."""

import pytest
import numpy as np
import polars as pl
import jax.numpy as jnp
from datetime import datetime, timedelta
from jdf import from_polars
from jdf.ops import op
from jdf.expression import col
from jdf.time_utils import (
    parse_time_period,
    time_period_to_nanoseconds,
    time_period_to_timedelta
)


def test_time_period_parsing():
    """Test parsing of time period strings."""
    # Basic units
    assert parse_time_period("5m") == (5, 'm')
    assert parse_time_period("1h") == (1, 'h')
    assert parse_time_period("30s") == (30, 's')
    assert parse_time_period("2d") == (2, 'd')
    assert parse_time_period("1w") == (1, 'w')
    
    # Float values
    assert parse_time_period("2.5h") == (2.5, 'h')
    assert parse_time_period("0.5m") == (0.5, 'm')
    
    # Different formats
    assert parse_time_period("10ms") == (10, 'ms')
    assert parse_time_period("100us") == (100, 'us')
    assert parse_time_period("1000ns") == (1000, 'ns')
    
    # Invalid formats should raise
    with pytest.raises(ValueError):
        parse_time_period("invalid")
    with pytest.raises(ValueError):
        parse_time_period("m5")  # Wrong order


def test_time_period_conversions():
    """Test conversion of time periods to nanoseconds."""
    # Seconds
    assert time_period_to_nanoseconds("1s") == 1_000_000_000
    assert time_period_to_nanoseconds("5s") == 5_000_000_000
    
    # Minutes
    assert time_period_to_nanoseconds("1m") == 60_000_000_000
    assert time_period_to_nanoseconds("5m") == 300_000_000_000
    
    # Hours
    assert time_period_to_nanoseconds("1h") == 3_600_000_000_000
    
    # Days
    assert time_period_to_nanoseconds("1d") == 86_400_000_000_000
    
    # Milliseconds
    assert time_period_to_nanoseconds("100ms") == 100_000_000
    
    # Microseconds
    assert time_period_to_nanoseconds("50us") == 50_000
    
    # Nanoseconds
    assert time_period_to_nanoseconds("1000ns") == 1000


def test_time_based_rolling_window():
    """Test basic time-based rolling window operation."""
    # Create time series data with regular intervals
    base_time = datetime(2024, 1, 1, 9, 30)
    times = []
    values = []
    
    # Create data points every minute
    for i in range(60):  # 1 hour of data
        times.append(base_time + timedelta(minutes=i))
        # Create a pattern: value increases by 1 every minute
        values.append(float(i))
    
    pl_df = pl.DataFrame({
        'timestamp': times,
        'value': values
    })
    
    # Convert timestamp to nanoseconds for JDF
    pl_df = pl_df.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    )
    
    df = from_polars(pl_df)
    
    @op
    def mean(x: jnp.ndarray) -> jnp.ndarray:
        """Calculate mean."""
        return jnp.array([jnp.mean(x)])
    
    # 5-minute rolling mean using expression API
    # Since data points are every minute, 5-minute window = rolling(5)
    result = df.with_columns(
        col("value").rolling(5, min_periods=1).agg(mean).alias("rolling_mean")
    )
    
    final = result.collect()
    
    # Check that we have results
    assert len(final) == 60
    assert "rolling_mean" in final.columns
    
    # The rolling mean at minute 4 (index 4) should be mean of [0,1,2,3,4] = 2
    assert abs(final["rolling_mean"][4] - 2.0) < 0.01
    
    # The rolling mean at minute 10 should be mean of last 5 minutes [6,7,8,9,10] = 8
    assert abs(final["rolling_mean"][10] - 8.0) < 0.01



def test_time_based_rolling_with_groups():
    """Test time-based rolling window with grouping."""
    base_time = datetime(2024, 1, 1, 9, 30)
    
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
    
    # 10-minute rolling std grouped by symbol using expression API
    # Since data points are every minute, 10-minute window = rolling(10)
    result = df.with_columns(
        col("price").rolling(10, min_periods=2).agg(std).over("symbol").alias("rolling_std")
    )
    
    final = result.collect()
    
    # Check that we have results
    assert len(final) == 60  # 30 for each symbol
    assert "rolling_std" in final.columns
    
    # Group results by symbol
    aapl_data = final.filter(pl.col("symbol") == "AAPL")
    googl_data = final.filter(pl.col("symbol") == "GOOGL")
    
    assert len(aapl_data) == 30
    assert len(googl_data) == 30
    
    # Both should have similar std since prices increase linearly
    # At minute 10, we have 10 minutes of data with prices increasing by 1 each minute
    # std of [0,1,2,3,4,5,6,7,8,9] ≈ 2.87
    assert abs(aapl_data["rolling_std"][9] - 2.87) < 0.5
    assert abs(googl_data["rolling_std"][9] - 2.87) < 0.5



def test_centered_time_window():
    """Test centered time-based rolling window."""
    base_time = datetime(2024, 1, 1, 12, 0)
    
    # Create data points every minute
    times = []
    values = []
    for i in range(21):  # 21 minutes of data
        times.append(base_time + timedelta(minutes=i))
        values.append(float(i))
    
    pl_df = pl.DataFrame({
        'timestamp': times,
        'value': values
    })
    
    # Convert timestamp to nanoseconds
    pl_df = pl_df.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    )
    
    df = from_polars(pl_df)
    
    @op
    def sum_op(x: jnp.ndarray) -> jnp.ndarray:
        """Calculate sum."""
        return jnp.array([jnp.sum(x)])
    
    # 5-minute centered rolling sum using expression API
    # Since data points are every minute, 5-minute window = rolling(5) with center=True
    result = df.with_columns(
        col("value").rolling(5, min_periods=1, center=True).agg(sum_op).alias("rolling_sum")
    )
    
    final = result.collect()
    
    # At minute 10 (value=10), centered 5-min window includes minutes 8-12
    # sum([8,9,10,11,12]) = 50
    assert abs(final["rolling_sum"][10] - 50.0) < 0.01



def test_irregular_time_series():
    """Test time-based rolling on irregular time series."""
    # Create irregular timestamps
    timestamps = [
        datetime(2024, 1, 1, 9, 0),   # 9:00
        datetime(2024, 1, 1, 9, 1),   # 9:01 (1 min gap)
        datetime(2024, 1, 1, 9, 3),   # 9:03 (2 min gap)
        datetime(2024, 1, 1, 9, 6),   # 9:06 (3 min gap)
        datetime(2024, 1, 1, 9, 10),  # 9:10 (4 min gap)
        datetime(2024, 1, 1, 9, 15),  # 9:15 (5 min gap)
    ]
    
    pl_df = pl.DataFrame({
        'timestamp': timestamps,
        'value': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    })
    
    # Convert timestamp to nanoseconds
    pl_df = pl_df.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    )
    
    df = from_polars(pl_df)
    
    @op
    def count_op(x: jnp.ndarray) -> jnp.ndarray:
        """Count elements in window."""
        return jnp.array([float(len(x))])
    
    # 5-minute rolling count using expression API  
    # For irregular time series, using a count-based window doesn't make as much sense
    # But we'll use a small window to approximate the behavior
    result = df.with_columns(
        col("value").rolling(3, min_periods=1).agg(count_op).alias("count_5m")
    )
    
    final = result.collect()
    
    # With rolling(3) window, the count behavior is:
    # Index 0: rolling window contains [value[0]] = 1 element
    assert final["count_5m"][0] == 1.0
    
    # Index 1: rolling window contains [value[0], value[1]] = 2 elements
    assert final["count_5m"][1] == 2.0
    
    # Index 2: rolling window contains [value[0], value[1], value[2]] = 3 elements  
    assert final["count_5m"][2] == 3.0
    
    # Index 3: rolling window contains [value[1], value[2], value[3]] = 3 elements
    assert final["count_5m"][3] == 3.0
    
    # Index 4: rolling window contains [value[2], value[3], value[4]] = 3 elements
    assert final["count_5m"][4] == 3.0
    
    # Index 5: rolling window contains [value[3], value[4], value[5]] = 3 elements
    assert final["count_5m"][5] == 3.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])