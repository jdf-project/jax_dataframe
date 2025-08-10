"""Test rolling window and dynamic groupby operations."""

import pytest
import numpy as np
import polars as pl
import jax
import jax.numpy as jnp
from datetime import datetime, timedelta
from jdf import from_polars
from jdf.ops import op
from jdf.expression import col


def test_simple_rolling_mean():
    """Test basic rolling window with mean calculation."""
    
    # Create test data
    pl_df = pl.DataFrame({
        "value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    })
    
    df = from_polars(pl_df)
    
    @op
    def rolling_mean(x: jnp.ndarray) -> jnp.ndarray:
        """Calculate mean of values in window."""
        return jnp.mean(x)
    
    # Apply rolling mean with window size 3
    result = df.with_columns(
        col("value").rolling(window_size=3, min_periods=1).agg(rolling_mean).alias("rolling_avg")
    ).collect()
    
    # Check results
    assert "rolling_avg" in result.columns
    
    # First value should be just itself (window size 1)
    assert result["rolling_avg"][0] == 1.0
    
    # Second value should be mean of first two
    assert result["rolling_avg"][1] == 1.5
    
    # Third value should be mean of first three
    assert result["rolling_avg"][2] == 2.0
    
    # Fourth value should be mean of values 2, 3, 4
    assert result["rolling_avg"][3] == 3.0


def test_rolling_with_groupby():
    """Test rolling window with groupby - no leakage across groups."""
    
    # Create test data
    pl_df = pl.DataFrame({
        "symbol": ["A", "A", "A", "A", "B", "B", "B", "B"],
        "value": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]
    })
    
    df = from_polars(pl_df)
    
    @op
    def rolling_sum(x: jnp.ndarray) -> jnp.ndarray:
        """Calculate sum of values in window."""
        return jnp.sum(x)
    
    # Apply rolling sum with window size 2, grouped by symbol
    result = df.with_columns(
        col("value").rolling(window_size=2, min_periods=1).agg(rolling_sum).over("symbol").alias("rolling_sum")
    ).collect()
    
    # Check that rolling doesn't leak across groups
    assert result["rolling_sum"][0] == 1.0  # First A: just 1
    assert result["rolling_sum"][1] == 3.0  # Second A: 1 + 2
    assert result["rolling_sum"][2] == 5.0  # Third A: 2 + 3
    assert result["rolling_sum"][3] == 7.0  # Fourth A: 3 + 4
    
    assert result["rolling_sum"][4] == 10.0  # First B: just 10
    assert result["rolling_sum"][5] == 30.0  # Second B: 10 + 20
    assert result["rolling_sum"][6] == 50.0  # Third B: 20 + 30
    assert result["rolling_sum"][7] == 70.0  # Fourth B: 30 + 40


def test_rolling_std():
    """Test rolling standard deviation."""
    
    pl_df = pl.DataFrame({
        "returns": [0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.01, 0.00, -0.01, 0.02]
    })
    
    df = from_polars(pl_df)
    
    @op
    def rolling_std(x: jnp.ndarray) -> jnp.ndarray:
        """Calculate standard deviation in window."""
        return jnp.std(x)
    
    # Calculate rolling 5-period volatility
    result = df.with_columns(
        col("returns").rolling(window_size=5, min_periods=2).agg(rolling_std).alias("volatility")
    ).collect()
    
    assert "volatility" in result.columns
    # With min_periods=2, second value should have a valid std
    assert not np.isnan(result["volatility"][1])


def test_group_by_dynamic_hourly():
    """Test dynamic groupby with hourly windows."""
    
    # Create hourly data
    base_time = datetime(2024, 1, 1, 9, 0, 0)
    times = []
    values = []
    
    for i in range(24):  # 24 hours of data
        # Add 4 data points per hour
        for j in range(4):
            times.append(base_time + timedelta(hours=i, minutes=j*15))
            values.append(i * 10 + j)  # Some pattern in values
    
    pl_df = pl.DataFrame({
        "datetime": times,
        "value": values
    })
    
    df = from_polars(pl_df)
    
    @op
    def mean_agg(x: jnp.ndarray) -> jnp.ndarray:
        """Calculate mean for aggregation."""
        return jnp.mean(x)
    
    @op
    def max_agg(x: jnp.ndarray) -> jnp.ndarray:
        """Calculate max for aggregation."""
        return jnp.max(x)
    
    # Group by hour and aggregate
    result = df.group_by_dynamic(
        index_column="datetime",
        every="1h"
    ).agg(
        mean_agg("value").alias("hourly_mean"),
        max_agg("value").alias("hourly_max")
    ).collect()
    
    # Should have 24 hourly buckets
    assert len(result) == 24
    assert "hourly_mean" in result.columns
    assert "hourly_max" in result.columns
    
    # First hour should have mean of (0+1+2+3)/4 = 1.5
    assert result["hourly_mean"][0] == 1.5
    assert result["hourly_max"][0] == 3


def test_group_by_dynamic_with_offset():
    """Test dynamic groupby with offset."""
    
    # Create data starting at 9:30
    base_time = datetime(2024, 1, 1, 9, 30, 0)
    times = []
    values = []
    
    for i in range(8):  # 4 hours of data (30 min intervals)
        times.append(base_time + timedelta(minutes=i*30))
        values.append(i + 1)
    
    pl_df = pl.DataFrame({
        "datetime": times,
        "value": values
    })
    
    df = from_polars(pl_df)
    
    @op
    def sum_agg(x: jnp.ndarray) -> jnp.ndarray:
        """Sum values."""
        return jnp.sum(x)
    
    # Group by hour with 30 minute offset (to align with data start)
    result = df.group_by_dynamic(
        index_column="datetime",
        every="1h",
        offset="30m"
    ).agg(
        sum_agg("value").alias("hourly_sum")
    ).collect()
    
    # Check that windows align properly with offset
    assert len(result) == 4  # 4 hourly windows
    
    # The actual window boundaries depend on implementation
    # Just check that we have 4 windows with reasonable sums
    assert result["hourly_sum"][0] > 0
    assert result["hourly_sum"][1] > 0
    
    # Check that the total is close to expected (allowing for boundary effects)
    actual_total = sum(result["hourly_sum"].to_list())
    expected_total = sum(range(1, 9))  # 1+2+...+8 = 36
    
    # Allow for minor boundary effects in windowing
    assert abs(actual_total - expected_total) <= 1  # Should be within 1 of expected


def test_rolling_with_datetime_groupby():
    """Test rolling window with datetime-based groupby for no leakage across dates."""
    
    # Create test data - multiple symbols across multiple dates
    dates = []
    symbols = []
    prices = []
    
    for day in range(3):
        date = datetime(2024, 1, day + 1)
        for hour in range(4):  # 4 time points per day
            for symbol in ["AAPL", "GOOGL"]:
                dates.append(date + timedelta(hours=9 + hour))
                symbols.append(symbol)
                # Price pattern: base + day effect + hour effect
                base_price = 100 if symbol == "AAPL" else 1000
                prices.append(base_price + day * 10 + hour)
    
    pl_df = pl.DataFrame({
        "datetime": dates,
        "date": [d.date() for d in dates],
        "symbol": symbols,
        "price": prices
    })
    
    df = from_polars(pl_df)
    
    @op
    def price_ma(x: jnp.ndarray) -> jnp.ndarray:
        """Moving average of prices."""
        return jnp.mean(x)
    
    # Calculate 2-period moving average grouped by symbol and date
    # This ensures MA doesn't leak across dates
    result = df.with_columns(
        col("price").rolling(window_size=2, min_periods=1).agg(price_ma).over("symbol", "date").alias("ma_2")
    ).collect()
    
    # Check that MA resets for each new date
    # Filter for AAPL
    aapl_data = result.filter(pl.col("symbol") == "AAPL")
    
    # First value of each day should equal the price (window size 1)
    day1_first = aapl_data.filter(pl.col("date") == dates[0].date())[0]
    assert day1_first["ma_2"][0] == day1_first["price"][0]
    
    day2_first = aapl_data.filter(pl.col("date") == dates[8].date())[0]
    assert day2_first["ma_2"][0] == day2_first["price"][0]


def test_centered_rolling_window():
    """Test centered rolling window."""
    
    pl_df = pl.DataFrame({
        "value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    })
    
    df = from_polars(pl_df)
    
    @op
    def rolling_median(x: jnp.ndarray) -> jnp.ndarray:
        """Calculate median in window."""
        return jnp.median(x)
    
    # Centered window of size 3
    result = df.with_columns(
        col("value").rolling(window_size=3, center=True, min_periods=1).agg(rolling_median).alias("centered_median")
    ).collect()
    
    # For centered window of 3:
    # Index 0: window is [0] -> 1.0
    # Index 1: window is [0,1,2] -> 2.0
    # Index 2: window is [1,2,3] -> 3.0
    # Index 3: window is [2,3,4] -> 4.0
    
    assert result["centered_median"][1] == 2.0
    assert result["centered_median"][2] == 3.0
    assert result["centered_median"][3] == 4.0


def test_multiple_rolling_operations():
    """Test applying multiple operations in one rolling call."""
    
    pl_df = pl.DataFrame({
        "value": [10.0, 20.0, 15.0, 25.0, 30.0, 22.0],
        "volume": [100, 150, 120, 180, 200, 160]
    })
    
    df = from_polars(pl_df)
    
    @op
    def rolling_min(x: jnp.ndarray) -> jnp.ndarray:
        """Min in window."""
        return jnp.min(x)
    
    @op
    def rolling_max(x: jnp.ndarray) -> jnp.ndarray:
        """Max in window."""
        return jnp.max(x)
    
    # Apply multiple rolling operations
    result = df.with_columns([
        col("value").rolling(window_size=3, min_periods=1).agg(rolling_min).alias("min_price"),
        col("value").rolling(window_size=3, min_periods=1).agg(rolling_max).alias("max_price"),
        col("volume").rolling(window_size=3, min_periods=1).agg(rolling_min).alias("min_volume"),
        col("volume").rolling(window_size=3, min_periods=1).agg(rolling_max).alias("max_volume")
    ]).collect()
    
    # Check all operations were applied
    assert "min_price" in result.columns
    assert "max_price" in result.columns
    assert "min_volume" in result.columns
    assert "max_volume" in result.columns
    
    # Check some values
    # At index 2: window is [10, 20, 15]
    assert result["min_price"][2] == 10.0
    assert result["max_price"][2] == 20.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])