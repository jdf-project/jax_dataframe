"""Test temporal type support in JDF."""

import pytest
import numpy as np
import polars as pl
import jax.numpy as jnp
from datetime import datetime, date, time
from jdf import from_polars
from jdf.ops import op
from jdf.dtypes import TemporalType, get_datetime_column_type, get_date_column_type


def test_datetime_conversion():
    """Test that datetime columns are properly converted and restored."""
    
    # Create test data with datetime
    pl_df = pl.DataFrame({
        "datetime": [
            datetime(2024, 1, 1, 10, 30, 0),
            datetime(2024, 1, 1, 11, 45, 0),
            datetime(2024, 1, 2, 9, 15, 0),
            datetime(2024, 1, 2, 14, 20, 0),
        ],
        "value": [10.0, 20.0, 30.0, 40.0]
    })
    
    # Convert to JDF
    df = from_polars(pl_df)
    
    # Collect and verify
    result = df.collect()
    
    # Check that datetime column is preserved
    assert "datetime" in result.columns
    assert result["datetime"].dtype == pl.Datetime
    
    # Check values are preserved
    assert result["datetime"][0] == datetime(2024, 1, 1, 10, 30, 0)


def test_date_conversion():
    """Test that date columns are properly converted and restored."""
    
    # Create test data with dates
    pl_df = pl.DataFrame({
        "date": [
            date(2024, 1, 1),
            date(2024, 1, 2),
            date(2024, 1, 3),
            date(2024, 1, 4),
        ],
        "value": [100, 200, 300, 400]
    })
    
    # Convert to JDF
    df = from_polars(pl_df)
    
    # Collect and verify
    result = df.collect()
    
    # Check that date column is preserved
    assert "date" in result.columns
    assert result["date"].dtype == pl.Date
    
    # Check values are preserved
    assert result["date"][0] == date(2024, 1, 1)


def test_groupby_with_datetime():
    """Test groupby operations with datetime columns."""
    
    # Create test data
    pl_df = pl.DataFrame({
        "datetime": [
            datetime(2024, 1, 1, 10, 0, 0),
            datetime(2024, 1, 1, 10, 0, 0),
            datetime(2024, 1, 2, 10, 0, 0),
            datetime(2024, 1, 2, 10, 0, 0),
        ],
        "symbol": ["A", "B", "A", "B"],
        "value": [10.0, 20.0, 30.0, 40.0]
    })
    
    df = from_polars(pl_df)
    
    @op
    def mean_transform(x: jnp.ndarray) -> jnp.ndarray:
        """Subtract mean from values."""
        return x - jnp.mean(x)
    
    # Group by datetime and apply transformation using .over() pattern
    result = df.with_columns([
        mean_transform("value").over("datetime").alias("value_centered")
    ]).collect()
    
    # Check results
    assert "value_centered" in result.columns
    assert result.shape[0] == 4
    
    # Values should be centered around 0 for each date
    for dt in result["datetime"].unique():
        group = result.filter(pl.col("datetime") == dt)
        centered = group["value_centered"].to_numpy()
        assert np.abs(np.mean(centered)) < 1e-10


def test_groupby_with_date():
    """Test groupby operations with date columns."""
    
    # Create test data
    pl_df = pl.DataFrame({
        "date": [
            date(2024, 1, 1),
            date(2024, 1, 1),
            date(2024, 1, 2),
            date(2024, 1, 2),
        ],
        "category": ["X", "Y", "X", "Y"],
        "amount": [1000, 2000, 3000, 4000]
    })
    
    df = from_polars(pl_df)
    
    @op
    def normalize(x: jnp.ndarray) -> jnp.ndarray:
        """Normalize to [0, 1] range."""
        min_val = jnp.min(x)
        max_val = jnp.max(x)
        return (x - min_val) / (max_val - min_val + 1e-8)
    
    # Group by date and normalize using .over() pattern
    result = df.with_columns([
        normalize("amount").over("date").alias("amount_norm")
    ]).collect()
    
    # Check results
    assert "amount_norm" in result.columns
    
    # Each group should have values in [0, 1]
    for d in result["date"].unique():
        group = result.filter(pl.col("date") == d)
        norm_values = group["amount_norm"].to_numpy()
        assert np.min(norm_values) >= -1e-6
        assert np.max(norm_values) <= 1 + 1e-6


def test_mixed_temporal_numeric_groupby():
    """Test groupby with both temporal and numeric columns."""
    
    pl_df = pl.DataFrame({
        "datetime": [
            datetime(2024, 1, 1, 10, 0, 0),
            datetime(2024, 1, 1, 10, 0, 0),
            datetime(2024, 1, 1, 11, 0, 0),
            datetime(2024, 1, 1, 11, 0, 0),
        ],
        "sensor_id": [1, 2, 1, 2],
        "temperature": [20.5, 21.0, 22.3, 23.1],
        "humidity": [45.0, 50.0, 48.0, 52.0]
    })
    
    df = from_polars(pl_df)
    
    @op
    def zscore(x: jnp.ndarray) -> jnp.ndarray:
        """Compute z-scores."""
        return (x - jnp.mean(x)) / (jnp.std(x) + 1e-8)
    
    # Group by datetime and compute z-scores using .over() pattern
    result = df.with_columns([
        zscore("temperature").over("datetime").alias("temp_z"),
        zscore("humidity").over("datetime").alias("humidity_z")
    ]).collect()
    
    # Verify both transformations were applied
    assert "temp_z" in result.columns
    assert "humidity_z" in result.columns
    
    # Z-scores should have mean 0 and std 1 within each group
    for dt in result["datetime"].unique():
        group = result.filter(pl.col("datetime") == dt)
        
        temp_z = group["temp_z"].to_numpy()
        assert np.abs(np.mean(temp_z)) < 0.01
        assert np.abs(np.std(temp_z) - 1.0) < 0.01
        
        humidity_z = group["humidity_z"].to_numpy()
        assert np.abs(np.mean(humidity_z)) < 0.01
        assert np.abs(np.std(humidity_z) - 1.0) < 0.01


def test_time_column_support():
    """Test that time columns work correctly."""
    
    # Create test data with time column
    pl_df = pl.DataFrame({
        "time": [
            time(9, 30, 0),
            time(10, 15, 30),
            time(14, 45, 0),
            time(16, 0, 0),
        ],
        "events": [5, 10, 8, 3]
    })
    
    df = from_polars(pl_df)
    result = df.collect()
    
    # Time column should be preserved
    assert "time" in result.columns
    assert result["time"].dtype == pl.Time
    assert result["time"][0] == time(9, 30, 0)


def test_float64_support():
    """Test that float64 is properly supported with x64 mode."""
    
    # Create data with float64
    pl_df = pl.DataFrame({
        "high_precision": [1.123456789012345, 2.234567890123456, 3.345678901234567],
        "label": ["A", "B", "C"]
    })
    
    df = from_polars(pl_df)
    
    # For now, just verify that float64 values are preserved through conversion
    result = df.select("high_precision").collect()
    
    # Check that high precision values are preserved
    orig_values = pl_df["high_precision"].to_list()
    result_values = result["high_precision"].to_list()
    
    for orig, res in zip(orig_values, result_values):
        # Check that we maintained precision (would be lost with float32)
        assert abs(orig - res) < 1e-12


def test_int64_support():
    """Test that int64 is properly supported."""
    
    # Create data with large integers that require int64
    large_num = 2**40  # Larger than int32 max
    pl_df = pl.DataFrame({
        "large_int": [large_num, large_num + 1, large_num + 2],
        "category": ["X", "Y", "Z"]
    })
    
    df = from_polars(pl_df)
    
    # Verify large integers are preserved through conversion
    result = df.select("large_int").collect()
    
    # Large integers should be preserved
    assert result["large_int"][0] == large_num
    assert result["large_int"][1] == large_num + 1
    assert result["large_int"][2] == large_num + 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])