"""Test streaming operations for all 14 Polars-equivalent functions.

This module tests that all streamable functions:
1. Execute correctly with rolling windows
2. Produce correct results
3. Generate optimized StableHLO
"""

import pytest
import polars as pl
import jax.numpy as jnp
import numpy as np
from datetime import datetime, timedelta

from jdf import from_polars
from jdf.expression import col
from jdf.ops import op
from jdf.incremental_analyzer import RollingIncrementalAnalyzer, IncrementalPattern
from jdf.streaming_compiler import get_streaming_compiler, StreamingPattern


@pytest.fixture
def test_data():
    """Create test data with various edge cases."""
    np.random.seed(42)
    
    # Mix of positive, negative, NaN values
    values = np.random.randn(100) * 10 + 50
    values[10] = np.nan  # Add some NaN values
    values[20] = np.nan
    values[30] = np.nan
    
    data = {
        'timestamp': [datetime(2024, 1, 1) + timedelta(seconds=i) for i in range(100)],
        'value': values,
        'symbol': ['A'] * 50 + ['B'] * 50,
        'category': np.random.choice(['X', 'Y', 'Z'], 100)
    }
    
    pl_df = pl.DataFrame(data)
    pl_df = pl_df.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    )
    
    return from_polars(pl_df)


class TestStreamingOperations:
    """Test all 14 streamable operations."""
    
    def test_sum_operation(self, test_data):
        """Test sum aggregation with rolling window."""
        @op
        def sum_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nansum(x)])
        
        result = test_data.with_columns([
            col("value").rolling(window_size=10).agg(sum_fn).alias("sum_10")
        ])
        
        df = result.collect()
        assert "sum_10" in df.columns
        
        # Verify sum values are reasonable
        sum_values = df["sum_10"].drop_nulls()
        assert len(sum_values) > 0
        assert all(np.isfinite(v) or np.isnan(v) for v in sum_values)
    
    def test_mean_operation(self, test_data):
        """Test mean aggregation with rolling window."""
        @op
        def mean_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanmean(x)])
        
        result = test_data.with_columns([
            col("value").rolling(window_size=10).agg(mean_fn).alias("mean_10")
        ])
        
        df = result.collect()
        assert "mean_10" in df.columns
        
        # Mean should be around 50 (our data center)
        mean_values = df["mean_10"].drop_nulls()
        assert 40 < mean_values.mean() < 60
    
    def test_count_operation(self, test_data):
        """Test counting non-null values."""
        @op
        def count_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.sum(~jnp.isnan(x))])
        
        result = test_data.with_columns([
            col("value").rolling(window_size=10).agg(count_fn).alias("count_10")
        ])
        
        df = result.collect()
        assert "count_10" in df.columns
        
        # Count should be between 0 and 10
        count_values = df["count_10"].drop_nulls()
        assert all(0 <= v <= 10 for v in count_values)
    
    def test_min_max_operations(self, test_data):
        """Test min and max aggregations."""
        @op
        def min_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanmin(x)])
        
        @op
        def max_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanmax(x)])
        
        result = test_data.with_columns([
            col("value").rolling(window_size=10).agg(min_fn).alias("min_10"),
            col("value").rolling(window_size=10).agg(max_fn).alias("max_10")
        ])
        
        df = result.collect()
        assert "min_10" in df.columns
        assert "max_10" in df.columns
        
        # Min should be less than max
        for i in range(len(df)):
            if not np.isnan(df["min_10"][i]) and not np.isnan(df["max_10"][i]):
                assert df["min_10"][i] <= df["max_10"][i]
    
    def test_variance_std_operations(self, test_data):
        """Test variance and standard deviation."""
        @op
        def var_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanvar(x)])
        
        @op
        def std_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanstd(x)])
        
        result = test_data.with_columns([
            col("value").rolling(window_size=10).agg(var_fn).alias("var_10"),
            col("value").rolling(window_size=10).agg(std_fn).alias("std_10")
        ])
        
        df = result.collect()
        assert "var_10" in df.columns
        assert "std_10" in df.columns
        
        # Std should be sqrt of variance
        for i in range(len(df)):
            if not np.isnan(df["var_10"][i]) and not np.isnan(df["std_10"][i]):
                assert abs(df["std_10"][i]**2 - df["var_10"][i]) < 0.01
    
    def test_first_last_operations(self, test_data):
        """Test first and last element access."""
        @op
        def first_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([x[0] if len(x) > 0 else jnp.nan])
        
        @op
        def last_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([x[-1] if len(x) > 0 else jnp.nan])
        
        result = test_data.with_columns([
            col("value").rolling(window_size=10).agg(first_fn).alias("first_10"),
            col("value").rolling(window_size=10).agg(last_fn).alias("last_10")
        ])
        
        df = result.collect()
        assert "first_10" in df.columns
        assert "last_10" in df.columns
    
    def test_null_count_operation(self, test_data):
        """Test counting null/NaN values."""
        @op
        def null_count_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.sum(jnp.isnan(x))])
        
        result = test_data.with_columns([
            col("value").rolling(window_size=10).agg(null_count_fn).alias("null_count_10")
        ])
        
        df = result.collect()
        assert "null_count_10" in df.columns
        
        # Should have some nulls in our data
        null_counts = df["null_count_10"].drop_nulls()
        assert max(null_counts) > 0  # We added NaNs to the data
    
    def test_arg_min_max_operations(self, test_data):
        """Test argmin and argmax operations."""
        @op
        def arg_min_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanargmin(x)])
        
        @op
        def arg_max_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanargmax(x)])
        
        result = test_data.with_columns([
            col("value").rolling(window_size=10).agg(arg_min_fn).alias("arg_min_10"),
            col("value").rolling(window_size=10).agg(arg_max_fn).alias("arg_max_10")
        ])
        
        df = result.collect()
        assert "arg_min_10" in df.columns
        assert "arg_max_10" in df.columns
        
        # Indices should be between 0 and 9
        for col_name in ["arg_min_10", "arg_max_10"]:
            indices = df[col_name].drop_nulls()
            assert all(0 <= idx < 10 for idx in indices)
    
    def test_n_unique_operation(self, test_data):
        """Test counting unique values."""
        @op
        def n_unique_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([len(jnp.unique(x[~jnp.isnan(x)]))])
        
        result = test_data.with_columns([
            col("value").rolling(window_size=10).agg(n_unique_fn).alias("n_unique_10")
        ])
        
        df = result.collect()
        assert "n_unique_10" in df.columns
        
        # Unique count should be between 1 and 10
        unique_counts = df["n_unique_10"].drop_nulls()
        assert all(1 <= count <= 10 for count in unique_counts)
    
    def test_product_operation(self, test_data):
        """Test product aggregation."""
        @op
        def product_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanprod(x)])
        
        # Use smaller window for product to avoid overflow
        result = test_data.with_columns([
            col("value").rolling(window_size=3).agg(product_fn).alias("product_3")
        ])
        
        df = result.collect()
        assert "product_3" in df.columns
    
    def test_grouped_streaming_operations(self, test_data):
        """Test streaming operations with grouping."""
        @op
        def mean_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanmean(x)])
        
        @op
        def std_fn(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanstd(x)])
        
        result = test_data.with_columns([
            col("value").rolling(window_size=10).agg(mean_fn).over("symbol").alias("mean_by_symbol"),
            col("value").rolling(window_size=10).agg(std_fn).over("category").alias("std_by_category")
        ])
        
        df = result.collect()
        assert "mean_by_symbol" in df.columns
        assert "std_by_category" in df.columns
    
    def test_all_operations_together(self, test_data):
        """Test all 14 operations in a single pipeline."""
        # Define all functions
        @op
        def sum_fn(x): return jnp.array([jnp.nansum(x)])
        @op
        def mean_fn(x): return jnp.array([jnp.nanmean(x)])
        @op
        def count_fn(x): return jnp.array([jnp.sum(~jnp.isnan(x))])
        @op
        def min_fn(x): return jnp.array([jnp.nanmin(x)])
        @op
        def max_fn(x): return jnp.array([jnp.nanmax(x)])
        @op
        def std_fn(x): return jnp.array([jnp.nanstd(x)])
        @op
        def var_fn(x): return jnp.array([jnp.nanvar(x)])
        @op
        def first_fn(x): return jnp.array([x[0] if len(x) > 0 else jnp.nan])
        @op
        def last_fn(x): return jnp.array([x[-1] if len(x) > 0 else jnp.nan])
        @op
        def null_count_fn(x): return jnp.array([jnp.sum(jnp.isnan(x))])
        @op
        def arg_min_fn(x): return jnp.array([jnp.nanargmin(x)])
        @op
        def arg_max_fn(x): return jnp.array([jnp.nanargmax(x)])
        @op
        def n_unique_fn(x): return jnp.array([len(jnp.unique(x[~jnp.isnan(x)]))])
        @op
        def product_fn(x): return jnp.array([jnp.nanprod(x)])
        
        # Apply all in one pipeline
        result = test_data.with_columns([
            col("value").rolling(10).agg(sum_fn).alias("sum"),
            col("value").rolling(10).agg(mean_fn).alias("mean"),
            col("value").rolling(10).agg(count_fn).alias("count"),
            col("value").rolling(10).agg(min_fn).alias("min"),
            col("value").rolling(10).agg(max_fn).alias("max"),
            col("value").rolling(10).agg(std_fn).alias("std"),
            col("value").rolling(10).agg(var_fn).alias("var"),
            col("value").rolling(10).agg(first_fn).alias("first"),
            col("value").rolling(10).agg(last_fn).alias("last"),
            col("value").rolling(10).agg(null_count_fn).alias("null_count"),
            col("value").rolling(10).agg(arg_min_fn).alias("arg_min"),
            col("value").rolling(10).agg(arg_max_fn).alias("arg_max"),
            col("value").rolling(10).agg(n_unique_fn).alias("n_unique"),
            col("value").rolling(3).agg(product_fn).alias("product"),
        ])
        
        df = result.collect()
        
        # Verify all columns exist
        expected_cols = ["sum", "mean", "count", "min", "max", "std", "var", 
                        "first", "last", "null_count", "arg_min", "arg_max", 
                        "n_unique", "product"]
        for col_name in expected_cols:
            assert col_name in df.columns


class TestStreamingCompiler:
    """Test the streaming compiler functionality."""
    
    def test_compiler_patterns(self):
        """Test that compiler has all streaming patterns."""
        compiler = get_streaming_compiler()
        
        # All patterns should be compilable
        patterns = [
            StreamingPattern.SUM,
            StreamingPattern.MEAN,
            StreamingPattern.MIN,
            StreamingPattern.MAX,
            StreamingPattern.VARIANCE,
            StreamingPattern.STD,
            StreamingPattern.PRODUCT,
            StreamingPattern.COUNT,
            StreamingPattern.FIRST,
            StreamingPattern.LAST,
            StreamingPattern.NULL_COUNT,
            StreamingPattern.ARG_MIN,
            StreamingPattern.ARG_MAX,
            StreamingPattern.N_UNIQUE,
        ]
        
        for pattern in patterns:
            ops = compiler.compile_streaming_operation(pattern, window_size=10)
            assert 'init' in ops
            assert 'update' in ops
            assert 'finalize' in ops
    
    def test_stable_hlo_generation(self):
        """Test StableHLO generation for streaming operations."""
        compiler = get_streaming_compiler()
        
        # Test a few key patterns
        for pattern in [StreamingPattern.SUM, StreamingPattern.MEAN, StreamingPattern.VARIANCE]:
            hlo = compiler.generate_stable_hlo(pattern, window_size=10)
            assert hlo is not None
            assert f"Streaming {pattern.value}" in hlo
            assert "_init" in hlo
            assert "_update" in hlo
            assert "_finalize" in hlo


if __name__ == "__main__":
    pytest.main([__file__, "-v"])