"""Demonstration of time-based rolling windows in JDF.

This example shows how to use the new time-based rolling window API
that allows you to specify windows in time units (e.g., "5m", "1h")
rather than just row counts.
"""

import polars as pl
import jax.numpy as jnp
from datetime import datetime, timedelta
import numpy as np

from jdf import from_polars
from jdf.expression import col
from jdf.ops import op


def main():
    print("=" * 70)
    print("JDF Time-Based Rolling Windows Demo")
    print("=" * 70)
    
    # Create sample market data with irregular intervals
    print("\n1. Creating sample market data with irregular timestamps...")
    
    base_time = datetime(2024, 1, 15, 9, 30)
    
    # Generate irregular time series data
    timestamps = []
    prices = []
    volumes = []
    symbols = []
    
    np.random.seed(42)
    
    for symbol in ["AAPL", "GOOGL", "MSFT"]:
        current_time = base_time
        base_price = {"AAPL": 150.0, "GOOGL": 140.0, "MSFT": 380.0}[symbol]
        
        for _ in range(100):
            # Irregular intervals: sometimes 30s, 1m, 2m
            interval = np.random.choice([30, 60, 120])
            current_time += timedelta(seconds=int(interval))
            
            # Random walk for price
            price_change = np.random.randn() * 0.5
            base_price += price_change
            
            timestamps.append(current_time)
            prices.append(base_price)
            volumes.append(np.random.randint(1000, 10000))
            symbols.append(symbol)
    
    # Create Polars DataFrame
    pl_df = pl.DataFrame({
        'timestamp': timestamps,
        'symbol': symbols,
        'price': prices,
        'volume': volumes
    })
    
    # Add timestamp in nanoseconds for JAX
    pl_df = pl_df.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    ).sort(['symbol', 'timestamp'])
    
    print(f"Created {len(pl_df)} data points across {pl_df['symbol'].n_unique()} symbols")
    print(f"Time range: {pl_df['timestamp'].min()} to {pl_df['timestamp'].max()}")
    
    # Convert to JDF
    df = from_polars(pl_df)
    
    # Define custom operations
    @op
    def mean(x: jnp.ndarray) -> jnp.ndarray:
        """Rolling mean."""
        return jnp.array([jnp.mean(x)])
    
    @op
    def std(x: jnp.ndarray) -> jnp.ndarray:
        """Rolling standard deviation."""
        if len(x) <= 1:
            return jnp.array([jnp.nan])
        return jnp.array([jnp.std(x)])
    
    @op
    def max_op(x: jnp.ndarray) -> jnp.ndarray:
        """Rolling maximum."""
        return jnp.array([jnp.max(x)])
    
    @op
    def vwap(price_volume: jnp.ndarray) -> jnp.ndarray:
        """Volume-weighted average price."""
        prices = price_volume[:, 0]
        volumes = price_volume[:, 1]
        total_volume = jnp.sum(volumes)
        if total_volume == 0:
            return jnp.array([jnp.nan])
        return jnp.array([jnp.sum(prices * volumes) / total_volume])
    
    # Example 1: Basic time-based rolling
    print("\n2. Applying 5-minute rolling windows...")
    
    # IMPORTANT: Use .over("symbol") to ensure rolling windows don't mix data across symbols
    result1 = df.with_columns([
        # 5-minute rolling mean per symbol
        col("price").rolling(period="5m", index_column="timestamp_ns").agg(mean).over("symbol").alias("price_ma_5m"),
        # 5-minute rolling volatility per symbol
        col("price").rolling(period="5m", index_column="timestamp_ns").agg(std).over("symbol").alias("price_vol_5m"),
        # 5-minute rolling max volume per symbol
        col("volume").rolling(period="5m", index_column="timestamp_ns").agg(max_op).over("symbol").alias("max_volume_5m")
    ])
    
    df1 = result1.collect()
    print(f"✓ Computed 5-minute rolling statistics for all symbols")
    
    # Example 2: Time-based rolling with groups
    print("\n3. Applying grouped 10-minute rolling windows...")
    
    result2 = df.with_columns([
        # 10-minute rolling volatility per symbol
        col("price").rolling(period="10m", index_column="timestamp_ns").agg(std).over("symbol").alias("vol_10m_by_symbol")
    ])
    
    df2 = result2.collect()
    print(f"✓ Computed 10-minute rolling volatility grouped by symbol")
    
    # Example 3: Mixed row-based and time-based
    print("\n4. Comparing row-based vs time-based windows...")
    
    # IMPORTANT: When using time-based rolling with multiple symbols/entities,
    # you must use .over() to group by the entity column to avoid mixing data
    result3 = df.with_columns([
        # Last 5 rows (within each symbol)
        col("price").rolling(window_size=5).agg(mean).over("symbol").alias("ma_5_rows"),
        # Last 10 minutes (within each symbol) 
        col("price").rolling(period="10m", index_column="timestamp_ns").agg(mean).over("symbol").alias("ma_10m")
    ])
    
    df3 = result3.collect()
    print(f"✓ Computed both row-based and time-based moving averages")
    
    # Show sample results
    print("\n5. Sample Results (first 5 rows per symbol):")
    print("-" * 70)
    
    for symbol in ["AAPL", "GOOGL", "MSFT"]:
        symbol_data = df3.filter(pl.col("symbol") == symbol).head(5)
        
        print(f"\n{symbol}:")
        print(symbol_data.select([
            "timestamp",
            pl.col("price").round(2),
            pl.col("ma_5_rows").round(2),
            pl.col("ma_10m").round(2)
        ]))
    
    # Example 4: Different time periods
    print("\n6. Testing different time period formats...")
    
    # Apply different time windows with proper grouping by symbol
    result4 = df.with_columns([
        col("price").rolling(period="30s", index_column="timestamp_ns").agg(mean).over("symbol").alias("ma_30s"),
        col("price").rolling(period="2m", index_column="timestamp_ns").agg(mean).over("symbol").alias("ma_2m"),
        col("price").rolling(period="15m", index_column="timestamp_ns").agg(mean).over("symbol").alias("ma_15m"),
        col("price").rolling(period="1h", index_column="timestamp_ns").agg(mean).over("symbol").alias("ma_1h"),
    ])
    
    df4 = result4.collect()
    print("✓ Successfully applied windows with periods: 30s, 2m, 15m, 1h")
    
    # Show how window sizes affect smoothing
    print("\n7. Effect of different window sizes (AAPL middle 10 rows):")
    print("-" * 70)
    
    aapl_sample = df4.filter(pl.col("symbol") == "AAPL").slice(45, 10)
    
    print(aapl_sample.select([
        "timestamp",
        pl.col("price").round(2),
        pl.col("ma_30s").round(2),
        pl.col("ma_2m").round(2),
        pl.col("ma_15m").round(2),
        pl.col("ma_1h").round(2)
    ]))
    
    print("\n" + "=" * 70)
    print("Time-Based Rolling Windows Demo Complete!")
    print("=" * 70)
    print("\nKey Features Demonstrated:")
    print("• Time-based windows with period parameter (e.g., period='5m')")
    print("• Support for various time units (s, m, h, d, w)")
    print("• Grouped rolling operations with .over()")
    print("• Mixed row-based and time-based windows in same pipeline")
    print("• Handling of irregular time series data")


if __name__ == "__main__":
    main()