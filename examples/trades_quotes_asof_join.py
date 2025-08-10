"""Example demonstrating as-of joins between trades and quotes with spread analysis.

This example shows:
1. Creating trades and quotes data sampled at different frequencies
2. As-of joining quotes to trades to get the bid/ask at trade time
3. Computing the spread at each trade
4. Adding a 5-event moving average of spread per symbol
"""

import polars as pl
import jax.numpy as jnp
from datetime import datetime, timedelta
import numpy as np

from jdf import from_polars
from jdf.expression import col
from jdf.ops import op


def create_sample_data():
    """Create sample trades and quotes data with different sampling frequencies."""
    
    base_time = datetime(2024, 1, 15, 9, 30, 0)
    symbols = ["AAPL", "GOOGL", "MSFT"]
    
    # Create quotes data - more frequent (every 5-30 seconds)
    quotes_data = []
    np.random.seed(42)
    
    for symbol in symbols:
        current_time = base_time
        base_price = {"AAPL": 150.0, "GOOGL": 2800.0, "MSFT": 380.0}[symbol]
        
        for _ in range(200):  # More quotes than trades
            # Quotes come in every 5-30 seconds
            interval = np.random.randint(5, 31)
            current_time += timedelta(seconds=interval)
            
            # Random walk for mid price
            mid_price = base_price + np.random.randn() * 0.3
            
            # Bid-ask spread varies with volatility
            spread = np.random.uniform(0.01, 0.05)  # 1-5 cents typical spread
            
            quotes_data.append({
                'symbol': symbol,
                'timestamp': current_time,
                'bid': mid_price - spread/2,
                'ask': mid_price + spread/2
            })
            
            base_price = mid_price
    
    # Create trades data - less frequent (every 30-120 seconds)
    trades_data = []
    np.random.seed(43)
    
    for symbol in symbols:
        current_time = base_time + timedelta(seconds=15)  # Start slightly after quotes
        
        for _ in range(50):  # Fewer trades than quotes
            # Trades occur every 30-120 seconds
            interval = np.random.randint(30, 121)
            current_time += timedelta(seconds=interval)
            
            # Trade size varies
            size = np.random.choice([100, 200, 300, 500, 1000])
            
            trades_data.append({
                'symbol': symbol,
                'timestamp': current_time,
                'size': size,
                'trade_id': f"{symbol}_{current_time.strftime('%H%M%S')}"
            })
    
    return quotes_data, trades_data


def main():
    print("=" * 80)
    print("Trades & Quotes As-of Join with Spread Analysis")
    print("=" * 80)
    
    # Create sample data
    print("\n1. Creating sample trades and quotes data...")
    quotes_data, trades_data = create_sample_data()
    
    # Create Polars DataFrames
    quotes_pl = pl.DataFrame(quotes_data).sort(['symbol', 'timestamp'])
    trades_pl = pl.DataFrame(trades_data).sort(['symbol', 'timestamp'])
    
    print(f"   Created {len(quotes_pl)} quotes across {quotes_pl['symbol'].n_unique()} symbols")
    print(f"   Created {len(trades_pl)} trades across {trades_pl['symbol'].n_unique()} symbols")
    print(f"   Quotes time range: {quotes_pl['timestamp'].min()} to {quotes_pl['timestamp'].max()}")
    print(f"   Trades time range: {trades_pl['timestamp'].min()} to {trades_pl['timestamp'].max()}")
    
    # Convert timestamps to nanoseconds for JAX
    quotes_pl = quotes_pl.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    )
    trades_pl = trades_pl.with_columns(
        timestamp_ns=pl.col('timestamp').dt.epoch('ns')
    )
    
    # Show sample data
    print("\n2. Sample quotes data (first 5 per symbol):")
    for symbol in ["AAPL", "GOOGL", "MSFT"]:
        symbol_quotes = quotes_pl.filter(pl.col("symbol") == symbol).head(5)
        print(f"\n   {symbol} Quotes:")
        print(f"   {symbol_quotes.select(['timestamp', 'bid', 'ask'])}")
    
    print("\n3. Sample trades data (first 5 per symbol):")
    for symbol in ["AAPL", "GOOGL", "MSFT"]:
        symbol_trades = trades_pl.filter(pl.col("symbol") == symbol).head(5)
        print(f"\n   {symbol} Trades:")
        print(f"   {symbol_trades.select(['timestamp', 'size', 'trade_id'])}")
    
    # Convert to JDF
    quotes_df = from_polars(quotes_pl)
    trades_df = from_polars(trades_pl)
    
    print("\n" + "=" * 80)
    print("4. Performing as-of join to get bid/ask at trade time...")
    
    # As-of join quotes to trades
    # This gets the most recent quote (bid/ask) as of each trade time
    trades_with_quotes = trades_df.aj(
        quotes_df,
        on=["symbol", "timestamp_ns"]  # Join on symbol and time
    )
    
    print("   ✓ As-of joined quotes to trades")
    
    # Collect to see intermediate results
    intermediate = trades_with_quotes.collect()
    print(f"   Result has {len(intermediate)} rows with columns: {intermediate.columns}")
    
    print("\n5. Computing spread at each trade...")
    
    # Define spread calculation
    @op
    def compute_spread(bid: jnp.ndarray, ask: jnp.ndarray) -> jnp.ndarray:
        """Compute bid-ask spread."""
        return ask - bid
    
    # Add spread column
    trades_with_spread = trades_with_quotes.with_columns([
        compute_spread("bid", "ask").alias("spread")
    ])
    
    print("   ✓ Computed spread (ask - bid) for each trade")
    
    print("\n6. Computing 5-event moving average of spread per symbol...")
    
    @op
    def moving_average(x: jnp.ndarray) -> jnp.ndarray:
        """Compute moving average."""
        return jnp.array([jnp.mean(x)])
    
    # Add 5-event moving average of spread per symbol
    # Using row-based rolling window (last 5 trades per symbol)
    final_result = trades_with_spread.with_columns([
        col("spread").rolling(window_size=5, min_periods=1).agg(moving_average).over("symbol").alias("spread_ma5")
    ])
    
    print("   ✓ Added 5-event moving average of spread per symbol")
    
    # Collect final results
    final_df = final_result.collect()
    
    print("\n" + "=" * 80)
    print("7. Final Results Summary")
    print("=" * 80)
    
    # Show results for each symbol
    for symbol in ["AAPL", "GOOGL", "MSFT"]:
        symbol_data = final_df.filter(pl.col("symbol") == symbol)
        
        print(f"\n{symbol} Results:")
        print("-" * 40)
        
        # Show first 10 trades with bid, ask, spread, and moving average
        display_cols = ["timestamp", "size", "bid", "ask", "spread", "spread_ma5"]
        sample = symbol_data.head(10).select([
            "timestamp",
            "size",
            pl.col("bid").round(3),
            pl.col("ask").round(3),
            pl.col("spread").round(4),
            pl.col("spread_ma5").round(4)
        ])
        print(sample)
        
        # Compute statistics
        avg_spread = symbol_data["spread"].mean()
        avg_spread_ma = symbol_data["spread_ma5"].mean()
        
        print(f"\n   Average spread: ${avg_spread:.4f}")
        print(f"   Average MA(5) spread: ${avg_spread_ma:.4f}")
    
    print("\n" + "=" * 80)
    print("8. Analysis Insights")
    print("=" * 80)
    
    # Overall statistics
    overall_stats = final_df.group_by("symbol").agg([
        pl.col("spread").mean().alias("avg_spread"),
        pl.col("spread").std().alias("spread_std"),
        pl.col("spread_ma5").mean().alias("avg_spread_ma5"),
        pl.col("size").mean().alias("avg_trade_size"),
        pl.count().alias("num_trades")
    ])
    
    print("\nOverall Statistics by Symbol:")
    print(overall_stats)
    
    # Check spread stability
    print("\n9. Spread Stability Analysis:")
    print("-" * 40)
    
    for symbol in ["AAPL", "GOOGL", "MSFT"]:
        symbol_data = final_df.filter(pl.col("symbol") == symbol)
        
        # Calculate how much the MA smooths the spread
        spread_vals = symbol_data["spread"].to_numpy()
        ma_vals = symbol_data["spread_ma5"].to_numpy()
        
        raw_volatility = np.std(spread_vals)
        ma_volatility = np.std(ma_vals)
        smoothing_factor = (raw_volatility - ma_volatility) / raw_volatility * 100
        
        print(f"{symbol}:")
        print(f"   Raw spread volatility: ${raw_volatility:.5f}")
        print(f"   MA(5) spread volatility: ${ma_volatility:.5f}")
        print(f"   Smoothing effect: {smoothing_factor:.1f}% reduction in volatility")
    
    print("\n" + "=" * 80)
    print("Example Complete!")
    print("=" * 80)
    print("\nKey Techniques Demonstrated:")
    print("• As-of join (aj) to match quotes to trades at the right time")
    print("• Computing derived metrics (spread) from joined data")
    print("• Rolling window operations per symbol for moving averages")
    print("• Handling different sampling frequencies between datasets")
    print("• Grouping and aggregation for summary statistics")


if __name__ == "__main__":
    main()