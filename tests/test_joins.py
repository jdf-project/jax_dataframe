"""Test join operations for JDF."""

import pytest
import numpy as np
import polars as pl
import jax
import jax.numpy as jnp
from datetime import datetime, timedelta
from jdf import from_polars
from jdf.keyed import KeyedDataFrame


def test_internal_create_keyed():
    """Test that internal _create_keyed method works."""
    
    # Create test data
    pl_df = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "AAPL", "GOOGL"],
        "time": [1, 2, 3, 4],
        "price": [150.0, 2800.0, 151.0, 2805.0]
    })
    
    df = from_polars(pl_df)
    
    # Test internal keyed table creation
    keyed = df._create_keyed("symbol")
    
    assert isinstance(keyed, KeyedDataFrame)
    assert keyed.key_columns == ["symbol"]
    
    # Multiple keys
    keyed2 = df._create_keyed("symbol", "time")
    assert keyed2.key_columns == ["symbol", "time"]


def test_left_join_basic():
    """Test basic left join with automatic keying."""
    
    # Create test data
    trades = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "AAPL", "MSFT"],
        "quantity": [100, 200, 150, 300]
    })
    
    quotes = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "TSLA"],
        "price": [150.0, 2800.0, 700.0]
    })
    
    trades_df = from_polars(trades)
    quotes_df = from_polars(quotes)
    
    # Perform left join with new API - automatic keying
    result = trades_df.lj(quotes_df, on="symbol").collect()
    
    # Check results
    assert len(result) == 4  # All trades rows preserved
    assert "price" in result.columns
    
    # Check values
    assert result["price"][0] == 150.0  # AAPL match
    assert result["price"][1] == 2800.0  # GOOGL match
    assert result["price"][2] == 150.0  # AAPL match again
    assert np.isnan(result["price"][3])  # MSFT no match


def test_left_join_first_match_semantics():
    """Test that left join uses first match for duplicate keys."""
    
    trades = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL"],
        "quantity": [100, 200]
    })
    
    # Quotes with duplicate symbols
    quotes = pl.DataFrame({
        "symbol": ["AAPL", "AAPL", "GOOGL", "GOOGL"],
        "price": [150.0, 155.0, 2800.0, 2850.0],
        "size": [1000, 2000, 500, 1500]
    })
    
    trades_df = from_polars(trades)
    quotes_df = from_polars(quotes)
    
    # Key the quotes table
    # quotes_keyed = quotes_df.xkey("symbol")  # No longer needed with new API
    
    # Perform left join
    result = trades_df.lj(quotes_df, on="symbol").collect()
    
    # Should get first match only
    assert result["price"][0] == 150.0  # First AAPL price
    assert result["size"][0] == 1000  # First AAPL size
    assert result["price"][1] == 2800.0  # First GOOGL price
    assert result["size"][1] == 500  # First GOOGL size


def test_asof_join_time_series():
    """Test as-of join for time series data."""
    
    # Create trades data
    trades = pl.DataFrame({
        "symbol": ["AAPL", "AAPL", "AAPL", "GOOGL", "GOOGL"],
        "time": [100, 200, 300, 150, 250],
        "quantity": [100, 150, 200, 500, 600]
    })
    
    # Create quotes data (more frequent)
    quotes = pl.DataFrame({
        "symbol": ["AAPL", "AAPL", "AAPL", "AAPL", "GOOGL", "GOOGL", "GOOGL"],
        "time": [50, 150, 250, 350, 100, 200, 300],
        "bid": [149.0, 149.5, 150.0, 150.5, 2799.0, 2800.0, 2801.0],
        "ask": [149.1, 149.6, 150.1, 150.6, 2799.5, 2800.5, 2801.5]
    })
    
    trades_df = from_polars(trades)
    quotes_df = from_polars(quotes)
    
    # Perform as-of join
    result = trades_df.aj(quotes_df, on=["symbol", "time"]).collect()
    
    # Check results
    assert len(result) == 5  # All trades preserved
    assert "bid" in result.columns
    assert "ask" in result.columns
    
    # Check as-of matching
    # Trade at time 100 should get quote at time 50 (most recent)
    assert result.filter(pl.col("time") == 100)["bid"][0] == 149.0
    
    # Trade at time 200 should get quote at time 150
    assert result.filter(pl.col("time") == 200)["bid"][0] == 149.5
    
    # Trade at time 300 should get quote at time 250
    assert result.filter(pl.col("time") == 300)["bid"][0] == 150.0


def test_asof_join_with_datetime():
    """Test as-of join with actual datetime columns."""
    
    base_time = datetime(2024, 1, 1, 9, 30)
    
    # Create trades
    trades = pl.DataFrame({
        "symbol": ["AAPL", "AAPL", "GOOGL"],
        "datetime": [
            base_time + timedelta(minutes=5),
            base_time + timedelta(minutes=15),
            base_time + timedelta(minutes=10)
        ],
        "quantity": [100, 200, 300]
    })
    
    # Create quotes (more frequent)
    quotes = pl.DataFrame({
        "symbol": ["AAPL", "AAPL", "AAPL", "GOOGL", "GOOGL"],
        "datetime": [
            base_time,
            base_time + timedelta(minutes=10),
            base_time + timedelta(minutes=20),
            base_time + timedelta(minutes=5),
            base_time + timedelta(minutes=15)
        ],
        "bid": [150.0, 150.5, 151.0, 2800.0, 2805.0]
    })
    
    trades_df = from_polars(trades)
    quotes_df = from_polars(quotes)
    
    # Perform as-of join
    result = trades_df.aj(quotes_df, on=["symbol"], time_col="datetime").collect()
    
    assert len(result) == 3
    assert "bid" in result.columns
    
    # First AAPL trade (at 9:35) should get quote from 9:30
    assert result["bid"][0] == 150.0
    
    # Second AAPL trade (at 9:45) should get quote from 9:40
    assert result["bid"][1] == 150.5
    
    # GOOGL trade (at 9:40) should get quote from 9:35
    assert result["bid"][2] == 2800.0


def test_inner_join():
    """Test inner join with keyed table."""
    
    trades = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "MSFT", "TSLA"],
        "quantity": [100, 200, 300, 400]
    })
    
    quotes = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "AMZN"],
        "price": [150.0, 2800.0, 3500.0]
    })
    
    trades_df = from_polars(trades)
    quotes_df = from_polars(quotes)
    
    # Key the quotes table
    # quotes_keyed = quotes_df.xkey("symbol")  # No longer needed with new API
    
    # Perform inner join
    result = trades_df.ij(quotes_df, on="symbol").collect()
    
    # Only matching rows (AAPL and GOOGL)
    assert len(result) == 2
    assert set(result["symbol"].to_list()) == {"AAPL", "GOOGL"}
    assert result["price"][0] == 150.0
    assert result["price"][1] == 2800.0


def test_join_requires_on_parameter():
    """Test that lj and ij require 'on' parameter."""
    
    trades = pl.DataFrame({"symbol": ["AAPL"], "quantity": [100]})
    quotes = pl.DataFrame({"symbol": ["AAPL"], "price": [150.0]})
    
    trades_df = from_polars(trades)
    quotes_df = from_polars(quotes)
    
    # Should raise error without 'on' parameter (using TypeError since it's a required arg now)
    with pytest.raises(TypeError):
        trades_df.lj(quotes_df)
    
    with pytest.raises(TypeError):
        trades_df.ij(quotes_df)
    
    # Should work with 'on' parameter
    result = trades_df.lj(quotes_df, on="symbol").collect()
    assert len(result) == 1


def test_join_dependency_tracking():
    """Test that joins track frame dependencies."""
    
    trades = pl.DataFrame({"symbol": ["AAPL"], "quantity": [100]})
    quotes = pl.DataFrame({"symbol": ["AAPL"], "price": [150.0]})
    
    trades_df = from_polars(trades, name="trades")
    quotes_df = from_polars(quotes, name="quotes")
    
    # Check dependency tracking
    # quotes_keyed = quotes_df.xkey("symbol")  # No longer needed with new API
    joined = trades_df.lj(quotes_df, on="symbol")
    
    # Should track quotes as dependency
    deps = joined.get_dependencies()
    assert "quotes" in deps
    
    # As-of join should also track dependencies
    aj_result = trades_df.aj(quotes_df, on=["symbol"])
    assert "quotes" in aj_result.get_dependencies()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])