"""Test symbol type support for traceable string operations."""

import pytest
import numpy as np
import polars as pl
import jax
import jax.numpy as jnp
from jdf import from_polars
from jdf.sym_type import SymType, get_symbol_table, create_sym_column
from jdf.dtypes import get_symbol_column_type


def test_symbol_interning():
    """Test basic symbol interning and lookup."""
    
    # Clear symbol table for clean test
    symbol_table = get_symbol_table()
    symbol_table.clear()
    
    # Create symbol type from strings
    strings = ["AAPL", "GOOGL", "AAPL", "MSFT", "GOOGL"]
    sym = SymType.from_strings(strings)
    
    # Check that codes are integers
    assert sym.codes.dtype == jnp.int32
    assert len(sym) == 5
    
    # Check that duplicates get same code
    codes = np.array(sym.codes)
    assert codes[0] == codes[2]  # Both AAPL
    assert codes[1] == codes[4]  # Both GOOGL
    
    # Check unique values
    unique_codes = np.unique(codes)
    assert len(unique_codes) == 3  # AAPL, GOOGL, MSFT
    
    # Check conversion back to strings
    strings_back = sym.to_strings()
    np.testing.assert_array_equal(strings_back, strings)


def test_symbol_comparison_traceable():
    """Test that symbol comparisons are traceable JAX operations."""
    
    symbol_table = get_symbol_table()
    symbol_table.clear()
    
    # Create symbols
    syms = SymType.from_strings(["AAPL", "GOOGL", "AAPL", "MSFT"])
    
    # Test equality (should be traceable)
    mask = syms == "AAPL"
    assert isinstance(mask, jnp.ndarray)
    assert mask.dtype == bool
    assert np.array_equal(mask, [True, False, True, False])
    
    # Test isin (should be traceable)
    mask2 = syms.isin(["AAPL", "MSFT"])
    assert isinstance(mask2, jnp.ndarray)
    assert np.array_equal(mask2, [True, False, True, True])


def test_dataframe_with_symbols():
    """Test DataFrame with symbol columns."""
    
    get_symbol_table().clear()
    
    # Create DataFrame with string column
    pl_df = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "AAPL", "MSFT"],
        "price": [150.0, 2800.0, 151.0, 380.0],
        "quantity": [100, 200, 150, 300]
    })
    
    df = from_polars(pl_df)
    
    # Convert symbol column to sym type
    df_sym = df.with_sym_columns("symbol")
    
    # Collect and verify
    result = df_sym.collect()
    
    # Should still display as strings
    assert result["symbol"].to_list() == ["AAPL", "GOOGL", "AAPL", "MSFT"]
    assert len(result) == 4


def test_join_with_symbols_traceable():
    """Test that joins on symbol columns are traceable."""
    
    get_symbol_table().clear()
    
    # Create trades and quotes
    trades = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "AAPL", "MSFT"],
        "quantity": [100, 200, 150, 300]
    })
    
    quotes = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "TSLA"],
        "price": [150.0, 2800.0, 700.0]
    })
    
    # Convert to JDF with symbols
    trades_df = from_polars(trades).with_sym_columns("symbol")
    quotes_df = from_polars(quotes).with_sym_columns("symbol")
    
    # Perform left join (should be traceable now)
    # quotes_keyed = quotes_df.xkey("symbol")  # No longer needed with new API
    result = trades_df.lj(quotes_df, on="symbol").collect()
    
    # Verify results
    assert len(result) == 4
    assert result["price"][0] == 150.0  # AAPL
    assert result["price"][1] == 2800.0  # GOOGL
    assert result["price"][2] == 150.0  # AAPL again
    assert np.isnan(result["price"][3])  # MSFT no match


def test_asof_join_with_symbols():
    """Test as-of join with symbol columns."""
    
    get_symbol_table().clear()
    
    # Create time series data
    trades = pl.DataFrame({
        "symbol": ["AAPL", "AAPL", "GOOGL", "GOOGL"],
        "time": [100, 200, 150, 250],
        "quantity": [100, 150, 500, 600]
    })
    
    quotes = pl.DataFrame({
        "symbol": ["AAPL", "AAPL", "GOOGL", "GOOGL"],
        "time": [50, 150, 100, 200],
        "bid": [149.0, 149.5, 2799.0, 2800.0]
    })
    
    # Convert to JDF with symbols
    trades_df = from_polars(trades).with_sym_columns("symbol")
    quotes_df = from_polars(quotes).with_sym_columns("symbol")
    
    # Perform as-of join (now traceable on symbol column)
    result = trades_df.aj(quotes_df, on=["symbol", "time"]).collect()
    
    # Verify results
    assert len(result) == 4
    assert "bid" in result.columns
    
    # Check as-of matching
    assert result["bid"][0] == 149.0  # AAPL @ 100 gets quote @ 50
    assert result["bid"][1] == 149.5  # AAPL @ 200 gets quote @ 150


def test_symbol_table_persistence():
    """Test that symbol table persists across operations."""
    
    get_symbol_table().clear()
    
    # Create symbols directly to populate the table
    sym1 = SymType.from_strings(["A", "B", "C"])
    sym2 = SymType.from_strings(["B", "C", "D"])
    
    # Symbol table should have all unique symbols
    table = get_symbol_table()
    assert table.size() == 4  # A, B, C, D
    
    # Check that B and C have same codes in both
    # B should have code 1 in both
    assert sym1.codes[1] == sym2.codes[0]  # Both are "B"
    # C should have code 2 in both
    assert sym1.codes[2] == sym2.codes[1]  # Both are "C"


def test_groupby_with_symbols():
    """Test groupby operations with symbol columns."""
    
    get_symbol_table().clear()
    
    from jdf.ops import op
    
    pl_df = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "AAPL", "GOOGL", "AAPL"],
        "value": [1.0, 2.0, 3.0, 4.0, 5.0]
    })
    
    df = from_polars(pl_df).with_sym_columns("symbol")
    
    @op
    def mean_op(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.mean(x)
    
    # Group by symbol column (now traceable)
    result = df.groupby("symbol").agg(
        mean_op("value").alias("avg_value")
    ).collect()
    
    # Check results
    assert len(result) == 2
    # AAPL avg: (1 + 3 + 5) / 3 = 3.0
    aapl_row = result.filter(pl.col("symbol") == "AAPL")
    assert aapl_row["avg_value"][0] == 3.0
    
    # GOOGL avg: (2 + 4) / 2 = 3.0
    googl_row = result.filter(pl.col("symbol") == "GOOGL")
    assert googl_row["avg_value"][0] == 3.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])