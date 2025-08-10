"""Test join behavior with overlapping columns."""

import pytest
import polars as pl
from jdf import from_polars


def test_left_join_column_overlap():
    """Test that right columns replace left columns in overlapping joins."""
    
    # Left table
    left = pl.DataFrame({
        'id': [1, 2, 3],
        'name': ['Alice_Left', 'Bob_Left', 'Charlie_Left'],  # Will be replaced
        'value': [100, 200, 300]  # Will be replaced
    })
    
    # Right table with overlapping columns
    right = pl.DataFrame({
        'id': [1, 2],  # Join key
        'name': ['Alice_Right', 'Bob_Right'],  # Overlaps with left
        'value': [150, 250],  # Overlaps with left
        'extra': ['X', 'Y']  # New column
    })
    
    left_df = from_polars(left)
    right_df = from_polars(right)
    
    # Left join - right columns should replace left columns
    result = left_df.lj(right_df, on='id')
    final = result.collect()
    
    # Check that right values replaced left values for matching rows
    assert final['name'][0] == 'Alice_Right'  # Replaced
    assert final['name'][1] == 'Bob_Right'    # Replaced
    assert final['name'][2] is None           # No match, should be None
    
    assert final['value'][0] == 150           # Replaced
    assert final['value'][1] == 250           # Replaced
    # Row 3 should have None/NaN for value since no match
    
    assert final['extra'][0] == 'X'           # New column added
    assert final['extra'][1] == 'Y'
    assert final['extra'][2] is None          # No match


def test_join_with_same_column_different_types():
    """Test join where overlapping columns have different types."""
    
    left = pl.DataFrame({
        'key': [1, 2, 3],
        'amount': [100, 200, 300]  # Int64 type
    })
    
    right = pl.DataFrame({
        'key': [1, 2],
        'amount': [1.5, 2.5]  # Float64 type - should replace int
    })
    
    left_df = from_polars(left)
    right_df = from_polars(right)
    
    result = left_df.lj(right_df, on='key')
    final = result.collect()
    
    # Right float values should replace left int values
    assert final['amount'][0] == 1.5
    assert final['amount'][1] == 2.5
    # Row 3 should have NaN since no match
    import numpy as np
    assert np.isnan(final['amount'][2])
    
    print("Final result:")
    print(final)


def test_kdb_style_behavior():
    """Test that join behavior matches KDB+ semantics."""
    
    # This example mimics KDB+ behavior where right table values take precedence
    trades = pl.DataFrame({
        'sym': ['AAPL', 'GOOGL', 'MSFT'],
        'price': [150.0, 2800.0, 380.0],  # Original prices
        'qty': [100, 200, 300]
    })
    
    # Updated prices (overlapping column)
    prices = pl.DataFrame({
        'sym': ['AAPL', 'GOOGL'],  # Only some symbols
        'price': [151.0, 2801.0],  # Updated prices (overlaps with trades.price)
        'timestamp': ['09:30:00', '09:30:01']
    })
    
    trades_df = from_polars(trades).with_sym_columns('sym')
    prices_df = from_polars(prices).with_sym_columns('sym')
    
    # Left join - prices should override trade prices where available
    result = trades_df.lj(prices_df, on='sym')
    final = result.collect()
    
    print("KDB-style join result:")
    print(final)
    
    # Check that prices were updated
    assert final['price'][0] == 151.0    # AAPL price updated
    assert final['price'][1] == 2801.0   # GOOGL price updated
    # MSFT should have NaN price since no match in prices table
    
    # Quantity should remain from left table
    assert final['qty'][0] == 100
    assert final['qty'][1] == 200
    assert final['qty'][2] == 300
    
    # Timestamp should be added from right table
    assert final['timestamp'][0] == '09:30:00'
    assert final['timestamp'][1] == '09:30:01'
    assert final['timestamp'][2] is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])