"""Test datetime-specific operations."""

import pytest
import polars as pl
import numpy as np
from datetime import datetime, date, time
from jdf import from_polars
from jdf.expression import col


def test_datetime_date_extraction():
    """Test .dt.date() extraction from datetime column."""
    
    # Create test data with datetime column
    df_pl = pl.DataFrame({
        'datetime_col': [
            datetime(2024, 1, 15, 9, 30, 0),
            datetime(2024, 2, 20, 14, 45, 30),
            datetime(2024, 3, 25, 18, 15, 45)
        ],
        'value': [100, 200, 300]
    })
    
    df = from_polars(df_pl)
    
    # Extract date part
    result = df.with_columns(
        col('datetime_col').dt.date().alias('date_only')
    )
    
    final = result.collect()
    
    # Check that date extraction worked
    assert 'date_only' in final.columns
    
    # The date extraction converts back to proper Polars Date objects
    assert final['date_only'].dtype == pl.Date
    
    expected_dates = [
        datetime(2024, 1, 15).date(),  # 2024-01-15
        datetime(2024, 2, 20).date(),  # 2024-02-20
        datetime(2024, 3, 25).date()   # 2024-03-25
    ]
    
    # Check each date
    for i, expected in enumerate(expected_dates):
        actual_date = final['date_only'][i]
        assert actual_date == expected


def test_datetime_time_extraction():
    """Test .dt.time() extraction from datetime column."""
    
    df_pl = pl.DataFrame({
        'datetime_col': [
            datetime(2024, 1, 15, 9, 30, 0),
            datetime(2024, 2, 20, 14, 45, 30),
            datetime(2024, 3, 25, 18, 15, 45)
        ]
    })
    
    df = from_polars(df_pl)
    
    # Extract time part (as nanoseconds since midnight)
    result = df.with_columns(
        col('datetime_col').dt.time().alias('time_nanoseconds')
    )
    
    final = result.collect()
    
    # Check that time extraction worked
    assert 'time_nanoseconds' in final.columns
    
    # The time extraction converts back to proper Polars Time objects
    assert final['time_nanoseconds'].dtype == pl.Time
    
    expected_times = [
        datetime(2024, 1, 15, 9, 30, 0).time(),      # 09:30:00
        datetime(2024, 2, 20, 14, 45, 30).time(),    # 14:45:30
        datetime(2024, 3, 25, 18, 15, 45).time()     # 18:15:45
    ]
    
    for i, expected in enumerate(expected_times):
        actual = final['time_nanoseconds'][i]
        assert actual == expected


def test_datetime_component_extraction():
    """Test individual component extraction (year, month, day, etc.)."""
    
    df_pl = pl.DataFrame({
        'datetime_col': [
            datetime(2024, 1, 15, 9, 30, 0),
            datetime(2023, 12, 25, 14, 45, 30)
        ]
    })
    
    df = from_polars(df_pl)
    
    # Extract multiple components
    result = df.with_columns([
        col('datetime_col').dt.year().alias('year'),
        col('datetime_col').dt.month().alias('month'),
        col('datetime_col').dt.day().alias('day'),
        col('datetime_col').dt.hour().alias('hour'),
        col('datetime_col').dt.minute().alias('minute'),
        col('datetime_col').dt.second().alias('second')
    ])
    
    final = result.collect()
    
    # Check first row
    assert final['year'][0] == 2024
    assert final['month'][0] == 1
    assert final['day'][0] == 15
    assert final['hour'][0] == 9
    assert final['minute'][0] == 30
    assert final['second'][0] == 0
    
    # Check second row
    assert final['year'][1] == 2023
    assert final['month'][1] == 12
    assert final['day'][1] == 25
    assert final['hour'][1] == 14
    assert final['minute'][1] == 45
    assert final['second'][1] == 30


def test_datetime_join_example():
    """Test the datetime→date conversion join example the user wanted."""
    
    # Table with datetime and symbol
    trades = pl.DataFrame({
        'datetime': [
            datetime(2024, 1, 15, 9, 30, 0),
            datetime(2024, 1, 15, 10, 15, 0),
            datetime(2024, 1, 16, 11, 0, 0)
        ],
        'symbol': ['AAPL', 'GOOGL', 'AAPL'],
        'quantity': [100, 200, 150]
    })
    
    # Table with date and symbol 
    daily_prices = pl.DataFrame({
        'date': ['2024-01-15', '2024-01-16'],
        'symbol': ['AAPL', 'AAPL'],
        'close_price': [150.0, 155.0]
    }).with_columns(pl.col('date').str.to_date())
    
    trades_df = from_polars(trades).with_sym_columns('symbol')
    prices_df = from_polars(daily_prices).with_sym_columns('symbol')
    
    # Convert datetime to date for joining
    trades_with_date = trades_df.with_columns(
        col('datetime').dt.date().alias('date')
    )
    
    # Join on date and symbol
    result = trades_with_date.lj(prices_df, on=['date', 'symbol'])
    
    final = result.collect()
    
    # Check that join worked
    assert 'close_price' in final.columns
    assert final['close_price'][0] == 150.0  # AAPL on 2024-01-15
    assert final['close_price'][1] is None or np.isnan(final['close_price'][1])  # GOOGL - no match
    assert final['close_price'][2] == 155.0  # AAPL on 2024-01-16
    
    print("Datetime join example:")
    print(final)




if __name__ == "__main__":
    pytest.main([__file__, "-v"])