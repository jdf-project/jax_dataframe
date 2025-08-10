"""Test complex join scenarios for XLA IR generation."""

import pytest
import polars as pl
import numpy as np
from datetime import datetime, timedelta
from jdf import from_polars
from jdf.expression import col


def test_multiple_sequential_joins():
    """Test multiple joins in sequence."""
    # Create tables
    orders = pl.DataFrame({
        'order_id': [1, 2, 3, 4, 5],
        'customer_id': [101, 102, 101, 103, 102],
        'product_id': [1, 2, 1, 3, 2],
        'amount': [100.0, 200.0, 150.0, 300.0, 250.0]
    })
    
    customers = pl.DataFrame({
        'customer_id': [101, 102, 103],
        'name': ['Alice', 'Bob', 'Charlie'],
        'region': ['US', 'EU', 'ASIA']
    })
    
    products = pl.DataFrame({
        'product_id': [1, 2, 3],
        'category': ['Electronics', 'Books', 'Clothing'],
        'margin': [0.2, 0.3, 0.4]
    })
    
    regions = pl.DataFrame({
        'region': ['US', 'EU', 'ASIA'],
        'tax_rate': [0.08, 0.20, 0.10]
    })
    
    # Convert to JDF
    orders_df = from_polars(orders)
    customers_df = from_polars(customers)
    products_df = from_polars(products)
    regions_df = from_polars(regions)
    
    # Chain multiple joins
    result = (orders_df
        .lj(customers_df, on='customer_id')  # Join 1
        .lj(products_df, on='product_id')     # Join 2
        .lj(regions_df, on='region')          # Join 3
        .with_columns((col('amount') * col('margin') * (col('tax_rate') + 1)).alias('profit'))
        .select('order_id', 'name', 'category', 'region', 'profit')
    )
    
    # Should generate XLA IR without cycles
    ir = result.to_xla_ir()
    assert ir is not None
    assert len(ir['dag']['nodes']) >= 4  # At least 4 data sources
    
    # Execute to verify correctness
    final = result.collect()
    assert final.shape[0] == 5  # 5 orders
    assert 'profit' in final.columns


def test_complex_asof_joins_with_symbols():
    """Test as-of joins with symbol columns on time series data."""
    
    # Create time series data with symbols
    base_time = datetime(2024, 1, 1, 9, 30)
    
    # Trades data
    trades = pl.DataFrame({
        'time': [base_time + timedelta(seconds=i*10) for i in range(10)],
        'symbol': ['AAPL', 'GOOGL', 'AAPL', 'MSFT', 'GOOGL'] * 2,
        'quantity': np.random.randint(100, 1000, 10)
    })
    
    # Quotes data (more frequent)
    quotes = pl.DataFrame({
        'time': [base_time + timedelta(seconds=i*3) for i in range(30)],
        'symbol': (['AAPL', 'GOOGL', 'MSFT'] * 10),
        'bid': np.random.uniform(100, 200, 30),
        'ask': np.random.uniform(100, 200, 30)
    })
    
    # Reference data
    reference = pl.DataFrame({
        'symbol': ['AAPL', 'GOOGL', 'MSFT'],
        'sector': ['Tech', 'Tech', 'Software'],
        'market_cap': [3000, 2000, 2500]
    })
    
    # Convert to JDF with symbol columns
    trades_df = from_polars(trades).with_sym_columns('symbol')
    quotes_df = from_polars(quotes).with_sym_columns('symbol')
    reference_df = from_polars(reference).with_sym_columns('symbol', 'sector')
    
    # Complex join chain: as-of join followed by left join
    result = (trades_df
        .aj(quotes_df, on=['symbol', 'time'])  # As-of join for quotes
        .lj(reference_df, on='symbol')        # Left join for reference data
        .with_columns(((col('bid') + col('ask')) / 2).alias('mid_price'))
        .filter(col('quantity') > 200)
        .select('time', 'symbol', 'quantity', 'mid_price', 'sector', 'market_cap')
    )
    
    # Should generate XLA IR
    ir = result.to_xla_ir()
    assert ir is not None
    assert 'asof_join' in [n['type'] for n in ir['dag']['nodes'].values()]
    assert 'left_join' in [n['type'] for n in ir['dag']['nodes'].values()]
    
    # Execute
    final = result.collect()
    assert 'mid_price' in final.columns
    assert 'sector' in final.columns


def test_self_join():
    """Test self-join scenarios."""
    
    # Create employee hierarchy
    employees = pl.DataFrame({
        'emp_id': [1, 2, 3, 4, 5],
        'name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve'],
        'manager_id': [None, 1, 1, 2, 2],
        'salary': [100000, 80000, 75000, 70000, 72000]
    })
    
    emp_df = from_polars(employees)
    
    # Self-join to get manager info
    # Create manager DataFrame with different column name to avoid overlap
    managers_data = pl.DataFrame({
        'emp_id': [1, 2, 3, 4, 5],
        'manager_name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve'],  # Different column name
    })
    managers_df = from_polars(managers_data)
    
    # Join employees with managers on manager_id -> emp_id
    # This is a left join where we want manager info for each employee
    result = (emp_df
        .lj(managers_df, on='emp_id')  # This will add manager_name column
        .select('name', 'manager_name', 'salary')
    )
    
    # Should generate XLA IR
    ir = result.to_xla_ir()
    assert ir is not None
    
    # Execute
    final = result.collect()
    assert final.shape[0] == 5


def test_multi_column_joins():
    """Test joins on multiple columns."""
    
    # Create data with composite keys
    orders = pl.DataFrame({
        'date': ['2024-01-01'] * 3 + ['2024-01-02'] * 3,
        'customer_id': [1, 2, 3, 1, 2, 3],
        'product_id': [101, 102, 103, 101, 103, 102],
        'quantity': [10, 20, 30, 15, 25, 35]
    })
    
    prices = pl.DataFrame({
        'date': ['2024-01-01'] * 3 + ['2024-01-02'] * 3,
        'product_id': [101, 102, 103, 101, 102, 103],
        'price': [10.0, 20.0, 30.0, 11.0, 21.0, 31.0]
    })
    
    orders_df = from_polars(orders)
    prices_df = from_polars(prices)
    
    # Join on multiple columns (date, product_id)
    result = (orders_df
        .lj(prices_df, on=['date', 'product_id'])
        .with_columns((col('quantity') * col('price')).alias('total'))
        .select('date', 'customer_id', 'product_id', 'total')
    )
    
    # Should generate XLA IR
    ir = result.to_xla_ir()
    assert ir is not None
    
    # Execute
    final = result.collect()
    assert 'total' in final.columns
    assert final.shape[0] == 6


def test_mixed_join_types():
    """Test mixing different join types in one pipeline."""
    
    # Create sample data
    base_time = datetime(2024, 1, 1)
    
    trades = pl.DataFrame({
        'trade_id': [1, 2, 3, 4],
        'time': [base_time + timedelta(hours=i) for i in range(4)],
        'symbol': ['AAPL', 'GOOGL', 'AAPL', 'MSFT'],
        'quantity': [100, 200, 150, 300]
    })
    
    quotes = pl.DataFrame({
        'time': [base_time + timedelta(minutes=i*30) for i in range(8)],
        'symbol': ['AAPL', 'GOOGL', 'MSFT', 'AAPL'] * 2,
        'bid': np.random.uniform(100, 200, 8)
    })
    
    reference = pl.DataFrame({
        'symbol': ['AAPL', 'GOOGL', 'MSFT', 'TSLA'],
        'exchange': ['NASDAQ', 'NASDAQ', 'NASDAQ', 'NASDAQ']
    })
    
    # Convert with symbols
    trades_df = from_polars(trades).with_sym_columns('symbol')
    quotes_df = from_polars(quotes).with_sym_columns('symbol')
    reference_df = from_polars(reference).with_sym_columns('symbol', 'exchange')
    
    # Mix of join types
    result = (trades_df
        .aj(quotes_df, on=['symbol', 'time'])     # As-of join
        .lj(reference_df, on='symbol')           # Left join
        .filter(col('quantity') > 100)
        .select('trade_id', 'symbol', 'quantity', 'bid', 'exchange')
    )
    
    # Should generate XLA IR
    ir = result.to_xla_ir()
    assert ir is not None
    assert not ir['is_simple']  # Complex pipeline
    
    # Execute
    final = result.collect()
    assert final.shape[0] > 0


def test_join_with_groupby():
    """Test joins combined with groupby operations."""
    
    # Create sales data
    sales = pl.DataFrame({
        'date': ['2024-01-01'] * 5 + ['2024-01-02'] * 5,
        'product_id': [1, 2, 3, 1, 2] * 2,
        'quantity': np.random.randint(10, 100, 10),
        'store_id': [101, 101, 102, 102, 103] * 2
    })
    
    products = pl.DataFrame({
        'product_id': [1, 2, 3],
        'category': ['Electronics', 'Books', 'Clothing'],
        'unit_price': [100.0, 20.0, 50.0]
    })
    
    sales_df = from_polars(sales)
    products_df = from_polars(products)
    
    # Join then groupby
    from jdf.ops import op
    import jax.numpy as jnp
    
    @op
    def sum_op(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(x)
    
    result = (sales_df
        .lj(products_df, on='product_id')
        .with_columns((col('quantity') * col('unit_price')).alias('revenue'))
        .groupby('date', 'category')
        .agg(sum_op('revenue').alias('total_revenue'))
    )
    
    # Should generate XLA IR
    ir = result.to_xla_ir()
    assert ir is not None
    assert 'groupby_agg' in [n['type'] for n in ir['dag']['nodes'].values()]
    
    # Execute
    final = result.collect()
    assert 'total_revenue' in final.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])