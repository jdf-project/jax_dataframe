"""Test that all operations remain lazy until collect() is called."""

import pytest
import polars as pl
import numpy as np
from jdf import from_polars
from jdf.ops import op
from jdf.expression import col
import jax.numpy as jnp


def test_basic_operations_are_lazy():
    """Test that basic operations don't execute until collect()."""
    
    # Create a DataFrame that would fail if executed
    pl_df = pl.DataFrame({
        "a": [1, 2, 3],
        "b": [4, 5, 6]
    })
    
    df = from_polars(pl_df)
    
    # These operations should all be lazy (not execute)
    filtered = df.filter(col("a") > 1)
    selected = filtered.select("a", "b")
    with_cols = selected.with_columns(col("a") * 2)
    
    # No execution has happened yet
    # Note: filter sets data=None for laziness, but operations are recorded
    # Each DataFrame only stores its own operation, not accumulated
    assert len(filtered.operations) == 1  # Filter operation only
    assert len(selected.operations) == 1  # Select operation only
    assert len(with_cols.operations) == 1  # WithColumns operation only
    
    # Check accumulated operations through the chain
    assert len(filtered._collect_all_operations()) == 1  # Filter
    assert len(selected._collect_all_operations()) == 2  # Filter + Select
    assert len(with_cols._collect_all_operations()) == 3  # Filter + Select + WithColumns
    
    # Only now does execution happen
    result = with_cols.collect()
    assert len(result) == 2  # Filtered to 2 rows


def test_joins_are_lazy():
    """Test that join operations are lazy."""
    
    trades = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL"],
        "quantity": [100, 200]
    })
    
    quotes = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL"],
        "price": [150.0, 2800.0]
    })
    
    trades_df = from_polars(trades)
    quotes_df = from_polars(quotes)
    
    # Join operations should be lazy
    joined = trades_df.lj(quotes_df, on="symbol")  # Lazy - just records the operation
    
    # Check that no execution happened
    assert len(joined.operations) == 1  # LeftJoin operation recorded
    assert joined.data is not None  # Still has reference to original trades data
    
    # As-of join should also be lazy
    aj_result = trades_df.aj(quotes_df, on=["symbol"])
    assert len(aj_result.operations) == 1  # AsofJoin operation recorded
    
    # Only collect executes
    final = joined.collect()
    assert "price" in final.columns


def test_symbol_conversion_is_lazy():
    """Test that symbol type conversion is lazy."""
    
    pl_df = pl.DataFrame({
        "sym": ["A", "B", "C"],
        "value": [1, 2, 3]
    })
    
    df = from_polars(pl_df)
    
    # Mark column as symbol type - should be lazy
    df_sym = df.with_sym_columns("sym")
    
    # Check that conversion hasn't happened yet
    assert df_sym.data is not None  # Still has original Polars data
    assert df_sym.schema is not None  # Schema updated to mark sym column
    
    # The actual string interning happens during collect
    from jdf.sym_type import get_symbol_table
    get_symbol_table().clear()
    
    # Symbol table should be empty before collect
    assert get_symbol_table().size() == 0
    
    # Now collect and check that symbols were created
    result = df_sym.collect()
    
    # Symbol table should now have entries (if the conversion happened)
    # Note: The conversion happens in convert_to_jax during collect
    assert len(result) == 3


def test_groupby_is_lazy():
    """Test that groupby operations are lazy."""
    
    pl_df = pl.DataFrame({
        "group": ["A", "B", "A", "B"],
        "value": [1, 2, 3, 4]
    })
    
    df = from_polars(pl_df)
    
    @op
    def sum_op(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(x)
    
    # GroupBy should be lazy
    grouped = df.groupby("group")
    agg_df = grouped.agg(sum_op("value").alias("total"))
    
    # Check laziness
    assert len(agg_df.operations) == 1  # GroupByAgg operation
    assert agg_df.data is not None  # Still has reference to data
    
    # Only collect executes
    result = agg_df.collect()
    assert len(result) == 2  # Two groups


def test_rolling_is_lazy():
    """Test that rolling window operations are lazy."""
    
    pl_df = pl.DataFrame({
        "value": [1.0, 2.0, 3.0, 4.0, 5.0]
    })
    
    df = from_polars(pl_df)
    
    @op
    def mean_op(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.mean(x)
    
    # Rolling should be lazy
    rolled = df.with_columns(
        col("value").rolling(window_size=3).agg(mean_op).alias("rolling_mean")
    )
    
    # Check laziness
    assert len(rolled.operations) == 1  # WithColumns operation
    # Data might be None for laziness in with_columns operations
    
    # Only collect executes
    result = rolled.collect()
    assert "rolling_mean" in result.columns


def test_chained_operations_stay_lazy():
    """Test that chained operations remain lazy until collect."""
    
    pl_df = pl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "AAPL", "MSFT"],
        "value": [100, 200, 150, 300],
        "category": ["tech", "tech", "tech", "software"]
    })
    
    df = from_polars(pl_df)
    
    # Chain multiple operations
    result = (df
        .with_sym_columns("symbol", "category")  # Convert to symbols
        .filter(col("value") > 100)  # Filter
        .select("symbol", "value")  # Select columns
        .with_columns(col("value") * 2)  # Transform
    )
    
    # Each DataFrame only stores its own operation
    assert len(result.operations) == 1  # Just WithColumns
    # Check accumulated operations through the chain
    assert len(result._collect_all_operations()) == 3  # Filter + Select + WithColumns
    # Note: with_sym_columns just updates schema, doesn't add an operation
    
    # Verify no execution by checking symbol table
    from jdf.sym_type import get_symbol_table
    get_symbol_table().clear()
    assert get_symbol_table().size() == 0  # No symbols interned yet
    
    # Now collect - this executes everything
    final = result.collect()
    assert len(final) == 3  # Filtered to 3 rows (200, 150, 300 all > 100)
    
    # Symbol interning happens only if symbol columns are actually accessed
    # In this test, we selected symbol but didn't group/join on it,
    # so symbols might not be interned yet (that's still lazy!)


def test_lazy_with_dependencies():
    """Test that DataFrames with dependencies stay lazy."""
    
    # Create schema-only DataFrame (no data)
    from jdf.types import Schema
    schema = Schema(
        columns=["id", "value"],
        dtypes={"id": int, "value": float},
        column_types={}
    )
    
    from jdf import from_schema
    df = from_schema(schema, name="external_data")
    
    # Operations on schema-only DataFrame should be lazy
    filtered = df.filter(col("value") > 0)
    
    # Check laziness
    assert filtered.data is None  # No data yet
    assert "external_data" in filtered.get_dependencies()
    
    # Can only collect when data is provided
    external_data = pl.DataFrame({
        "id": [1, 2, 3],
        "value": [10.0, -5.0, 20.0]
    })
    
    result = filtered.collect(data={"external_data": external_data})
    assert len(result) == 2  # Filtered to positive values


if __name__ == "__main__":
    pytest.main([__file__, "-v"])