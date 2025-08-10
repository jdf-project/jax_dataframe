"""Tests for DataFrame functionality."""

import pytest
import polars as pl
from jdf import col, from_polars, from_schema, Schema

def test_dataframe_creation_from_polars_dict():
    """Test creating a DataFrame from Polars created from dict."""
    pl_df = pl.DataFrame({
        "a": [1, 2, 3],
        "b": [4, 5, 6]
    })
    df = from_polars(pl_df)
    # DataFrame is lazy, so check it was created
    assert df is not None
    assert df.schema is not None
    
    # Collect to verify data
    result = df.collect()
    assert result.shape == (3, 2)
    assert result.columns == ["a", "b"]

def test_dataframe_creation_from_polars():
    """Test creating a DataFrame from Polars."""
    pl_df = pl.DataFrame({
        "x": [1, 2, 3],
        "y": [4, 5, 6]
    })
    df = from_polars(pl_df)
    result = df.collect()
    assert result.shape == (3, 2)
    assert result.columns == ["x", "y"]

def test_dataframe_creation_from_schema():
    """Test creating a DataFrame from schema only."""
    schema = Schema(
        columns=["a", "b", "c"],
        dtypes={"a": int, "b": float, "c": str}
    )
    df = from_schema(schema, name="test_df")
    
    # Should have dependencies
    assert df.get_dependencies() == {"test_df"}
    
    # Should require data to collect
    with pytest.raises(ValueError, match="requires data"):
        df.collect()
    
    # Collect with data
    data = {
        "test_df": pl.DataFrame({
            "a": [1, 2, 3],
            "b": [1.0, 2.0, 3.0],
            "c": ["x", "y", "z"]
        })
    }
    result = df.collect(data=data)
    assert result.shape == (3, 3)

def test_select():
    """Test select operation."""
    pl_df = pl.DataFrame({
        "a": [1, 2, 3],
        "b": [4, 5, 6],
        "c": [7, 8, 9]
    })
    df = from_polars(pl_df)
    result = df.select("a", "b").collect()
    assert result.columns == ["a", "b"]
    assert result.shape == (3, 2)

def test_filter():
    """Test filter operation."""
    pl_df = pl.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": [10, 20, 30, 40, 50]
    })
    df = from_polars(pl_df)
    result = df.filter(col("a") > 2).collect()
    assert result.shape[0] == 3
    assert result["a"].to_list() == [3, 4, 5]

def test_with_columns():
    """Test with_columns operation."""
    pl_df = pl.DataFrame({
        "a": [1, 2, 3],
        "b": [4, 5, 6]
    })
    df = from_polars(pl_df)
    result = df.with_columns(
        c=col("a") + col("b"),
        d=col("a") * 2
    ).collect()
    
    assert "c" in result.columns
    assert "d" in result.columns
    assert result["c"].to_list() == [5, 7, 9]
    assert result["d"].to_list() == [2, 4, 6]

def test_chained_operations():
    """Test chaining multiple operations."""
    pl_df = pl.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": [10, 20, 30, 40, 50]
    })
    df = from_polars(pl_df)
    
    result = (
        df
        .filter(col("a") > 2)
        .select("a", "b")
        .with_columns(c=col("a") + col("b"))
        .collect()
    )
    
    assert result.shape == (3, 3)
    assert result.columns == ["a", "b", "c"]
    assert result["c"].to_list() == [33, 44, 55]

def test_explain():
    """Test query plan explanation."""
    pl_df = pl.DataFrame({"a": [1, 2, 3]})
    df = from_polars(pl_df)
    lazy = df.filter(col("a") > 1).select("a")
    
    plan = lazy.explain()
    assert "Filter" in plan
    assert "Select" in plan

def test_dependency_tracking():
    """Test that dependencies are tracked correctly."""
    # Create schema-only DataFrames
    df1 = from_schema(
        Schema(columns=["a"], dtypes={"a": int}),
        name="df1"
    )
    df2 = from_schema(
        Schema(columns=["b"], dtypes={"b": int}),
        name="df2"
    )
    
    # Operations should preserve dependencies
    df1_filtered = df1.filter(col("a") > 0)
    assert df1_filtered.get_dependencies() == {"df1"}
    
    # Collect with missing data should fail
    with pytest.raises(ValueError, match="Missing data"):
        df1_filtered.collect(data={"df2": pl.DataFrame({"b": [1, 2]})})
    
    # Collect with correct data should work
    result = df1_filtered.collect(data={
        "df1": pl.DataFrame({"a": [1, 2, 3]})
    })
    assert result is not None

if __name__ == "__main__":
    pytest.main([__file__])