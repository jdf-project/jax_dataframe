"""Test UDF functionality with traceability and the north star example."""

import pytest
import numpy as np
import polars as pl
import jax
import jax.numpy as jnp
from jdf import from_polars
from jdf.traceable import traceable, TraceableFunction
from jdf.ops import op

# Define test functions locally
@traceable("residualize")
def residualize_jax(X: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Compute residuals from linear regression."""
    XtX = X.T @ X
    Xty = X.T @ y
    beta = jnp.linalg.solve(XtX, Xty)
    return y - X @ beta

@traceable("zscore")
def zscore_jax(x: jnp.ndarray) -> jnp.ndarray:
    """Compute z-scores using JAX."""
    mean = jnp.mean(x)
    std = jnp.std(x)
    return (x - mean) / (std + 1e-8)


def test_traceable_function():
    """Test that functions can be made traceable."""
    
    @traceable("my_matmul")
    def matmul(A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        return A @ B
    
    # Should be a TraceableFunction
    assert isinstance(matmul, TraceableFunction)
    
    # Test that it can be called
    A = jnp.ones((3, 4))
    B = jnp.ones((4, 5))
    
    # Test direct call
    result = matmul(A, B)
    assert result.shape == (3, 5)
    
    # Test compilation
    compiled = matmul.compile()
    result = compiled(A, B)
    assert result.shape == (3, 5)


def test_pure_jax_validation():
    """Test that non-pure JAX functions are rejected."""
    
    # This function uses Python control flow - should be rejected
    def bad_func(x):
        if x[0] > 0:  # Python if based on data value
            return x * 2
        else:
            return x * 3
    
    # Should raise error when trying to make it traceable
    with pytest.raises(ValueError, match="not a pure JAX function"):
        traceable("bad_func")(bad_func)
    
    # This function is okay - uses JAX control flow
    @traceable("good_func")
    def good_func(x):
        return jax.lax.cond(
            x[0] > 0,
            lambda x: x * 2,
            lambda x: x * 3,
            x
        )
    
    # Should work fine
    assert isinstance(good_func, TraceableFunction)


def test_north_star_with_udf():
    """Test the north star example using UDF system."""
    # No longer need jdf.udf import
    
    # Create test data
    np.random.seed(42)
    n_minutes = 5
    n_symbols = 10
    n_rows = n_minutes * n_symbols
    
    # Create datetime using polars datetime range
    import datetime
    base_time = datetime.datetime(2024, 1, 1, 9, 30)
    datetimes = []
    for i in range(n_minutes):
        time = base_time + datetime.timedelta(minutes=i)
        datetimes.extend([time] * n_symbols)
    symbols = np.tile([f"SYM_{i}" for i in range(n_symbols)], n_minutes)
    
    # Create factors and signal
    factor1 = np.random.randn(n_rows)
    factor2 = np.random.randn(n_rows)
    factor3 = np.random.randn(n_rows)
    
    # Signal is linear combination of factors plus noise
    signal = 0.5 * factor1 + 0.3 * factor2 - 0.2 * factor3 + np.random.randn(n_rows) * 0.1
    
    pl_df = pl.DataFrame({
        "datetime": datetimes,
        "symbol": symbols,
        "factor1": factor1,
        "factor2": factor2,
        "factor3": factor3,
        "signal": signal
    })
    
    # Convert to JDF
    jdf = from_polars(pl_df)
    
    # Apply residualization grouped by datetime using @op
    @op
    def residualize_op(X: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        """Residualize signal against factors."""
        XtX = X.T @ X
        Xty = X.T @ y
        beta = jnp.linalg.solve(XtX, Xty)
        return y - X @ beta
    
    result_df = jdf.with_columns([
        residualize_op(["factor1", "factor2", "factor3"], "signal").over("datetime").alias("residual")
    ])
    
    # Check that we can explain the plan
    plan = result_df.explain()
    # No longer checking for GroupByMap since it's been removed
    
    # Collect the result
    result = result_df.collect()
    
    # Verify results
    assert "residual" in result.columns
    assert result.shape[0] == n_rows
    
    # Check that residuals are small (since signal was mostly explained by factors)
    residuals = result["residual"].to_numpy()
    assert np.abs(np.mean(residuals)) < 0.1  # Mean should be near zero
    assert np.std(residuals) < 0.5  # Std should be small


def test_ir_generation():
    """Test that @op functions can be used with StableHLO generation."""
    
    # Create a simple DataFrame
    pl_df = pl.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0, 5.0],
        "b": [10.0, 20.0, 30.0, 40.0, 50.0]
    })
    
    jdf = from_polars(pl_df)
    
    # Define an @op function
    @op
    def custom_transform(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        return x * 2 + y
    
    # Build operations using @op
    result = jdf.with_columns(
        custom_transform("a", "b").alias("result")
    )
    
    # Check that operations are tracked
    ops = result._collect_all_operations()
    assert len(ops) > 0
    
    # Test collection works
    collected = result.collect()
    assert "result" in collected.columns
    assert collected["result"].to_list() == [12.0, 24.0, 36.0, 48.0, 60.0]


def test_vmap_optimization():
    """Test that we can use vmap for efficient grouped operations."""
    
    @traceable("group_zscore")
    def compute_zscore(x: jnp.ndarray) -> jnp.ndarray:
        """Compute z-score for a group."""
        mean = jnp.mean(x)
        std = jnp.std(x)
        return (x - mean) / (std + 1e-8)
    
    # Create data with multiple groups of same size
    n_groups = 10
    group_size = 100
    data = []
    
    for i in range(n_groups):
        group_data = np.random.randn(group_size) * (i + 1) + i * 10
        data.extend(group_data)
    
    groups = np.repeat(np.arange(n_groups), group_size)
    
    # Stack data for vmap
    data_array = jnp.array(data)
    reshaped = data_array.reshape(n_groups, group_size)
    
    # Apply using vmap (processes all groups in parallel)
    vmap_zscore = jax.vmap(compute_zscore)
    results = vmap_zscore(reshaped)
    
    # Verify results
    assert results.shape == (n_groups, group_size)
    
    # Each group should have mean ~0 and std ~1
    for i in range(n_groups):
        group_result = results[i]
        assert np.abs(np.mean(group_result)) < 0.01
        assert np.abs(np.std(group_result) - 1.0) < 0.01


def test_grad_through_udf():
    """Test that we can compute gradients through UDFs."""
    
    @traceable("squared_loss")
    def squared_loss(predictions: jnp.ndarray, targets: jnp.ndarray) -> float:
        """Compute mean squared error."""
        return jnp.mean((predictions - targets) ** 2)
    
    # Create sample data
    X = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y = jnp.array([1.0, 2.0, 3.0])
    
    def loss_fn(beta):
        predictions = X @ beta
        return squared_loss(predictions, y)
    
    # Compute gradient
    grad_fn = jax.grad(loss_fn)
    beta = jnp.array([0.1, 0.2])
    gradient = grad_fn(beta)
    
    # Gradient should be non-zero
    assert not jnp.allclose(gradient, 0)
    
    # Verify gradient is correct shape
    assert gradient.shape == beta.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v"])