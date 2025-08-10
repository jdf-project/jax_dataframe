"""Test the north star example: OLS residualization grouped by datetime."""

import pytest
import numpy as np
import polars as pl
import jax
import jax.numpy as jnp
from jdf import from_polars
from jdf.ops import op


def test_north_star_ols_residualization():
    """Test the north star example: df.groupby('datetime').map(residualize(...).alias('residual'))"""
    
    # Create realistic financial data
    np.random.seed(42)
    
    # Generate data for multiple dates and symbols
    dates = []
    symbols = []
    factor1_data = []
    factor2_data = []
    factor3_data = []
    signal_data = []
    
    # Create data for 5 trading days, 100 symbols each
    for day in range(1, 6):
        date_str = f"2024-01-{day:02d}"
        for sym_idx in range(100):
            dates.append(date_str)
            symbols.append(f"SYM_{sym_idx:03d}")
            
            # Generate factor values
            f1 = np.random.randn()
            f2 = np.random.randn()
            f3 = np.random.randn()
            
            factor1_data.append(f1)
            factor2_data.append(f2)
            factor3_data.append(f3)
            
            # Signal is a linear combination of factors plus noise
            # True model: signal = 0.5*f1 + 0.3*f2 - 0.2*f3 + noise
            signal = 0.5 * f1 + 0.3 * f2 - 0.2 * f3 + np.random.randn() * 0.5
            signal_data.append(signal)
    
    # Create Polars DataFrame
    pl_df = pl.DataFrame({
        "datetime": dates,
        "symbol": symbols,
        "factor1": factor1_data,
        "factor2": factor2_data,
        "factor3": factor3_data,
        "signal": signal_data
    })
    
    # Convert to JDF DataFrame
    df = from_polars(pl_df)
    
    # Define the residualize function using @op decorator
    @op
    def residualize(X: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        """Compute OLS residuals: y - X @ beta where beta = (X'X)^-1 X'y"""
        # Add intercept column to X
        n = X.shape[0]
        X_with_intercept = jnp.column_stack([jnp.ones(n), X])
        
        # Compute OLS coefficients
        XtX = X_with_intercept.T @ X_with_intercept
        Xty = X_with_intercept.T @ y
        
        # Solve for beta
        beta = jnp.linalg.solve(XtX, Xty)
        
        # Compute fitted values and residuals
        y_fitted = X_with_intercept @ beta
        residuals = y - y_fitted
        
        return residuals
    
    # Apply the north star example using .over() pattern
    result = df.with_columns([
        residualize(["factor1", "factor2", "factor3"], "signal").over("datetime").alias("residual")
    ]).collect()
    
    # Verify the results
    assert "residual" in result.columns
    assert result.shape[0] == pl_df.shape[0]  # Same number of rows
    
    # Check that residuals are orthogonal to factors within each date
    for date in result["datetime"].unique():
        date_data = result.filter(pl.col("datetime") == date)
        
        residuals = date_data["residual"].to_numpy()
        f1 = date_data["factor1"].to_numpy()
        f2 = date_data["factor2"].to_numpy()
        f3 = date_data["factor3"].to_numpy()
        
        # Residuals should be orthogonal to each factor (correlation near 0)
        assert abs(np.corrcoef(residuals, f1)[0, 1]) < 0.1
        assert abs(np.corrcoef(residuals, f2)[0, 1]) < 0.1
        assert abs(np.corrcoef(residuals, f3)[0, 1]) < 0.1
        
        # Residuals should have mean close to 0
        assert abs(np.mean(residuals)) < 0.1


def test_multiple_operations_with_residualization():
    """Test applying multiple operations including residualization."""
    
    np.random.seed(123)
    
    # Create test data
    dates = []
    values = []
    factor_data = []
    target_data = []
    
    for day in range(1, 4):  # 3 days
        date_str = f"2024-02-{day:02d}"
        for i in range(50):  # 50 observations per day
            dates.append(date_str)
            
            # Create correlated data
            factor = np.random.randn()
            target = 0.7 * factor + np.random.randn() * 0.3
            value = np.random.randn() * 2 + 10
            
            factor_data.append(factor)
            target_data.append(target)
            values.append(value)
    
    pl_df = pl.DataFrame({
        "datetime": dates,
        "factor": factor_data,
        "target": target_data,
        "value": values
    })
    
    df = from_polars(pl_df)
    
    # Define operations
    @op
    def simple_residualize(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        """Simple univariate regression residuals."""
        # Add intercept
        n = len(x)
        X = jnp.column_stack([jnp.ones(n), x])
        
        # OLS
        beta = jnp.linalg.solve(X.T @ X, X.T @ y)
        y_fitted = X @ beta
        
        return y - y_fitted
    
    @op
    def zscore(x: jnp.ndarray) -> jnp.ndarray:
        """Standardize to zero mean and unit variance."""
        return (x - jnp.mean(x)) / (jnp.std(x) + 1e-8)
    
    # Apply multiple operations using .over() pattern
    result = df.with_columns([
        simple_residualize("factor", "target").over("datetime").alias("target_residual"),
        zscore("value").over("datetime").alias("value_z")
    ]).collect()
    
    # Check both operations were applied
    assert "target_residual" in result.columns
    assert "value_z" in result.columns
    
    # Verify residuals are uncorrelated with factor
    for date in result["datetime"].unique():
        date_data = result.filter(pl.col("datetime") == date)
        
        residuals = date_data["target_residual"].to_numpy()
        factors = date_data["factor"].to_numpy()
        
        # Should be uncorrelated after residualization
        corr = np.corrcoef(residuals, factors)[0, 1]
        assert abs(corr) < 0.05
        
        # Z-scores should have mean 0 and std 1
        z_scores = date_data["value_z"].to_numpy()
        assert abs(np.mean(z_scores)) < 0.01
        assert abs(np.std(z_scores) - 1.0) < 0.01


def test_traceable_operations():
    """Test that operations maintain traceability for JAX compilation."""
    
    # Create minimal test data
    pl_df = pl.DataFrame({
        "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
        "x": [1.0, 2.0, 3.0, 4.0],
        "y": [2.0, 4.0, 6.0, 8.0]
    })
    
    df = from_polars(pl_df)
    
    @op
    def custom_transform(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
        """Custom transformation that should be traceable."""
        return jnp.sqrt(a**2 + b**2)
    
    # This operation should maintain full JAX traceability
    result_df = df.with_columns([
        custom_transform("x", "y").over("date").alias("magnitude")
    ])
    
    # The operation should be traceable (stored in the operation graph)
    operations = result_df._collect_all_operations()
    assert len(operations) > 0
    
    # Collect and verify results
    result = result_df.collect()
    assert "magnitude" in result.columns
    
    # Check computed values
    expected = [np.sqrt(1**2 + 2**2), np.sqrt(2**2 + 4**2), 
                np.sqrt(3**2 + 6**2), np.sqrt(4**2 + 8**2)]
    
    np.testing.assert_allclose(
        result["magnitude"].to_numpy(),
        expected,
        rtol=1e-5
    )


def test_jax_function_traceability():
    """Test that our JAX functions wrapped with @op are traceable."""
    
    @op 
    def ols_residuals(X: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        """OLS residuals - should be JIT compilable."""
        beta = jnp.linalg.solve(X.T @ X, X.T @ y)
        return y - X @ beta
    
    # The @op decorator creates a factory function
    # We can access the underlying JAX function via _jax_func
    jax_func = ols_residuals._jax_func
    
    # Test that the function can be JIT compiled
    n_samples = 10
    n_features = 3
    X = jnp.array(np.random.randn(n_samples, n_features))
    y = jnp.array(np.random.randn(n_samples))
    
    # JIT compile the function
    jit_func = jax.jit(jax_func.func)
    
    # Test execution
    residuals_normal = jax_func.func(X, y)
    residuals_jit = jit_func(X, y)
    assert jnp.allclose(residuals_normal, residuals_jit)
    
    # Test that we can get the JAX computation graph
    traced = jax.make_jaxpr(jax_func.func)(X, y)
    assert traced is not None
    assert hasattr(traced, 'jaxpr')


def test_vmap_compatibility():
    """Test that @op functions can be vmapped for efficient batch processing."""
    
    @op
    def normalize(x: jnp.ndarray) -> jnp.ndarray:
        """Normalize array to [0, 1] range."""
        min_val = jnp.min(x)
        max_val = jnp.max(x)
        return (x - min_val) / (max_val - min_val + 1e-8)
    
    # Access the underlying JAX function
    jax_func = normalize._jax_func.func
    
    # Create batched data
    n_groups = 5
    n_samples = 10
    data = jnp.array(np.random.randn(n_groups, n_samples))
    
    # Use vmap to apply to all groups
    vmapped_func = jax.vmap(jax_func)
    normalized_all = vmapped_func(data)
    
    # Verify shape
    assert normalized_all.shape == (n_groups, n_samples)
    
    # Verify each group is normalized to [0, 1]
    for i in range(n_groups):
        assert jnp.min(normalized_all[i]) >= -1e-6
        assert jnp.max(normalized_all[i]) <= 1 + 1e-6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])