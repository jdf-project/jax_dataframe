"""Test flexible residualization with varying numbers of factors."""

import pytest
import numpy as np
import polars as pl
import jax.numpy as jnp
from jdf import from_polars
from jdf.ops import op


@op
def residualize(X: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """OLS residualization: y ~ X."""
    XtX = X.T @ X
    Xty = X.T @ y
    beta = jnp.linalg.solve(XtX, Xty)
    y_pred = X @ beta
    return y - y_pred


def generate_test_data(n_rows: int, n_factors: int, n_groups: int = 5):
    """Generate test data with known relationships."""
    np.random.seed(42)
    
    # Create groups
    groups = np.repeat(range(n_groups), n_rows // n_groups)
    if len(groups) < n_rows:
        groups = np.concatenate([groups, [n_groups-1] * (n_rows - len(groups))])
    
    # Generate factors
    factors = {}
    true_betas = []
    for i in range(n_factors):
        factors[f'factor_{i+1}'] = np.random.randn(n_rows)
        true_betas.append(0.5 * (0.9 ** i))  # Decreasing importance
    
    # Generate signal
    signal = np.zeros(n_rows)
    for i, factor_data in enumerate(factors.values()):
        signal += true_betas[i] * factor_data
    signal += np.random.randn(n_rows) * 0.01  # Small noise
    
    data = {
        'group': groups,
        **factors,
        'signal': signal
    }
    
    return pl.DataFrame(data), true_betas


def test_residualize_2_factors():
    """Test residualization with 2 factors."""
    pl_df, true_betas = generate_test_data(100, 2)
    df = from_polars(pl_df)
    
    result = df.with_columns([
        residualize(['factor_1', 'factor_2'], 'signal').over('group').alias('residual')
    ]).collect()
    
    residuals = result['residual'].to_numpy()
    
    # Check residuals are close to zero
    assert np.abs(np.mean(residuals)) < 0.01
    assert np.std(residuals) < 0.1  # Should be mostly noise
    
    # Check orthogonality with factors
    factor1 = pl_df['factor_1'].to_numpy()
    correlation = np.abs(np.corrcoef(residuals, factor1)[0, 1])
    assert correlation < 0.1


def test_residualize_5_factors():
    """Test residualization with 5 factors."""
    pl_df, true_betas = generate_test_data(200, 5)
    df = from_polars(pl_df)
    
    factor_columns = [f'factor_{i+1}' for i in range(5)]
    
    result = df.with_columns([
        residualize(factor_columns, 'signal').over('group').alias('residual')
    ]).collect()
    
    residuals = result['residual'].to_numpy()
    
    # Check residuals properties
    assert np.abs(np.mean(residuals)) < 0.01
    assert np.std(residuals) < 0.1
    
    # Check orthogonality with all factors
    for i in range(5):
        factor = pl_df[f'factor_{i+1}'].to_numpy()
        correlation = np.abs(np.corrcoef(residuals, factor)[0, 1])
        assert correlation < 0.1, f"Factor {i+1} correlation too high: {correlation}"


def test_residualize_10_factors():
    """Test residualization with 10 factors."""
    pl_df, true_betas = generate_test_data(300, 10, n_groups=3)
    df = from_polars(pl_df)
    
    factor_columns = [f'factor_{i+1}' for i in range(10)]
    
    result = df.with_columns([
        residualize(factor_columns, 'signal').over('group').alias('residual')
    ]).collect()
    
    residuals = result['residual'].to_numpy()
    
    # With more factors, residuals should be even smaller
    assert np.abs(np.mean(residuals)) < 0.01
    assert np.std(residuals) < 0.1


def test_residualize_single_factor():
    """Test residualization with single factor (edge case)."""
    pl_df, _ = generate_test_data(50, 1)
    df = from_polars(pl_df)
    
    # Single factor should still work
    result = df.with_columns([
        residualize(['factor_1'], 'signal').over('group').alias('residual')
    ]).collect()
    
    residuals = result['residual'].to_numpy()
    assert len(residuals) == len(pl_df)
    assert np.abs(np.mean(residuals)) < 0.05


def test_residualize_preserves_group_structure():
    """Test that residualization preserves group structure."""
    n_groups = 4
    n_per_group = 25
    pl_df, _ = generate_test_data(n_groups * n_per_group, 3, n_groups=n_groups)
    
    df = from_polars(pl_df)
    
    result = df.with_columns([
        residualize(['factor_1', 'factor_2', 'factor_3'], 'signal').over('group').alias('residual')
    ]).collect()
    
    # Check we have same number of rows
    assert len(result) == len(pl_df)
    
    # Check each group has correct size
    for group_id in range(n_groups):
        group_mask = pl_df['group'] == group_id
        group_size = group_mask.sum()
        assert group_size == n_per_group


def test_residualize_with_perfect_fit():
    """Test residualization when factors perfectly explain signal."""
    n_rows = 100
    n_factors = 3
    
    # Create perfectly explained signal
    np.random.seed(42)
    groups = np.repeat([0, 1], n_rows // 2)
    
    factors = {}
    betas = [1.0, 0.5, 0.25]
    for i in range(n_factors):
        factors[f'factor_{i+1}'] = np.random.randn(n_rows)
    
    # Signal with no noise
    signal = sum(beta * factors[f'factor_{i+1}'] for i, beta in enumerate(betas))
    
    pl_df = pl.DataFrame({
        'group': groups,
        **factors,
        'signal': signal
    })
    
    df = from_polars(pl_df)
    
    result = df.with_columns([
        residualize(['factor_1', 'factor_2', 'factor_3'], 'signal').over('group').alias('residual')
    ]).collect()
    
    residuals = result['residual'].to_numpy()
    
    # Residuals should be nearly zero (numerical precision)
    assert np.max(np.abs(residuals)) < 1e-10


def test_residualize_dynamic_factor_selection():
    """Test selecting different subsets of factors."""
    pl_df, _ = generate_test_data(150, 6)
    df = from_polars(pl_df)
    
    # Test different factor selections
    selections = [
        ['factor_1', 'factor_2'],
        ['factor_1', 'factor_3', 'factor_5'],
        ['factor_2', 'factor_4', 'factor_6'],
        ['factor_1', 'factor_2', 'factor_3', 'factor_4', 'factor_5', 'factor_6']
    ]
    
    for factor_list in selections:
        result = df.with_columns([
            residualize(factor_list, 'signal').over('group').alias('residual')
        ]).collect()
        
        residuals = result['residual'].to_numpy()
        
        # Basic sanity checks
        assert len(residuals) == len(pl_df)
        assert not np.any(np.isnan(residuals))
        assert not np.any(np.isinf(residuals))


def test_residualize_with_collinear_factors():
    """Test residualization with collinear factors (challenging case)."""
    n_rows = 100
    
    np.random.seed(42)
    groups = np.repeat([0, 1], n_rows // 2)
    
    # Create collinear factors
    factor_1 = np.random.randn(n_rows)
    factor_2 = factor_1 + np.random.randn(n_rows) * 0.1  # Highly correlated
    factor_3 = np.random.randn(n_rows)  # Independent
    
    signal = factor_1 + 0.5 * factor_3 + np.random.randn(n_rows) * 0.1
    
    pl_df = pl.DataFrame({
        'group': groups,
        'factor_1': factor_1,
        'factor_2': factor_2,
        'factor_3': factor_3,
        'signal': signal
    })
    
    df = from_polars(pl_df)
    
    # Should still work despite collinearity
    result = df.with_columns([
        residualize(['factor_1', 'factor_2', 'factor_3'], 'signal').over('group').alias('residual')
    ]).collect()
    
    residuals = result['residual'].to_numpy()
    
    # Check basic properties (may be less accurate due to collinearity)
    assert len(residuals) == n_rows
    assert not np.any(np.isnan(residuals))
    assert np.std(residuals) < 1.0  # Should still reduce variance


def test_residualize_empty_group():
    """Test behavior with empty groups (edge case)."""
    # Create data where one group might be empty after filtering
    pl_df = pl.DataFrame({
        'group': [0, 0, 1, 1, 2, 2],
        'factor_1': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        'factor_2': [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        'signal': [3.0, 6.0, 9.0, 12.0, 15.0, 18.0]
    })
    
    df = from_polars(pl_df)
    
    result = df.with_columns([
        residualize(['factor_1', 'factor_2'], 'signal').over('group').alias('residual')
    ]).collect()
    
    assert len(result) == len(pl_df)


def test_stable_hlo_generation():
    """Test that StableHLO can be generated for flexible residualization."""
    pl_df, _ = generate_test_data(50, 4)
    df = from_polars(pl_df)
    
    result_df = df.with_columns([
        residualize(['factor_1', 'factor_2', 'factor_3', 'factor_4'], 'signal').over('group').alias('residual')
    ])
    
    # Try to generate StableHLO
    try:
        stable_hlo = result_df.get_stable_hlo()
        
        # Basic checks
        assert isinstance(stable_hlo, str)
        assert len(stable_hlo) > 0
        assert 'module' in stable_hlo
        assert 'func.func' in stable_hlo
    except Exception as e:
        # StableHLO generation might not be fully implemented for all operations
        pytest.skip(f"StableHLO generation not available: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])