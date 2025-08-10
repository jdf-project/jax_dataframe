"""Tests for incremental optimization analyzer."""

import pytest
import jax.numpy as jnp
from jdf.incremental_analyzer import (
    RollingIncrementalAnalyzer,
    IncrementalPattern,
    can_optimize_incrementally,
    get_incremental_strategy
)
from jdf.ops import op


def test_analyze_sum_pattern():
    """Test detection of sum pattern."""
    @op
    def my_sum(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(x)
    
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(my_sum)
    
    assert strategy.pattern == IncrementalPattern.SUM
    assert strategy.init_func is not None
    assert strategy.update_func is not None
    assert strategy.remove_func is not None
    assert strategy.finalize_func is not None


def test_analyze_mean_pattern():
    """Test detection of mean pattern."""
    @op
    def my_mean(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.mean(x)
    
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(my_mean)
    
    assert strategy.pattern == IncrementalPattern.MEAN
    assert strategy.state_size == 2  # Mean needs sum and count


def test_analyze_min_pattern():
    """Test detection of min pattern."""
    @op
    def my_min(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.min(x)
    
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(my_min)
    
    assert strategy.pattern == IncrementalPattern.MIN
    assert strategy.update_func is not None
    assert strategy.remove_func is None  # Min can't efficiently remove


def test_analyze_max_pattern():
    """Test detection of max pattern."""
    @op
    def my_max(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.max(x)
    
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(my_max)
    
    assert strategy.pattern == IncrementalPattern.MAX


def test_analyze_product_pattern():
    """Test detection of product pattern."""
    @op
    def my_prod(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.prod(x)
    
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(my_prod)
    
    assert strategy.pattern == IncrementalPattern.PRODUCT


def test_analyze_variance_pattern():
    """Test detection of variance pattern."""
    @op
    def my_var(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.var(x)
    
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(my_var)
    
    assert strategy.pattern == IncrementalPattern.VARIANCE
    assert strategy.state_size == 3  # Welford's algorithm needs 3 state variables


def test_analyze_std_pattern():
    """Test detection of standard deviation pattern."""
    @op
    def my_std(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.std(x)
    
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(my_std)
    
    assert strategy.pattern == IncrementalPattern.VARIANCE  # Std uses variance internally


def test_analyze_custom_sum_pattern():
    """Test detection of custom sum implementation."""
    @op
    def custom_sum(x: jnp.ndarray) -> jnp.ndarray:
        return sum(x) / len(x)  # This is actually mean
    
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(custom_sum)
    
    assert strategy.pattern == IncrementalPattern.MEAN


def test_analyze_cumulative_loop():
    """Test detection of cumulative loop pattern."""
    @op
    def cumulative_custom(x: jnp.ndarray) -> jnp.ndarray:
        result = 0
        for val in x:
            result += val * 2
        return result
    
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(cumulative_custom)
    
    assert strategy.pattern == IncrementalPattern.CUSTOM


def test_analyze_non_incrementable():
    """Test detection of non-incrementable patterns."""
    @op
    def complex_func(x: jnp.ndarray) -> jnp.ndarray:
        # Complex operation that can't be incremental
        sorted_x = jnp.sort(x)
        median = sorted_x[len(sorted_x) // 2]
        return median * jnp.sin(jnp.sum(x))
    
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(complex_func)
    
    assert strategy.pattern == IncrementalPattern.NOT_INCREMENTABLE


def test_can_optimize_incrementally():
    """Test helper function for checking incrementability."""
    @op
    def incrementable(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(x)
    
    @op
    def not_incrementable(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.median(x)  # Median is not incrementable
    
    assert can_optimize_incrementally(incrementable) == True
    assert can_optimize_incrementally(not_incrementable) == False


def test_incremental_sum_execution():
    """Test that incremental sum strategy works correctly."""
    @op
    def my_sum(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(x)
    
    strategy = get_incremental_strategy(my_sum)
    
    # Initialize state
    state = strategy.init_func()
    
    # Add values incrementally
    state = strategy.update_func(state, 5)
    state = strategy.update_func(state, 10)
    state = strategy.update_func(state, 15)
    
    # Get result
    result = strategy.finalize_func(state)
    assert result == 30
    
    # Remove a value (for sliding window)
    state = strategy.remove_func(state, 5)
    result = strategy.finalize_func(state)
    assert result == 25


def test_incremental_mean_execution():
    """Test that incremental mean strategy works correctly."""
    @op
    def my_mean(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.mean(x)
    
    strategy = get_incremental_strategy(my_mean)
    
    # Initialize state (sum, count)
    state = strategy.init_func()
    
    # Add values incrementally
    state = strategy.update_func(state, 10)
    state = strategy.update_func(state, 20)
    state = strategy.update_func(state, 30)
    
    # Get result
    result = strategy.finalize_func(state)
    assert result == 20  # Mean of [10, 20, 30]
    
    # Remove a value
    state = strategy.remove_func(state, 10)
    result = strategy.finalize_func(state)
    assert result == 25  # Mean of [20, 30]


def test_incremental_max_execution():
    """Test that incremental max strategy works correctly."""
    @op  
    def my_max(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.max(x)
    
    strategy = get_incremental_strategy(my_max)
    
    # Initialize state
    state = strategy.init_func()
    
    # Add values incrementally
    state = strategy.update_func(state, 5)
    state = strategy.update_func(state, 10)
    state = strategy.update_func(state, 3)
    
    # Get result
    result = strategy.finalize_func(state)
    assert result == 10


def test_incremental_variance_execution():
    """Test that incremental variance strategy works correctly."""
    @op
    def my_var(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.var(x)
    
    strategy = get_incremental_strategy(my_var)
    
    # Initialize state
    state = strategy.init_func()
    
    # Add values incrementally (Welford's algorithm)
    values = [2, 4, 6, 8]
    for val in values:
        state = strategy.update_func(state, val)
    
    # Get result
    result = strategy.finalize_func(state)
    
    # Compute expected variance
    import numpy as np
    expected = np.var([2, 4, 6, 8], ddof=1)  # Sample variance
    
    # Check within tolerance
    assert abs(result - expected) < 0.01