"""Test streaming pattern detection for all Polars-equivalent functions.

This module tests that the framework correctly detects streamable patterns
in user-defined functions, enabling automatic O(n) optimization.
"""

import pytest
import jax.numpy as jnp
from jdf.ops import op
from jdf.incremental_analyzer import RollingIncrementalAnalyzer, IncrementalPattern


class TestPatternDetection:
    """Test automatic pattern detection for streaming operations."""
    
    def setup_method(self):
        """Set up analyzer for each test."""
        self.analyzer = RollingIncrementalAnalyzer()
    
    def test_sum_pattern_detection(self):
        """Test detection of sum patterns."""
        @op
        def sum_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nansum(x)])
        
        strategy = self.analyzer.analyze(sum_func)
        assert strategy.pattern == IncrementalPattern.SUM
        
        # Also test without nan handling
        @op
        def sum_func2(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.sum(x)])
        
        strategy = self.analyzer.analyze(sum_func2)
        assert strategy.pattern == IncrementalPattern.SUM
    
    def test_mean_pattern_detection(self):
        """Test detection of mean patterns."""
        @op
        def mean_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanmean(x)])
        
        strategy = self.analyzer.analyze(mean_func)
        assert strategy.pattern == IncrementalPattern.MEAN
        
        # Test alternative mean pattern
        @op
        def mean_func2(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.mean(x)])
        
        strategy = self.analyzer.analyze(mean_func2)
        assert strategy.pattern == IncrementalPattern.MEAN
    
    def test_count_pattern_detection(self):
        """Test detection of count (non-null) patterns."""
        @op
        def count_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.sum(~jnp.isnan(x))])
        
        strategy = self.analyzer.analyze(count_func)
        assert strategy.pattern == IncrementalPattern.COUNT
    
    def test_min_max_pattern_detection(self):
        """Test detection of min/max patterns."""
        @op
        def min_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanmin(x)])
        
        @op
        def max_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanmax(x)])
        
        min_strategy = self.analyzer.analyze(min_func)
        max_strategy = self.analyzer.analyze(max_func)
        
        assert min_strategy.pattern == IncrementalPattern.MIN
        assert max_strategy.pattern == IncrementalPattern.MAX
    
    def test_variance_std_pattern_detection(self):
        """Test detection of variance and standard deviation patterns."""
        @op
        def var_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanvar(x)])
        
        @op
        def std_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanstd(x)])
        
        var_strategy = self.analyzer.analyze(var_func)
        std_strategy = self.analyzer.analyze(std_func)
        
        assert var_strategy.pattern == IncrementalPattern.VARIANCE
        assert std_strategy.pattern == IncrementalPattern.VARIANCE  # Both use same pattern
    
    def test_first_last_pattern_detection(self):
        """Test detection of first/last element patterns."""
        @op
        def first_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([x[0] if len(x) > 0 else jnp.nan])
        
        @op
        def last_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([x[-1] if len(x) > 0 else jnp.nan])
        
        first_strategy = self.analyzer.analyze(first_func)
        last_strategy = self.analyzer.analyze(last_func)
        
        assert first_strategy.pattern == IncrementalPattern.FIRST
        assert last_strategy.pattern == IncrementalPattern.LAST
    
    def test_null_count_pattern_detection(self):
        """Test detection of null counting patterns."""
        @op
        def null_count_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.sum(jnp.isnan(x))])
        
        strategy = self.analyzer.analyze(null_count_func)
        assert strategy.pattern == IncrementalPattern.NULL_COUNT
    
    def test_arg_min_max_pattern_detection(self):
        """Test detection of argmin/argmax patterns."""
        @op
        def arg_min_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanargmin(x)])
        
        @op
        def arg_max_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanargmax(x)])
        
        arg_min_strategy = self.analyzer.analyze(arg_min_func)
        arg_max_strategy = self.analyzer.analyze(arg_max_func)
        
        assert arg_min_strategy.pattern == IncrementalPattern.ARG_MIN
        assert arg_max_strategy.pattern == IncrementalPattern.ARG_MAX
    
    def test_n_unique_pattern_detection(self):
        """Test detection of unique value counting patterns."""
        @op
        def n_unique_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([len(jnp.unique(x[~jnp.isnan(x)]))])
        
        strategy = self.analyzer.analyze(n_unique_func)
        assert strategy.pattern == IncrementalPattern.N_UNIQUE
    
    def test_product_pattern_detection(self):
        """Test detection of product patterns."""
        @op
        def product_func(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.nanprod(x)])
        
        strategy = self.analyzer.analyze(product_func)
        assert strategy.pattern == IncrementalPattern.PRODUCT
        
        # Also test regular prod
        @op
        def product_func2(x: jnp.ndarray) -> jnp.ndarray:
            return jnp.array([jnp.prod(x)])
        
        strategy = self.analyzer.analyze(product_func2)
        assert strategy.pattern == IncrementalPattern.PRODUCT
    
    def test_non_incrementable_pattern(self):
        """Test that complex functions are marked as not incrementable."""
        @op
        def complex_func(x: jnp.ndarray) -> jnp.ndarray:
            # Complex operation that can't be incremental
            sorted_x = jnp.sort(x)
            median = sorted_x[len(sorted_x) // 2]
            return jnp.array([median * jnp.sin(jnp.sum(x))])
        
        strategy = self.analyzer.analyze(complex_func)
        assert strategy.pattern == IncrementalPattern.NOT_INCREMENTABLE
    
    def test_all_patterns_coverage(self):
        """Verify we have 100% coverage of streamable patterns."""
        # Test each function separately to ensure proper detection
        test_cases = [
            ('sum', IncrementalPattern.SUM, lambda x: jnp.array([jnp.nansum(x)])),
            ('mean', IncrementalPattern.MEAN, lambda x: jnp.array([jnp.nanmean(x)])),
            ('count', IncrementalPattern.COUNT, lambda x: jnp.array([jnp.sum(~jnp.isnan(x))])),
            ('min', IncrementalPattern.MIN, lambda x: jnp.array([jnp.nanmin(x)])),
            ('max', IncrementalPattern.MAX, lambda x: jnp.array([jnp.nanmax(x)])),
            ('std', IncrementalPattern.VARIANCE, lambda x: jnp.array([jnp.nanstd(x)])),
            ('var', IncrementalPattern.VARIANCE, lambda x: jnp.array([jnp.nanvar(x)])),
            ('first', IncrementalPattern.FIRST, lambda x: jnp.array([x[0] if len(x) > 0 else jnp.nan])),
            ('last', IncrementalPattern.LAST, lambda x: jnp.array([x[-1] if len(x) > 0 else jnp.nan])),
            ('null_count', IncrementalPattern.NULL_COUNT, lambda x: jnp.array([jnp.sum(jnp.isnan(x))])),
            ('arg_min', IncrementalPattern.ARG_MIN, lambda x: jnp.array([jnp.nanargmin(x)])),
            ('arg_max', IncrementalPattern.ARG_MAX, lambda x: jnp.array([jnp.nanargmax(x)])),
            ('n_unique', IncrementalPattern.N_UNIQUE, lambda x: jnp.array([len(jnp.unique(x[~jnp.isnan(x)]))])),
            ('product', IncrementalPattern.PRODUCT, lambda x: jnp.array([jnp.nanprod(x)])),
        ]
        
        detected = 0
        for name, expected, func_body in test_cases:
            # Create a new function for each test
            exec_globals = {'jnp': jnp, 'op': op}
            exec_locals = {}
            
            # Create the function dynamically with proper source
            func_code = f"""
@op
def {name}_test(x: jnp.ndarray) -> jnp.ndarray:
    return {func_body.__code__.co_consts[0] if hasattr(func_body, '__code__') else 'jnp.array([jnp.nansum(x)])'}
"""
            
            # For simpler testing, create function directly
            if name == 'sum':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.nansum(x)])
            elif name == 'mean':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.nanmean(x)])
            elif name == 'count':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.sum(~jnp.isnan(x))])
            elif name == 'min':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.nanmin(x)])
            elif name == 'max':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.nanmax(x)])
            elif name == 'std':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.nanstd(x)])
            elif name == 'var':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.nanvar(x)])
            elif name == 'first':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([x[0] if len(x) > 0 else jnp.nan])
            elif name == 'last':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([x[-1] if len(x) > 0 else jnp.nan])
            elif name == 'null_count':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.sum(jnp.isnan(x))])
            elif name == 'arg_min':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.nanargmin(x)])
            elif name == 'arg_max':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.nanargmax(x)])
            elif name == 'n_unique':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([len(jnp.unique(x[~jnp.isnan(x)]))])
            elif name == 'product':
                @op
                def test_func(x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.array([jnp.nanprod(x)])
            
            strategy = self.analyzer.analyze(test_func)
            
            if strategy.pattern == expected:
                detected += 1
            else:
                print(f"Failed to detect {name}: expected {expected}, got {strategy.pattern}")
        
        # Assert 100% detection
        assert detected == len(test_cases), f"Only detected {detected}/{len(test_cases)} patterns"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])