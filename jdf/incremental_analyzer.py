"""Incremental optimization analyzer for rolling and cumulative operations.

This module analyzes UDFs to determine if they can be computed incrementally,
converting O(n) sliding window operations to O(1) updates.
"""

from __future__ import annotations
import ast
import inspect
from typing import Optional, Tuple, Dict, Any, Callable
from dataclasses import dataclass
from enum import Enum
import jax.numpy as jnp


class IncrementalPattern(Enum):
    """Patterns that can be optimized incrementally."""
    SUM = "sum"
    MEAN = "mean"
    VARIANCE = "variance"
    MIN = "min"
    MAX = "max"
    COUNT = "count"
    PRODUCT = "product"
    CUSTOM = "custom"
    NOT_INCREMENTABLE = "not_incrementable"


@dataclass
class IncrementalStrategy:
    """Strategy for incremental computation of a UDF."""
    pattern: IncrementalPattern
    init_func: Optional[Callable] = None  # Initialize state
    update_func: Optional[Callable] = None  # Add new value
    remove_func: Optional[Callable] = None  # Remove old value (for sliding windows)
    finalize_func: Optional[Callable] = None  # Compute final result from state
    state_size: int = 1  # Number of state variables needed


class RollingIncrementalAnalyzer:
    """Analyze UDFs to determine if they can be computed incrementally.
    
    This analyzer inspects the AST of user-defined functions to identify
    patterns that can be optimized for incremental computation in rolling
    and cumulative contexts.
    """
    
    def analyze(self, func: Callable) -> IncrementalStrategy:
        """Analyze a UDF to determine its incremental strategy.
        
        Args:
            func: The user-defined function to analyze (may be @op decorated)
            
        Returns:
            IncrementalStrategy with pattern and functions for incremental computation
        """
        try:
            # Handle @op decorated functions - get the original JAX function
            actual_func = func
            if hasattr(func, '_jax_func'):
                # This is an @op decorated function, get the original JAX function
                actual_func = func._jax_func
                # For traceable functions, we need to get the underlying function
                if hasattr(actual_func, 'func'):
                    actual_func = actual_func.func
            
            # Get the source code lines and handle indentation
            lines, _ = inspect.getsourcelines(actual_func)
            
            # Remove common leading whitespace to fix indentation
            import textwrap
            source = textwrap.dedent(''.join(lines))
            
            # Parse the AST
            tree = ast.parse(source)
            
            # Find the function definition
            func_def = None
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    func_def = node
                    break
            
            if not func_def:
                return IncrementalStrategy(pattern=IncrementalPattern.NOT_INCREMENTABLE)
            
            # Analyze the function body
            pattern = self._analyze_ast(func_def)
            
            # Generate incremental functions based on pattern
            return self._generate_strategy(pattern, actual_func)
            
        except Exception as e:
            # If we can't analyze, assume not incrementable
            return IncrementalStrategy(pattern=IncrementalPattern.NOT_INCREMENTABLE)
    
    def _analyze_ast(self, func_def: ast.FunctionDef) -> IncrementalPattern:
        """Analyze AST to identify incremental patterns.
        
        Args:
            func_def: AST function definition node
            
        Returns:
            Detected incremental pattern
        """
        # Find the return statement, ignoring docstrings
        return_expr = None
        
        for stmt in func_def.body:
            if isinstance(stmt, ast.Return):
                return_expr = stmt.value
                break
            # Skip docstring (Expr with Constant value)
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, (ast.Constant, ast.Str)):
                continue
        
        # Check for simple patterns if we found a return statement
        if return_expr is not None:
            # Check for sum pattern
            if self._is_sum_pattern(return_expr):
                return IncrementalPattern.SUM
            
            # Check for mean pattern
            if self._is_mean_pattern(return_expr):
                return IncrementalPattern.MEAN
            
            # Check for min/max patterns
            if self._is_min_pattern(return_expr):
                return IncrementalPattern.MIN
            if self._is_max_pattern(return_expr):
                return IncrementalPattern.MAX
            
            # Check for product pattern
            if self._is_product_pattern(return_expr):
                return IncrementalPattern.PRODUCT
            
            # Check for variance/std pattern
            if self._is_variance_pattern(return_expr):
                return IncrementalPattern.VARIANCE
        
        # Check for multi-line patterns
        if self._has_cumulative_loop(func_def):
            return IncrementalPattern.CUSTOM
        
        return IncrementalPattern.NOT_INCREMENTABLE
    
    def _is_sum_pattern(self, node: ast.AST) -> bool:
        """Check if node represents a simple sum pattern."""
        # Direct sum call: jnp.sum(x), np.sum(x), sum(x)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ['sum', 'nansum']:
                    # Check if argument is simple (just a variable name)
                    return self._is_simple_argument(node)
            elif isinstance(node.func, ast.Name):
                if node.func.id == 'sum':
                    return self._is_simple_argument(node)
        
        # Wrapped in array: jnp.array([jnp.sum(x)]) or similar
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                # Check if the argument is a list with a sum call
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        # Check the single element in the array
                        return self._is_sum_pattern(node.args[0].elts[0])
        
        return False
    
    def _is_mean_pattern(self, node: ast.AST) -> bool:
        """Check if node represents a simple mean pattern."""
        # Direct mean call
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ['mean', 'nanmean', 'average']:
                    return self._is_simple_argument(node)
        
        # Also check for sum(x) / len(x) pattern (but both parts must be simple)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if self._is_sum_pattern(node.left):
                if isinstance(node.right, ast.Call):
                    if isinstance(node.right.func, ast.Name) and node.right.func.id == 'len':
                        return self._is_simple_argument(node.right)
        
        # Wrapped in array: jnp.array([jnp.mean(x)])
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_mean_pattern(node.args[0].elts[0])
        
        return False
    
    def _is_min_pattern(self, node: ast.AST) -> bool:
        """Check if node represents a simple min pattern."""
        # Direct min call
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ['min', 'nanmin', 'minimum']:
                    return self._is_simple_argument(node)
            elif isinstance(node.func, ast.Name):
                if node.func.id == 'min':
                    return self._is_simple_argument(node)
        
        # Wrapped in array: jnp.array([jnp.min(x)])
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_min_pattern(node.args[0].elts[0])
        
        return False
    
    def _is_max_pattern(self, node: ast.AST) -> bool:
        """Check if node represents a simple max pattern."""
        # Direct max call
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ['max', 'nanmax', 'maximum']:
                    return self._is_simple_argument(node)
            elif isinstance(node.func, ast.Name):
                if node.func.id == 'max':
                    return self._is_simple_argument(node)
        
        # Wrapped in array: jnp.array([jnp.max(x)])
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_max_pattern(node.args[0].elts[0])
        
        return False
    
    def _is_product_pattern(self, node: ast.AST) -> bool:
        """Check if node represents a product pattern."""
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ['prod', 'product']:
                    return True
        return False
    
    def _is_variance_pattern(self, node: ast.AST) -> bool:
        """Check if node represents a simple variance or std pattern."""
        # Direct variance/std call
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ['var', 'variance', 'std', 'nanvar', 'nanstd']:
                    return self._is_simple_argument(node)
        
        # Wrapped in array: jnp.array([jnp.std(x)])
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_variance_pattern(node.args[0].elts[0])
        
        return False

    def _is_simple_argument(self, call_node: ast.Call) -> bool:
        """Check if the call has a simple argument (just a variable, not complex expressions)."""
        if not call_node.args:
            return False
        
        # Check first argument (the array being summed/aggregated)
        arg = call_node.args[0]
        
        # Simple case: just a variable name like 'x'
        if isinstance(arg, ast.Name):
            return True
        
        # Reject complex expressions like x * x * sin(x)
        if isinstance(arg, ast.BinOp):
            return False
        
        if isinstance(arg, ast.Call):
            return False
        
        # Other complex expressions
        return False
    
    def _has_cumulative_loop(self, func_def: ast.FunctionDef) -> bool:
        """Check if function has a cumulative loop pattern."""
        for node in ast.walk(func_def):
            if isinstance(node, ast.For):
                # Check if loop accumulates values
                for stmt in node.body:
                    if isinstance(stmt, ast.AugAssign):
                        # Found accumulation like acc += x
                        return True
                    if isinstance(stmt, ast.Assign):
                        # Check for acc = acc + x pattern
                        if len(stmt.targets) == 1:
                            target = stmt.targets[0]
                            if isinstance(stmt.value, ast.BinOp):
                                if isinstance(stmt.value.left, ast.Name):
                                    if isinstance(target, ast.Name):
                                        if stmt.value.left.id == target.id:
                                            return True
        return False
    
    def _generate_strategy(self, pattern: IncrementalPattern, func: Callable) -> IncrementalStrategy:
        """Generate incremental computation strategy for a pattern.
        
        Args:
            pattern: Detected pattern
            func: Original function
            
        Returns:
            IncrementalStrategy with init/update/remove/finalize functions
        """
        if pattern == IncrementalPattern.SUM:
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: jnp.array(0.0),
                update_func=lambda state, x: state + x,
                remove_func=lambda state, x: state - x,
                finalize_func=lambda state: state,
                state_size=1
            )
        
        elif pattern == IncrementalPattern.MEAN:
            # Mean needs sum and count
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: (jnp.array(0.0), jnp.array(0)),
                update_func=lambda state, x: (state[0] + x, state[1] + 1),
                remove_func=lambda state, x: (state[0] - x, state[1] - 1),
                finalize_func=lambda state: state[0] / jnp.maximum(state[1], 1),
                state_size=2
            )
        
        elif pattern == IncrementalPattern.MIN:
            # Min is harder for sliding windows (need to track all values)
            # For cumulative, it's easy
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: jnp.array(jnp.inf),
                update_func=lambda state, x: jnp.minimum(state, x),
                remove_func=None,  # Can't efficiently remove from min
                finalize_func=lambda state: state,
                state_size=1
            )
        
        elif pattern == IncrementalPattern.MAX:
            # Max is similar to min
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: jnp.array(-jnp.inf),
                update_func=lambda state, x: jnp.maximum(state, x),
                remove_func=None,  # Can't efficiently remove from max
                finalize_func=lambda state: state,
                state_size=1
            )
        
        elif pattern == IncrementalPattern.PRODUCT:
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: jnp.array(1.0),
                update_func=lambda state, x: state * x,
                remove_func=lambda state, x: state / x if x != 0 else state,
                finalize_func=lambda state: state,
                state_size=1
            )
        
        elif pattern == IncrementalPattern.VARIANCE:
            # Welford's algorithm for incremental variance
            # State: (count, mean, M2)
            def init_variance():
                return (jnp.array(0), jnp.array(0.0), jnp.array(0.0))
            
            def update_variance(state, x):
                count, mean, M2 = state
                count = count + 1
                delta = x - mean
                mean = mean + delta / count
                delta2 = x - mean
                M2 = M2 + delta * delta2
                return (count, mean, M2)
            
            def finalize_variance(state):
                count, mean, M2 = state
                return M2 / jnp.maximum(count - 1, 1)
            
            return IncrementalStrategy(
                pattern=pattern,
                init_func=init_variance,
                update_func=update_variance,
                remove_func=None,  # Welford's doesn't support removal efficiently
                finalize_func=finalize_variance,
                state_size=3
            )
        
        else:
            # Not incrementable or custom pattern
            return IncrementalStrategy(pattern=pattern)


def can_optimize_incrementally(func: Callable) -> bool:
    """Check if a function can be optimized incrementally.
    
    Args:
        func: User-defined function
        
    Returns:
        True if function can be computed incrementally
    """
    analyzer = RollingIncrementalAnalyzer()
    strategy = analyzer.analyze(func)
    return strategy.pattern != IncrementalPattern.NOT_INCREMENTABLE


def get_incremental_strategy(func: Callable) -> IncrementalStrategy:
    """Get incremental computation strategy for a function.
    
    Args:
        func: User-defined function
        
    Returns:
        IncrementalStrategy for the function
    """
    analyzer = RollingIncrementalAnalyzer()
    return analyzer.analyze(func)