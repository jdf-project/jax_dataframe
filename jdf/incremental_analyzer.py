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
    FIRST = "first"
    LAST = "last"
    NULL_COUNT = "null_count"
    ARG_MIN = "arg_min"
    ARG_MAX = "arg_max"
    N_UNIQUE = "n_unique"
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
            
            # Check for count pattern (non-null count)
            if self._is_count_pattern(return_expr):
                return IncrementalPattern.COUNT
            
            # Check for first/last patterns
            if self._is_first_pattern(return_expr):
                return IncrementalPattern.FIRST
            if self._is_last_pattern(return_expr):
                return IncrementalPattern.LAST
            
            # Check for null count pattern
            if self._is_null_count_pattern(return_expr):
                return IncrementalPattern.NULL_COUNT
            
            # Check for arg min/max patterns
            if self._is_arg_min_pattern(return_expr):
                return IncrementalPattern.ARG_MIN
            if self._is_arg_max_pattern(return_expr):
                return IncrementalPattern.ARG_MAX
            
            # Check for n_unique pattern
            if self._is_n_unique_pattern(return_expr):
                return IncrementalPattern.N_UNIQUE
        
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
                if node.func.attr in ['prod', 'product', 'nanprod']:
                    return True
        
        # Wrapped in array: jnp.array([jnp.nanprod(x)])
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_product_pattern(node.args[0].elts[0])
        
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

    def _is_count_pattern(self, node: ast.AST) -> bool:
        """Check if node represents counting non-null values."""
        # jnp.sum(~jnp.isnan(x)) - count non-NaN
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'sum':
                if node.args and isinstance(node.args[0], ast.UnaryOp):
                    if isinstance(node.args[0].op, ast.Invert):  # ~ operator
                        # Check if it's ~jnp.isnan(x)
                        operand = node.args[0].operand
                        if isinstance(operand, ast.Call):
                            if isinstance(operand.func, ast.Attribute):
                                if operand.func.attr in ['isnan', 'isnull']:
                                    return True
        
        # len(x[~jnp.isnan(x)]) - another count pattern
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == 'len':
                if node.args and isinstance(node.args[0], ast.Subscript):
                    # Check for x[~jnp.isnan(x)]
                    return True
        
        # Wrapped in array
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_count_pattern(node.args[0].elts[0])
        
        return False
    
    def _is_first_pattern(self, node: ast.AST) -> bool:
        """Check if node represents getting the first element."""
        # Direct index: x[0]
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Constant) and node.slice.value == 0:
                return True
        
        # Conditional: x[0] if len(x) > 0 else nan
        if isinstance(node, ast.IfExp):
            # Check if body is x[0]
            if isinstance(node.body, ast.Subscript):
                if isinstance(node.body.slice, ast.Constant) and node.body.slice.value == 0:
                    return True
        
        # Array with first element: jnp.array([x[0]])
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_first_pattern(node.args[0].elts[0])
        
        return False
    
    def _is_last_pattern(self, node: ast.AST) -> bool:
        """Check if node represents getting the last element."""
        # Direct index: x[-1]
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, (ast.UnaryOp, ast.Constant)):
                # Check for -1
                if isinstance(node.slice, ast.UnaryOp):
                    if isinstance(node.slice.op, ast.USub) and isinstance(node.slice.operand, ast.Constant):
                        if node.slice.operand.value == 1:
                            return True
                elif isinstance(node.slice, ast.Constant) and node.slice.value == -1:
                    return True
        
        # Conditional: x[-1] if len(x) > 0 else nan
        if isinstance(node, ast.IfExp):
            # Check if body is x[-1]
            if isinstance(node.body, ast.Subscript):
                if isinstance(node.body.slice, ast.UnaryOp):
                    if isinstance(node.body.slice.op, ast.USub) and isinstance(node.body.slice.operand, ast.Constant):
                        if node.body.slice.operand.value == 1:
                            return True
        
        # Array with last element: jnp.array([x[-1]])
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_last_pattern(node.args[0].elts[0])
        
        return False
    
    def _is_null_count_pattern(self, node: ast.AST) -> bool:
        """Check if node counts null/nan values."""
        # jnp.sum(jnp.isnan(x)) or similar
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ['sum', 'count_nonzero']:
                    # Check if argument is isnan/isnull call
                    if node.args and isinstance(node.args[0], ast.Call):
                        if isinstance(node.args[0].func, ast.Attribute):
                            if node.args[0].func.attr in ['isnan', 'isnull']:
                                return True
        
        # Wrapped in array
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_null_count_pattern(node.args[0].elts[0])
        
        return False
    
    def _is_arg_min_pattern(self, node: ast.AST) -> bool:
        """Check if node represents argmin pattern."""
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ['argmin', 'nanargmin']:
                    return True
        
        # Wrapped in array
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_arg_min_pattern(node.args[0].elts[0])
        
        return False
    
    def _is_arg_max_pattern(self, node: ast.AST) -> bool:
        """Check if node represents argmax pattern."""
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ['argmax', 'nanargmax']:
                    return True
        
        # Wrapped in array
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_arg_max_pattern(node.args[0].elts[0])
        
        return False
    
    def _is_n_unique_pattern(self, node: ast.AST) -> bool:
        """Check if node counts unique values."""
        # len(jnp.unique(x)) or jnp.unique(x).size
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == 'len':
                if node.args and isinstance(node.args[0], ast.Call):
                    if isinstance(node.args[0].func, ast.Attribute):
                        if node.args[0].func.attr == 'unique':
                            return True
        
        # jnp.unique(x).size
        if isinstance(node, ast.Attribute):
            if node.attr == 'size':
                if isinstance(node.value, ast.Call):
                    if isinstance(node.value.func, ast.Attribute):
                        if node.value.func.attr == 'unique':
                            return True
        
        # Wrapped in array
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'array':
                if node.args and isinstance(node.args[0], ast.List):
                    if node.args[0].elts and len(node.args[0].elts) == 1:
                        return self._is_n_unique_pattern(node.args[0].elts[0])
        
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
        
        elif pattern == IncrementalPattern.FIRST:
            # Track first element in window - needs circular buffer
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: (jnp.array(jnp.nan), jnp.array(0)),  # (first_value, seen_count)
                update_func=lambda state, x: (
                    jnp.where(state[1] == 0, x, state[0]),  # Set first value on first element
                    state[1] + 1
                ),
                remove_func=None,  # Needs full window buffer for proper removal
                finalize_func=lambda state: state[0],
                state_size=2
            )
        
        elif pattern == IncrementalPattern.LAST:
            # Simply track the last value
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: jnp.array(jnp.nan),
                update_func=lambda state, x: x,  # Always update to latest
                remove_func=None,  # Can't remove without buffer
                finalize_func=lambda state: state,
                state_size=1
            )
        
        elif pattern == IncrementalPattern.NULL_COUNT:
            # Count NaN values
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: jnp.array(0, dtype=jnp.int32),
                update_func=lambda state, x: state + jnp.isnan(x).astype(jnp.int32),
                remove_func=lambda state, x: state - jnp.isnan(x).astype(jnp.int32),
                finalize_func=lambda state: state,
                state_size=1
            )
        
        elif pattern == IncrementalPattern.ARG_MIN:
            # Track position of minimum - needs more complex state
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: (jnp.array(jnp.inf), jnp.array(-1)),  # (min_val, min_idx)
                update_func=lambda state, x: state,  # Placeholder - needs window buffer
                remove_func=None,
                finalize_func=lambda state: state[1],
                state_size=2
            )
        
        elif pattern == IncrementalPattern.ARG_MAX:
            # Track position of maximum - needs more complex state
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: (jnp.array(-jnp.inf), jnp.array(-1)),  # (max_val, max_idx)
                update_func=lambda state, x: state,  # Placeholder - needs window buffer
                remove_func=None,
                finalize_func=lambda state: state[1],
                state_size=2
            )
        
        elif pattern == IncrementalPattern.N_UNIQUE:
            # Count unique values - needs hash table simulation
            # For JAX, this is complex and needs fixed-size representation
            return IncrementalStrategy(
                pattern=pattern,
                init_func=lambda: jnp.zeros(100),  # Placeholder - needs proper hash table
                update_func=lambda state, x: state,  # Placeholder
                remove_func=None,
                finalize_func=lambda state: jnp.sum(state > 0),
                state_size=100  # Max unique values to track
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