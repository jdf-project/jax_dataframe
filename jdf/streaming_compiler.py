"""Generic streaming operation compiler using JAX's native compilation.

This module provides a framework for generating optimized streaming operations
that maintain state for O(n) rolling window computations. Instead of manually
generating StableHLO strings, it uses JAX's compilation pipeline to generate
optimized code from JAX functions.
"""

import jax
import jax.numpy as jnp
from typing import Callable, Tuple, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum


class StreamingPattern(Enum):
    """Patterns that can be computed incrementally with state."""
    SUM = "sum"
    MEAN = "mean"
    MIN = "min"
    MAX = "max"
    VARIANCE = "variance"
    STD = "std"
    PRODUCT = "product"
    COUNT = "count"
    FIRST = "first"
    LAST = "last"
    NULL_COUNT = "null_count"
    ARG_MIN = "arg_min"
    ARG_MAX = "arg_max"
    N_UNIQUE = "n_unique"


@dataclass
class StreamingOperation:
    """Represents a streaming operation with its state management functions."""
    pattern: StreamingPattern
    init_fn: Callable
    update_fn: Callable
    remove_fn: Optional[Callable]  # None for operations that need full window
    finalize_fn: Callable
    state_shape: Tuple[int, ...]
    state_dtype: jnp.dtype


class StreamingOperationCompiler:
    """Compiles streaming operations to optimized StableHLO using JAX.
    
    This compiler generates stateful streaming operations that can maintain
    running computations over sliding windows with O(n) complexity where possible.
    """
    
    def __init__(self):
        self.operations = {}
        self._register_builtin_operations()
    
    def _register_builtin_operations(self):
        """Register built-in streaming operations."""
        
        # SUM: Simple running sum
        self.register_operation(
            StreamingPattern.SUM,
            init_fn=lambda: jnp.array(0.0, dtype=jnp.float32),
            update_fn=lambda state, value: state + value,
            remove_fn=lambda state, value: state - value,
            finalize_fn=lambda state: state,
            state_shape=(),
            state_dtype=jnp.float32
        )
        
        # MEAN: Maintains sum and count
        self.register_operation(
            StreamingPattern.MEAN,
            init_fn=lambda: (jnp.array(0.0, dtype=jnp.float32), 
                            jnp.array(0, dtype=jnp.int32)),
            update_fn=lambda state, value: (state[0] + value, state[1] + 1),
            remove_fn=lambda state, value: (state[0] - value, state[1] - 1),
            finalize_fn=lambda state: state[0] / jnp.maximum(state[1], 1),
            state_shape=(2,),  # (sum, count)
            state_dtype=jnp.float32
        )
        
        # PRODUCT: Running product
        self.register_operation(
            StreamingPattern.PRODUCT,
            init_fn=lambda: jnp.array(1.0, dtype=jnp.float32),
            update_fn=lambda state, value: state * value,
            remove_fn=lambda state, value: state / jnp.where(value != 0, value, 1.0),
            finalize_fn=lambda state: state,
            state_shape=(),
            state_dtype=jnp.float32
        )
        
        # COUNT: Simple counter
        self.register_operation(
            StreamingPattern.COUNT,
            init_fn=lambda: jnp.array(0, dtype=jnp.int32),
            update_fn=lambda state, value: state + 1,
            remove_fn=lambda state, value: state - 1,
            finalize_fn=lambda state: state,
            state_shape=(),
            state_dtype=jnp.int32
        )
        
        # LAST: Simply the most recent value
        self.register_operation(
            StreamingPattern.LAST,
            init_fn=lambda: jnp.array(jnp.nan, dtype=jnp.float32),
            update_fn=lambda state, value: value,
            remove_fn=None,  # Can't remove without full buffer
            finalize_fn=lambda state: state,
            state_shape=(),
            state_dtype=jnp.float32
        )
        
        # NULL_COUNT: Count NaN values
        self.register_operation(
            StreamingPattern.NULL_COUNT,
            init_fn=lambda: jnp.array(0, dtype=jnp.int32),
            update_fn=lambda state, value: state + jnp.isnan(value).astype(jnp.int32),
            remove_fn=lambda state, value: state - jnp.isnan(value).astype(jnp.int32),
            finalize_fn=lambda state: state,
            state_shape=(),
            state_dtype=jnp.int32
        )
        
        # Note: MIN, MAX, VARIANCE, STD, FIRST, ARG_MIN, ARG_MAX, N_UNIQUE 
        # require window buffers for exact computation
        # We'll implement these with window tracking
    
    def register_operation(self, pattern: StreamingPattern, **kwargs):
        """Register a streaming operation."""
        self.operations[pattern] = StreamingOperation(pattern=pattern, **kwargs)
    
    def compile_streaming_operation(self, 
                                   pattern: StreamingPattern,
                                   window_size: int,
                                   dtype: jnp.dtype = jnp.float32) -> Dict[str, Callable]:
        """Compile a streaming operation to JAX functions.
        
        Args:
            pattern: The streaming pattern to compile
            window_size: Size of the rolling window
            dtype: Data type for the operation
            
        Returns:
            Dictionary with compiled JAX functions for init, update, remove, finalize
        """
        if pattern not in self.operations:
            return self._compile_windowed_operation(pattern, window_size, dtype)
        
        op = self.operations[pattern]
        
        # JIT compile all functions
        compiled = {
            'init': jax.jit(op.init_fn),
            'update': jax.jit(op.update_fn),
            'finalize': jax.jit(op.finalize_fn)
        }
        
        if op.remove_fn:
            compiled['remove'] = jax.jit(op.remove_fn)
        else:
            # For operations without efficient remove, use window buffer
            compiled['remove'] = None
            
        return compiled
    
    def _compile_windowed_operation(self, 
                                   pattern: StreamingPattern,
                                   window_size: int,
                                   dtype: jnp.dtype) -> Dict[str, Callable]:
        """Compile operations that require full window state (MIN, MAX, VARIANCE, STD).
        
        These operations maintain a circular buffer of the window values.
        """
        
        if pattern == StreamingPattern.MIN:
            def init_fn():
                return jnp.full(window_size, jnp.inf, dtype=dtype), jnp.array(0, dtype=jnp.int32)
            
            def update_fn(state, value):
                buffer, pos = state
                new_buffer = buffer.at[pos % window_size].set(value)
                new_pos = pos + 1
                return new_buffer, new_pos
            
            def finalize_fn(state):
                buffer, pos = state
                # Only consider valid entries
                valid_size = jnp.minimum(pos, window_size)
                valid_buffer = jnp.where(
                    jnp.arange(window_size) < valid_size,
                    buffer,
                    jnp.inf
                )
                return jnp.min(valid_buffer)
                
        elif pattern == StreamingPattern.MAX:
            def init_fn():
                return jnp.full(window_size, -jnp.inf, dtype=dtype), jnp.array(0, dtype=jnp.int32)
            
            def update_fn(state, value):
                buffer, pos = state
                new_buffer = buffer.at[pos % window_size].set(value)
                new_pos = pos + 1
                return new_buffer, new_pos
            
            def finalize_fn(state):
                buffer, pos = state
                # Only consider valid entries
                valid_size = jnp.minimum(pos, window_size)
                valid_buffer = jnp.where(
                    jnp.arange(window_size) < valid_size,
                    buffer,
                    -jnp.inf
                )
                return jnp.max(valid_buffer)
                
        elif pattern == StreamingPattern.VARIANCE:
            def init_fn():
                # Maintain sum, sum of squares, and count
                return (jnp.array(0.0, dtype=dtype),  # sum
                       jnp.array(0.0, dtype=dtype),   # sum of squares
                       jnp.array(0, dtype=jnp.int32), # count
                       jnp.zeros(window_size, dtype=dtype), # buffer
                       jnp.array(0, dtype=jnp.int32)) # position
            
            def update_fn(state, value):
                sum_val, sum_sq, count, buffer, pos = state
                
                # Remove old value if window is full
                old_idx = pos % window_size
                old_val = buffer[old_idx]
                
                # Use JAX conditionals for tracing compatibility
                is_full = pos >= window_size
                
                # Update state using JAX where/select
                sum_val = jnp.where(is_full, sum_val - old_val + value, sum_val + value)
                sum_sq = jnp.where(is_full, sum_sq - old_val**2 + value**2, sum_sq + value**2)
                count = jnp.where(is_full, count, count + 1)
                
                # Update buffer
                new_buffer = buffer.at[old_idx].set(value)
                new_pos = pos + 1
                
                return sum_val, sum_sq, count, new_buffer, new_pos
            
            def finalize_fn(state):
                sum_val, sum_sq, count, _, _ = state
                mean = sum_val / jnp.maximum(count, 1)
                variance = (sum_sq / jnp.maximum(count, 1)) - mean**2
                return jnp.maximum(variance, 0.0)  # Ensure non-negative
                
        elif pattern == StreamingPattern.STD:
            # Use variance and take square root
            var_ops = self._compile_windowed_operation(StreamingPattern.VARIANCE, window_size, dtype)
            
            def init_fn():
                return var_ops['init']()
            
            def update_fn(state, value):
                return var_ops['update'](state, value)
            
            def finalize_fn(state):
                variance = var_ops['finalize'](state)
                return jnp.sqrt(variance)
                
        elif pattern == StreamingPattern.FIRST:
            # Track first element in rolling window
            def init_fn():
                return jnp.full(window_size, jnp.nan, dtype=dtype), jnp.array(0, dtype=jnp.int32)
            
            def update_fn(state, value):
                buffer, pos = state
                new_buffer = buffer.at[pos % window_size].set(value)
                new_pos = pos + 1
                return new_buffer, new_pos
            
            def finalize_fn(state):
                buffer, pos = state
                # Return first element in current window
                # Use JAX conditional for tracing compatibility
                is_full = pos >= window_size
                oldest_idx = pos % window_size
                # If not full, return first element; if full, return oldest
                return jnp.where(is_full, buffer[oldest_idx], buffer[0])
                    
        elif pattern == StreamingPattern.ARG_MIN:
            # Track index of minimum value in window
            def init_fn():
                return (jnp.full(window_size, jnp.inf, dtype=dtype), 
                       jnp.array(0, dtype=jnp.int32),
                       jnp.array(jnp.inf, dtype=dtype),
                       jnp.array(-1, dtype=jnp.int32))
            
            def update_fn(state, value):
                buffer, pos, min_val, min_idx = state
                new_buffer = buffer.at[pos % window_size].set(value)
                new_pos = pos + 1
                
                # Check if this is new minimum
                new_min_val = jnp.where(value < min_val, value, min_val)
                new_min_idx = jnp.where(value < min_val, pos % window_size, min_idx)
                
                return new_buffer, new_pos, new_min_val, new_min_idx
            
            def finalize_fn(state):
                buffer, pos, _, _ = state
                # Find argmin in valid window
                valid_size = jnp.minimum(pos, window_size)
                valid_buffer = jnp.where(
                    jnp.arange(window_size) < valid_size,
                    buffer,
                    jnp.inf
                )
                return jnp.argmin(valid_buffer)
                
        elif pattern == StreamingPattern.ARG_MAX:
            # Track index of maximum value in window
            def init_fn():
                return (jnp.full(window_size, -jnp.inf, dtype=dtype),
                       jnp.array(0, dtype=jnp.int32),
                       jnp.array(-jnp.inf, dtype=dtype),
                       jnp.array(-1, dtype=jnp.int32))
            
            def update_fn(state, value):
                buffer, pos, max_val, max_idx = state
                new_buffer = buffer.at[pos % window_size].set(value)
                new_pos = pos + 1
                
                # Check if this is new maximum
                new_max_val = jnp.where(value > max_val, value, max_val)
                new_max_idx = jnp.where(value > max_val, pos % window_size, max_idx)
                
                return new_buffer, new_pos, new_max_val, new_max_idx
            
            def finalize_fn(state):
                buffer, pos, _, _ = state
                # Find argmax in valid window
                valid_size = jnp.minimum(pos, window_size)
                valid_buffer = jnp.where(
                    jnp.arange(window_size) < valid_size,
                    buffer,
                    -jnp.inf
                )
                return jnp.argmax(valid_buffer)
                
        elif pattern == StreamingPattern.N_UNIQUE:
            # Count unique values - simplified for JAX (fixed-size hash table)
            # This is a simplified version - full implementation would need proper hash table
            def init_fn():
                # [values, counts] array - max 100 unique values
                max_unique = min(window_size * 2, 100)
                return (jnp.full((max_unique, 2), jnp.nan, dtype=dtype),
                       jnp.array(0, dtype=jnp.int32))
            
            def update_fn(state, value):
                hash_table, num_unique = state
                # Simplified: just track in array (real implementation needs hash)
                # Check if value exists
                exists = jnp.any(hash_table[:, 0] == value)
                
                # If not exists and have space, add it
                new_table = jnp.where(
                    ~exists & (num_unique < hash_table.shape[0]),
                    hash_table.at[num_unique, 0].set(value),
                    hash_table
                )
                new_count = jnp.where(~exists, num_unique + 1, num_unique)
                
                return new_table, new_count
            
            def finalize_fn(state):
                _, num_unique = state
                return num_unique
                
        else:
            raise ValueError(f"Unsupported streaming pattern: {pattern}")
        
        return {
            'init': jax.jit(init_fn),
            'update': jax.jit(update_fn),
            'remove': None,  # These operations don't support efficient remove
            'finalize': jax.jit(finalize_fn)
        }
    
    def generate_stable_hlo(self, 
                           pattern: StreamingPattern,
                           window_size: int,
                           func_name: str = None) -> str:
        """Generate StableHLO from compiled JAX functions.
        
        This method compiles the streaming operations and uses JAX's lowering
        to generate actual StableHLO code instead of manual string generation.
        
        Args:
            pattern: The streaming pattern
            window_size: Size of the rolling window
            func_name: Optional function name prefix
            
        Returns:
            StableHLO MLIR code as string
        """
        if func_name is None:
            func_name = f"{pattern.value}_streaming"
        
        # Compile the operations
        ops = self.compile_streaming_operation(pattern, window_size)
        
        # Generate StableHLO for each operation
        hlo_parts = [f"// Streaming {pattern.value}: O(n) rolling window"]
        
        # Lower init function
        init_fn = ops['init']
        init_lowered = jax.jit(init_fn).lower()
        hlo_parts.append(f"// {func_name}_init")
        hlo_parts.append(init_lowered.as_text())
        
        # Create dummy inputs for lowering
        dummy_state = init_fn()
        dummy_value = jnp.array(1.0, dtype=jnp.float32)
        
        # Lower update function
        update_lowered = jax.jit(ops['update']).lower(dummy_state, dummy_value)
        hlo_parts.append(f"\n// {func_name}_update")
        hlo_parts.append(update_lowered.as_text())
        
        # Lower remove function if available
        if ops.get('remove'):
            remove_lowered = jax.jit(ops['remove']).lower(dummy_state, dummy_value)
            hlo_parts.append(f"\n// {func_name}_remove")
            hlo_parts.append(remove_lowered.as_text())
        
        # Lower finalize function
        finalize_lowered = jax.jit(ops['finalize']).lower(dummy_state)
        hlo_parts.append(f"\n// {func_name}_finalize")
        hlo_parts.append(finalize_lowered.as_text())
        
        return "\n".join(hlo_parts)
    
    def get_pattern_for_function(self, func: Callable) -> Optional[StreamingPattern]:
        """Detect streaming pattern from a user function.
        
        This is called by RollingIncrementalAnalyzer to determine if a function
        can be optimized with streaming computation.
        
        Args:
            func: User-defined function to analyze
            
        Returns:
            StreamingPattern if detected, None otherwise
        """
        # This would be enhanced with AST analysis from RollingIncrementalAnalyzer
        # For now, return None (analyzer handles detection)
        return None


# Global instance for convenience
_compiler = StreamingOperationCompiler()

def get_streaming_compiler() -> StreamingOperationCompiler:
    """Get the global streaming compiler instance."""
    return _compiler