"""JAX traceability support for JDF operations.

This module provides minimal functionality to ensure functions are JAX-compatible
for use with the @op decorator.
"""

from __future__ import annotations
from typing import Callable, Optional
from dataclasses import dataclass
import jax
import jax.numpy as jnp
import inspect


@dataclass
class TraceableFunction:
    """Wrapper for JAX functions that ensures traceability."""
    
    func: Callable
    name: str
    
    def __post_init__(self):
        """Validate that the function is traceable."""
        if not self._is_pure_jax(self.func):
            raise ValueError(
                f"Function '{self.name}' is not a pure JAX function. "
                "Only pure JAX operations are allowed for traceability."
            )
    
    def _is_pure_jax(self, func: Callable) -> bool:
        """Check if a function uses only JAX operations.
        
        Uses type annotations and source analysis to validate JAX purity.
        """
        try:
            # Get function source
            source = inspect.getsource(func)
            
            # Check type annotations for JAX array types
            sig = inspect.signature(func)
            
            # Look for JAX array type hints
            has_jax_types = False
            for param in sig.parameters.values():
                if param.annotation != inspect.Parameter.empty:
                    # Convert annotation to string for checking
                    ann_str = str(param.annotation)
                    if 'jnp.ndarray' in ann_str or 'jax.numpy' in ann_str:
                        has_jax_types = True
                        break
            
            # Check return type annotation
            if sig.return_annotation != inspect.Signature.empty:
                ret_str = str(sig.return_annotation)
                if 'jnp.ndarray' in ret_str or 'jax.numpy' in ret_str:
                    has_jax_types = True
            
            # Check for Python control flow that's incompatible with JAX
            control_flow_patterns = [
                'if x[',  # Data-dependent conditionals
                'if arr[', 
                'while ',  # While loops
                'for ' + r'[\w\s]+ in (?!range|enumerate)',  # For loops over data (not range)
            ]
            
            for pattern in control_flow_patterns:
                if pattern in source:
                    return False
            
            # Check for non-JAX numpy usage
            if "import numpy as np" in source:
                # But allow if jax.numpy is also imported or if using only basic operations
                if "import jax.numpy" not in source and "from jax import numpy" not in source:
                    # Check if using numpy operations that aren't JAX compatible
                    non_jax_patterns = ['np.', 'numpy.']
                    for pattern in non_jax_patterns:
                        if pattern in source and 'jnp.' not in source:
                            return False
            
            # If function has proper JAX type annotations, it's more likely to be pure
            if has_jax_types:
                return True
                
            # For functions without type hints, be more strict about source patterns
            if 'jnp.' not in source and 'jax.' not in source:
                return False
                
            return True
            
        except Exception:
            # If we can't inspect, reject to be safe
            return False
    
    def compile(self) -> Callable:
        """JIT compile the function for performance."""
        return jax.jit(self.func)
    
    def __call__(self, *args, **kwargs):
        """Call the wrapped function."""
        return self.func(*args, **kwargs)


def traceable(name: Optional[str] = None):
    """Decorator to make a function traceable.
    
    This is primarily used internally by the @op decorator to ensure
    functions are JAX-compatible.
    
    Usage:
        @traceable("my_custom_op")
        def my_func(x: jnp.ndarray) -> jnp.ndarray:
            return x * 2
    """
    def decorator(func: Callable) -> TraceableFunction:
        func_name = name or func.__name__
        return TraceableFunction(func=func, name=func_name)
    
    return decorator


def validate_jax_function(func: Callable, sample_inputs: tuple) -> bool:
    """Validate that a function is a pure JAX function.
    
    Args:
        func: Function to validate
        sample_inputs: Sample inputs to test tracing
    
    Returns:
        True if function is traceable, False otherwise
    """
    try:
        # Try to trace the function
        jaxpr = jax.make_jaxpr(func)(*sample_inputs)
        
        # Try to JIT compile
        jitted = jax.jit(func)
        
        # Test that outputs match
        output_normal = func(*sample_inputs)
        output_jitted = jitted(*sample_inputs)
        
        if hasattr(output_normal, 'shape'):
            return jnp.allclose(output_normal, output_jitted)
        
        return True
    except Exception:
        return False