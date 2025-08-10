"""Legacy UDF module - functionality moved to @op decorator.

This module is deprecated. Use the @op decorator instead:

Old way (deprecated):
    from jdf.udf import apply_jax
    result = apply_jax(df, func, input_cols, output_cols, group_by=groups)

New way:
    from jdf.ops import op
    
    @op
    def my_func(x: jnp.ndarray) -> jnp.ndarray:
        return x * 2
    
    result = df.groupby(groups).map(my_func(input_col).alias(output_col))

The @op decorator provides:
- Cleaner syntax
- Automatic JAX traceability 
- Works with both groupby().map() and with_columns()
- Same StableHLO generation capabilities
"""

# This file is kept for backwards compatibility warnings only
def apply_jax(*args, **kwargs):
    raise NotImplementedError(
        "apply_jax has been removed. Use the @op decorator instead.\n"
        "Example:\n"
        "  @op\n"
        "  def my_func(x: jnp.ndarray) -> jnp.ndarray:\n"
        "      return x * 2\n"
        "  \n"
        "  result = df.groupby('date').map(my_func('column').alias('output'))"
    )