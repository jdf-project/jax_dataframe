# JDF - JAX DataFrames

**Production-Ready DataFrame → C++ Compilation for Quantitative Finance**

JDF (JAX DataFrames) is a high-performance DataFrame library that compiles Python operations to optimized C++ code. Designed for quantitative research and high-frequency trading, it follows KDB+'s design philosophy while leveraging JAX's compilation infrastructure to generate production-ready native code.

## Table of Contents

- [Core Innovation](#core-innovation-python-dataframe--optimized-c)
- [Quick Start](#quick-start)
- [Installation](#installation)
- [Key Features](#key-features)
  - [Lazy Evaluation](#1-lazy-evaluation)
  - [@op Decorator Pattern](#2-op-decorator-pattern)
  - [Function-First API](#3-function-first-api-for-udfs)
  - [Symbol Types](#4-symbol-type-system)
  - [KDB-Style Joins](#5-kdb-style-joins)
- [Usage Examples](#usage-examples)
  - [Basic Operations](#basic-dataframe-operations)
  - [Grouped Operations](#grouped-operations)
  - [Rolling Windows](#rolling--sliding-window-operations)
  - [Multi-Column Operations](#complex-multi-column-operations)
  - [Production Deployment](#production-deployment)
- [Performance](#performance-characteristics)
- [Graph Optimizations](#graph-optimizations--compilation-pipeline)
- [Project Status](#project-status)
- [Contributing](#contributing)
- [License](#license)
- [Appendices](#appendices)
  - [A: Understanding the @op Decorator](#appendix-a-understanding-the-op-decorator)
  - [B: Development Guide](#appendix-b-development-guide)
  - [C: Architecture Details](#appendix-c-architecture-details)

## Core Innovation: Python DataFrame → Optimized C++

```python
# Quant writes Python
@op
def zscore(x: jnp.ndarray) -> jnp.ndarray:
    return (x - jnp.mean(x)) / jnp.std(x)

df = trades.groupby("symbol").map(zscore("price").alias("price_z"))

# JDF compiles to C++
stable_hlo = df.get_stable_hlo()  # → Optimized native code
```

**Key Benefits:**
- Quants write complex DataFrame operations in Python
- JDF compiles these to optimized C++ for production systems
- No manual translation, no performance loss
- Microsecond-level latency for HFT systems

## Quick Start

```python
import jax.numpy as jnp
from jdf import from_polars, col
from jdf.ops import op

# Define custom operation
@op
def residualize(X: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """OLS residualization - compiles to optimized BLAS calls."""
    beta = jnp.linalg.solve(X.T @ X, X.T @ y)
    return y - X @ beta

# Build DataFrame pipeline
df = (from_polars(market_data)
    .filter(col("volume") > 1000000)
    .with_columns([
        residualize(["momentum", "value"], "signal").over("date").alias("alpha"),
        (col("price") * col("volume")).alias("dollar_volume")
    ])
    .groupby("symbol").agg([
        correlation(["bid", "ask"]).alias("ba_corr")
    ]))

# Execute and compile
result = df.collect()  # JAX compilation happens here

# Generate C++ for production
stable_hlo = df.get_stable_hlo()
```

## Installation

```bash
# Using uv (recommended)
uv pip install -e .

# Or with pip
pip install -e .
```

### Requirements
- Python 3.10+
- JAX with x64 mode enabled
- Polars for DataFrame I/O
- NumPy for array operations

## Key Features

### 1. Lazy Evaluation
All operations build a computation graph, executed only on `.collect()`:

```python
# Build operation graph (no computation)
df = (from_polars(data)
    .filter(col("volume") > 1000000)
    .groupby("symbol")
    .map(zscore("price").alias("price_z")))

# Execute and compile
result = df.collect()  # JAX compilation happens here
```

### 2. @op Decorator Pattern
Custom operations are defined with the `@op` decorator:

```python
@op
def zscore(x: jnp.ndarray) -> jnp.ndarray:
    return (x - jnp.mean(x)) / jnp.std(x)

# Use in various contexts
df.groupby("date").map(zscore("returns").alias("returns_z"))
df.with_columns([zscore("returns").alias("returns_z")])
```

### 3. Function-First API for UDFs
JDF uses a function-first pattern that enables multi-column operations:

```python
# Single-column operation
df.groupby("date").map(
    zscore("returns").alias("returns_z")
)

# Multi-column operation (impossible with expression-based APIs)
df.groupby("symbol").agg([
    correlation(["price1", "price2"]).alias("price_corr")
])

# Window functions with partitioning
df.with_columns([
    zscore("volume").over("symbol").alias("volume_z"),
    correlation(["bid", "ask"]).over("date").alias("ba_corr")
])
```

### 4. Symbol Type System
KDB-style interned strings for traceable string operations:

```python
# Convert strings to symbols (integers internally)
df = from_polars(data).with_sym_columns("symbol", "exchange")

# String operations compile to integer comparisons
result = df.filter(col("symbol") == "AAPL")  # Compiles to int comparison
```

### 5. KDB-Style Joins
Deterministic, high-performance joins with first-match semantics:

```python
trades.lj(quotes, on="symbol")              # Left join
trades.lj(prices, on=["date", "symbol"])    # Multi-column join
trades.aj(quotes, on=["symbol", "time"])    # As-of join for time series
```

## Usage Examples

### Basic DataFrame Operations

```python
import polars as pl
from jdf import from_polars
from jdf.expression import col

# Convert from Polars
df = from_polars(pl_dataframe)

# Lazy operations
result = (df
    .select("price", "volume", "symbol")
    .filter(col("price") > 100)
    .with_columns([  # Note: List syntax
        (col("price") * col("volume")).alias("dollar_volume")
    ]))

# Execute
final = result.collect()
```

### Grouped Operations

```python
@op
def zscore(x: jnp.ndarray) -> jnp.ndarray:
    return (x - jnp.mean(x)) / jnp.std(x)

# Group by date, apply to each group
daily_zscores = df.groupby("date").map(
    zscore("returns").alias("returns_z")
)

# Or apply to entire column
full_zscores = df.with_columns([
    zscore("returns").alias("returns_z")
])
```

### Rolling / Sliding Window Operations

```python
# Row-based rolling windows (count-based)
rolling_stats = df.with_columns([
    col("price").rolling(20).agg(mean).alias("ma_20"),
    col("returns").rolling(20).agg(std).alias("vol_20")
])

# Time-based rolling windows (NEW!)
time_rolling = df.with_columns([
    # 5-minute rolling mean
    col("price").rolling(period="5m", index_column="timestamp_ns").agg(mean).alias("ma_5m"),
    # 1-hour rolling volatility
    col("returns").rolling(period="1h", index_column="timestamp_ns").agg(std).alias("vol_1h"),
    # 1-day rolling sum
    col("volume").rolling(period="1d", index_column="timestamp_ns").agg(sum).alias("volume_1d")
])

# Mixed row-based and time-based windows
mixed_windows = df.with_columns([
    col("price").rolling(window_size=20).agg(mean).alias("ma_20_rows"),  # Last 20 rows
    col("price").rolling(period="30m", index_column="timestamp_ns").agg(mean).alias("ma_30m")  # Last 30 minutes
])

# Time-based rolling with groups
grouped_rolling = df.with_columns([
    col("returns").rolling(period="10m", index_column="timestamp_ns").agg(std).over("symbol").alias("vol_10m_by_symbol")
])

# As-of joins
trades_with_quotes = trades.aj(
    quotes, 
    on=["symbol", "timestamp"]  # Join on symbol, as-of timestamp
)
```

### Complex Multi-Column Operations

```python
# Pattern 1: Separate arguments (for regression-like ops)
@op
def residualize(X: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Residualize signal y against factor matrix X."""
    XtX = X.T @ X + jnp.eye(X.shape[1]) * 1e-8  # Ridge for stability
    beta = jnp.linalg.solve(XtX, X.T @ y)
    return y - X @ beta

factors = ["momentum", "value", "quality", "size", "volatility"]
df.groupby("date").map(
    residualize(factors, "signal").alias("alpha")
)

# Pattern 2: Single stacked matrix (for correlation-like ops)
@op
def correlation(xy: jnp.ndarray) -> jnp.ndarray:
    """Compute correlation between two columns."""
    x, y = xy[:, 0], xy[:, 1]
    return jnp.corrcoef(x, y)[0, 1]

df.groupby("date").agg([
    correlation(["bid", "ask"]).alias("ba_corr")
])
```

### Production Deployment

```python
# Quant side: Build and save strategy
strategy = (trades
    .lj(quotes, on="symbol")
    .groupby("date")
    .map(residualize(factors, "signal").alias("alpha"))
    .filter(col("alpha") > 2))

strategy.pickle_save("alpha_strategy.pkl")

# Dev side: Load and compile to C++
from jdf import DataFrame
df = DataFrame.pickle_load("alpha_strategy.pkl")
stable_hlo = df.get_stable_hlo()

# Deploy as native code
with open("strategy.mlir", "w") as f:
    f.write(stable_hlo)
# → Compile with MLIR tools to optimized C++
```

## Performance Characteristics

### Compilation Benefits
- **Vectorization**: Automatic SIMD usage for all operations
- **Operation Fusion**: Multiple ops compile to single kernels
- **Memory Optimization**: Minimal allocations, zero-copy where possible
- **Type Specialization**: No runtime type checking in compiled code

### Typical Speedups vs Pure Python
| Operation | Speedup | Notes |
|-----------|---------|-------|
| Simple filters/selects | 10-50x | Branch-free predicates |
| Grouped operations | 20-100x | Optimized group logic |
| Complex joins | 50-200x | Hash-based with first-match |
| Symbol operations | 100-500x | Integer comparisons |
| Full strategy pipelines | 50-500x | Full fusion benefits |

### Memory Efficiency
- Columnar storage (cache-friendly)
- Symbol interning (strings as int32)
- Lazy evaluation (no intermediate materialization)
- Native types (no Python object overhead)

## Graph Optimizations & Compilation Pipeline

JDF implements sophisticated database-style query optimizations BEFORE generating StableHLO:

```
DataFrame Operations (User Query)
    ↓
Graph Optimizations (automatic):
  • Filter Fusion - Combines consecutive filters
  • Predicate Pushdown - Moves filters early 
  • Column Pruning - Eliminates unused computations
  • Operation Fusion - Combines compatible ops
  • Dead Code Elimination - Removes unused operations
    ↓
Optimized Operation DAG
    ↓
JAX Compilation (tracing & lowering)
    ↓
StableHLO Generation (stable, portable format)
    ↓
C++ Code (via MLIR-EmitC)
```

### Example Optimization Impact

**Original Query:**
```python
df.filter(col("a") > 20)
  .filter(col("b") < 150)
  .filter(col("c") != 250)
  .with_columns([
      (col("a") + col("b")).alias("e"),  # Used
      (col("b") * 2).alias("f"),         # Not used
      (col("c") - col("d")).alias("g")   # Not used
  ])
  .select("a", "e")
```

**After Automatic Optimization:**
1. **3 filters → 1 fused filter**: `(a > 20) & (b < 150) & (c != 250)`
2. **3 computed columns → 1**: Only `e` is computed (f, g pruned)
3. **2 operations → 1**: with_columns + select fused

## Project Status

### ✅ Core Complete
- Lazy DataFrame with operation graph
- @op decorator for custom functions with full StableHLO compilation
- Symbol type system (KDB-style interned strings)
- KDB-style joins (lj, ij, aj) with first-match semantics
- GroupBy operations with windowing via `.over()`
- Rolling/cumulative windows with expression API
- JAX compilation pipeline with graph optimizations
- StableHLO generation producing actual compiled operations

### ✅ Recent Fixes & Improvements (2025)
- **StableHLO Generation Fixed**: @op functions now compile to actual matrix operations
- **Graph Optimizations**: Filter fusion, predicate pushdown, column pruning
- **API Standardization**: Function-first pattern for all UDFs
- **168/169 tests passing**: Comprehensive test coverage

### ✅ Recently Completed (2025-08)
- **Time-based Windows**: Full support for `period="5m"` syntax with `index_column`
  - Supports all time units: seconds (s), minutes (m), hours (h), days (d), weeks (w)
  - Works with grouping via `.over()` for partitioned time windows
  - Can mix row-based and time-based windows in same pipeline

### 🚧 In Progress
- **Streaming Optimizations**: Connect incremental analyzer to execution for O(n) rolling windows
- **True Group-wise Operations**: Full per-group windowing in JIT

### 📋 Planned
- GPU/TPU execution backends
- Distributed computation
- Advanced streaming patterns (EMA, RSI, Bollinger Bands)

## Contributing

JDF is designed for quantitative finance professionals. Contributions should:
- Maintain JAX traceability
- Follow KDB design patterns
- Include comprehensive tests
- Document performance characteristics

See [Appendix B: Development Guide](#appendix-b-development-guide) for detailed guidelines.

## License

MIT

---

# Appendices

## Appendix A: Understanding the @op Decorator

### Why We Need the @op Decorator

The `@op` decorator serves critical purposes in JDF:

#### 1. Transforms Functions into Operations
Converts regular Python functions into Operation objects that JDF can execute within its lazy evaluation framework:

```python
# Without @op - just a regular function
def my_func(x):
    return x * 2

# With @op - becomes an Operation factory
@op
def my_func(x):
    return x * 2

# When called, returns an Operation object:
operation = my_func("column_name")  # Returns OpFunction(func=my_func, inputs=("column_name",))
```

#### 2. Makes Functions JAX-Traceable
Ensures functions are pure, use only JAX operations, and can be compiled to XLA/StableHLO:

```python
@op
def zscore(x: jnp.ndarray) -> jnp.ndarray:
    # This becomes traceable and compilable to C++
    return (x - jnp.mean(x)) / jnp.std(x)
```

#### 3. Enables Column Name References
Allows functions to be called with column names as strings, resolved at execution time.

### Why groupby().map() vs with_columns()

The key difference is **group-wise** vs **element-wise** operations:

#### Group Operations (need @op)
```python
@op
def rank_to_uniform(x: jnp.ndarray) -> jnp.ndarray:
    """Transform values to uniform distribution [-1, 1]."""
    ranks = jnp.argsort(jnp.argsort(x)) + 1
    n = len(ranks)
    uniform = (((ranks - 1) / (n - 1)) - 0.5) * 2
    return uniform

# CORRECT: Apply to groups
result = df.groupby("date").map(
    rank_to_uniform("feature").alias("uniform")
)
```

This function needs to:
1. See ALL values in the group to compute ranks
2. Know the total count for normalization
3. Return transformed values for the entire group

#### Element-wise Operations (use expressions)
```python
# No @op needed - use expressions
result = df.with_columns([
    (col("value") * 2).alias("doubled"),
    (col("value") / 100).alias("percentage")
])
```

### Summary: When to Use @op

| Aspect | groupby().map() with @op | with_columns() with expressions |
|--------|---------------------------|--------------------------------|
| **Purpose** | Group-wise operations | Element-wise operations |
| **Input** | Entire group as array | Individual elements |
| **Examples** | Ranking, normalization, regression | Arithmetic, scaling |
| **Decorator** | Requires @op | No decorator needed |
| **Can compute ranks?** | Yes ✓ | No ✗ |

## Appendix B: Development Guide

### Code Organization

```
jdf/
├── dataframe.py          # Main DataFrame class & lazy evaluation
├── expression.py         # User-facing expression API (col, etc.)
├── operations.py         # Internal operation representations
├── compute.py            # JAX-based execution engine
├── ops.py                # @op decorator and OpFunction
├── ops_to_xla.py         # XLA lowering and compilation
├── xla_ir.py            # StableHLO generation
├── groupby.py           # GroupBy operations and windowing
├── rolling.py           # Rolling/cumulative windows
├── joins.py             # KDB-style join operations
├── incremental_analyzer.py  # Streaming optimization detection
└── dtypes.py            # Type system and schemas
```

### Key Development Principles

1. **JAX-Traceable Everything**: All operations must be pure functions expressible in JAX
2. **Lazy Evaluation**: Build computation graph, execute on `.collect()`
3. **Type Safety**: Strong typing with automatic inference throughout
4. **Polars Alignment**: Match Polars API where possible, adapt for JAX compilation

### Adding New Operations

```python
# Preferred: User-defined function with @op
@op
def my_operation(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.sum(x * x)

# Automatically works in all contexts
df.groupby("date").map(my_operation("col"))
df.with_columns([my_operation("col").alias("result")])
```

### Testing Requirements

- Unit tests for new operations
- Integration test showing StableHLO compilation
- Performance test if claiming optimization

### Common Pitfalls

1. **Forgetting @op decorator** - Raw Python functions won't be JAX-traceable
2. **Using Python loops** - Use JAX operations like `jnp.where`, `vmap`
3. **Dynamic shapes** - All array shapes must be statically knowable
4. **Side effects** - Functions must be pure (no prints, no mutations)
5. **String operations** - Convert to symbols first for traceability

## Appendix C: Architecture Details

### High-Level Architecture

```
┌─────────────────────────────────────────────────────┐
│                   User Code (Python)                 │
│  ┌─────────────────────────────────────────────┐   │
│  │ @op decorated functions (Custom JAX UDFs)    │   │
│  │ DataFrame operations (groupby, join, etc.)   │   │
│  └─────────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│                    JDF Core                         │
│  ┌─────────────────────────────────────────────┐   │
│  │ Lazy DataFrame (builds operation graph)      │   │
│  │ OpFunction (JAX-traceable operations)        │   │
│  │ Type System (symbols, dates, numerics)       │   │
│  └─────────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│              JAX Compilation Pipeline               │
│  ┌─────────────────────────────────────────────┐   │
│  │ Tracing → JAX IR → XLA HLO → StableHLO      │   │
│  │ Optimizations (fusion, vectorization, etc.)  │   │
│  └─────────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         │                       │
┌────────▼──────┐      ┌─────────▼────────┐
│  Python/JAX   │      │   C++/Native     │
│   Execution   │      │   Production     │
│  (Research)   │      │    (Trading)     │
└───────────────┘      └──────────────────┘
```

### Design Philosophy

1. **Performance First**: Microsecond latency for production systems
2. **Type Safety**: Strong typing with automatic inference
3. **Lazy Evaluation**: Build graphs, compile once, run many
4. **User Functions**: No built-in stats - users provide JAX functions
5. **KDB Semantics**: Proven patterns from high-performance trading
6. **Clean Compilation**: Direct path from Python to optimized native code

### Examples Directory

See `examples/` directory for complete examples:
- `north_star_xla.py` - Multi-factor residualization with XLA compilation
- `kdb_style_trading.py` - KDB-style operations for trading systems  
- `op_in_with_columns_demo.py` - Using @op for whole-column operations
- `financial_rolling.py` - Rolling statistics for financial data

### Resources

- JAX Documentation: https://jax.readthedocs.io
- XLA/HLO: https://www.tensorflow.org/xla
- StableHLO: https://github.com/openxla/stablehlo
- MLIR: https://mlir.llvm.org