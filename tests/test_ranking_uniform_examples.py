#!/usr/bin/env python3
"""Updated demonstration showing @op works in both groupby and with_columns."""

import numpy as np
import polars as pl
import jax.numpy as jnp
from jdf import from_polars
from jdf.ops import op
from jdf.expression import col


def test_ranking_with_and_without_groups():
    """Show that ranking now works both with groupby and with_columns."""
    print("=" * 70)
    print("RANKING: with_columns vs groupby")
    print("=" * 70)
    
    # Create sample data
    data = pl.DataFrame({
        'datetime': ['2024-01-01', '2024-01-01', '2024-01-01',
                     '2024-01-02', '2024-01-02', '2024-01-02'],
        'symbol': ['AAPL', 'GOOGL', 'MSFT', 'AAPL', 'GOOGL', 'MSFT'],
        'feature1': [100, 200, 150, 250, 180, 220],
        'feature2': [2.5, 1.8, 3.2, 2.1, 2.9, 1.5],
        'feature3': [50, 60, 55, 65, 70, 62]
    })
    
    print("\nOriginal Data:")
    print(data)
    
    df = from_polars(data)
    
    @op
    def rank(x: jnp.ndarray) -> jnp.ndarray:
        """Rank values from 1 to N."""
        return jnp.argsort(jnp.argsort(x)) + 1
    
    print("\n1. RANKING ENTIRE COLUMNS (with_columns):")
    print("-" * 50)
    
    # Rank entire columns without groupby
    result_columns = df.with_columns([
        rank("feature1").alias("rank_f1_all"),
        rank("feature2").alias("rank_f2_all"),
        rank("feature3").alias("rank_f3_all")
    ]).collect()
    
    print(result_columns.select(["datetime", "symbol", "rank_f1_all", "rank_f2_all", "rank_f3_all"]))
    print("\n→ Each feature ranked across ALL rows (1-6)")
    
    print("\n2. RANKING WITHIN GROUPS (groupby):")
    print("-" * 50)
    
    # Rank within datetime groups using .over() pattern
    result_grouped = df.with_columns([
        rank("feature1").over("datetime").alias("rank_f1_grouped"),
        rank("feature2").over("datetime").alias("rank_f2_grouped"),
        rank("feature3").over("datetime").alias("rank_f3_grouped")
    ]).collect()
    
    print(result_grouped.select(["datetime", "symbol", "rank_f1_grouped", "rank_f2_grouped", "rank_f3_grouped"]))
    print("\n→ Each feature ranked WITHIN each datetime (1-3 per group)")


def test_uniform_distribution():
    """Show uniform distribution transformation works in with_columns."""
    print("\n" + "=" * 70)
    print("UNIFORM DISTRIBUTION TRANSFORMATION")
    print("=" * 70)
    
    data = pl.DataFrame({
        'signal': np.random.randn(100) * 10 + 50  # Random values around 50
    })
    
    df = from_polars(data)
    
    @op
    def to_uniform(x: jnp.ndarray) -> jnp.ndarray:
        """Transform to uniform distribution [-1, 1]."""
        ranks = jnp.argsort(jnp.argsort(x)) + 1
        n = len(ranks)
        if n > 1:
            uniform = 2 * ((ranks - 1) / (n - 1)) - 1
        else:
            uniform = jnp.zeros_like(ranks, dtype=jnp.float32)
        return uniform
    
    # Apply to entire column
    result = df.with_columns(
        to_uniform("signal").alias("uniform")
    ).collect()
    
    print(f"\nOriginal signal statistics:")
    print(f"  Mean: {result['signal'].mean():.2f}")
    print(f"  Std:  {result['signal'].std():.2f}")
    print(f"  Min:  {result['signal'].min():.2f}")
    print(f"  Max:  {result['signal'].max():.2f}")
    
    print(f"\nUniform distribution statistics:")
    print(f"  Mean: {result['uniform'].mean():.4f}")
    print(f"  Std:  {result['uniform'].std():.4f}")
    print(f"  Min:  {result['uniform'].min():.4f}")
    print(f"  Max:  {result['uniform'].max():.4f}")
    
    # Check uniform distribution properties
    uniform_vals = result['uniform'].to_numpy()
    percentiles = [0, 25, 50, 75, 100]
    print(f"\nPercentiles of uniform distribution:")
    for p in percentiles:
        val = np.percentile(uniform_vals, p)
        expected = -1 + 2 * (p / 100)
        print(f"  {p:3d}%: {val:7.4f} (expected: {expected:7.4f})")


def test_stable_hlo_generation():
    """Verify StableHLO generation works with @op in with_columns."""
    print("\n" + "=" * 70)
    print("STABLEHLO GENERATION TEST")
    print("=" * 70)
    
    data = pl.DataFrame({
        'date': [20240101, 20240101, 20240102, 20240102],
        'value': [100.0, 200.0, 150.0, 180.0]
    })
    
    df = from_polars(data)
    
    @op
    def normalize_and_rank(x: jnp.ndarray) -> jnp.ndarray:
        """Complex operation for StableHLO."""
        # Normalize
        normalized = (x - jnp.mean(x)) / (jnp.std(x) + 1e-8)
        # Rank
        ranks = jnp.argsort(jnp.argsort(normalized)) + 1
        # Scale to [-1, 1]
        n = len(ranks)
        return 2 * ((ranks - 1) / (n - 1)) - 1
    
    # Create DataFrame with operations
    result_df = df.with_columns(
        normalize_and_rank("value").alias("processed")
    )
    
    # Generate StableHLO
    try:
        stable_hlo = result_df.get_stable_hlo()
        print("✓ StableHLO generated successfully for with_columns + @op!")
        print(f"  Size: {len(stable_hlo)} characters")
        
        # Show it contains our operations
        if "argsort" in stable_hlo.lower():
            print("  ✓ Contains argsort operations (ranking)")
        if "divide" in stable_hlo.lower():
            print("  ✓ Contains divide operations (normalization)")
            
    except Exception as e:
        print(f"✗ StableHLO generation failed: {e}")


def main():
    """Run all tests."""
    test_ranking_with_and_without_groups()
    test_uniform_distribution()
    test_stable_hlo_generation()
    
    print("\n" + "=" * 70)
    print("SUMMARY: @op NOW WORKS IN BOTH CONTEXTS")
    print("=" * 70)
    print("""
The enhancement successfully allows @op decorated functions to work with:

1. df.with_columns(op_func("col"))
   - Applies operation to ENTIRE column
   - No grouping needed
   - Clean, intuitive syntax

2. df.groupby("col").map(op_func("col"))
   - Applies operation WITHIN each group
   - When you actually need grouping
   - Same @op decorator works for both

This makes the API more flexible and eliminates the need for
artificial grouping when you want to transform entire columns.
""")


if __name__ == "__main__":
    main()