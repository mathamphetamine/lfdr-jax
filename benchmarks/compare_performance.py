"""
Compare performance of NumPy vs JAX implementations.

Measures runtime and memory usage on benchmark datasets.
"""

import time
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from lfdr_snv.core import LFDRVariantCaller
from lfdr_snv.jax_core import JAXLFDRVariantCaller
from synthetic_data import generate_synthetic_dataset


def benchmark_implementation(
    caller,
    data: pd.DataFrame,
    n_runs: int = 5
) -> dict:
    """
    Benchmark a single implementation.

    Args:
        caller: Variant caller instance
        data: Input data
        n_runs: Number of benchmark runs

    Returns:
        Dictionary with timing statistics
    """
    times = []

    # Warmup run
    _ = caller.estimate_lfdr(data, verbose=False)

    # Timed runs
    for _ in range(n_runs):
        start = time.time()
        _ = caller.estimate_lfdr(data, verbose=False)
        elapsed = time.time() - start
        times.append(elapsed)

    return {
        'mean': np.mean(times),
        'std': np.std(times),
        'min': np.min(times),
        'max': np.max(times)
    }


def compare_numpy_vs_jax(
    n_sites_list: list = [1000, 5000, 10000, 50000],
    output_dir: str = "benchmarks/results"
) -> pd.DataFrame:
    """
    Compare NumPy and JAX performance across different dataset sizes.

    Args:
        n_sites_list: List of dataset sizes to test
        output_dir: Directory to save results

    Returns:
        DataFrame with benchmark results
    """
    results = []

    for n_sites in n_sites_list:
        print(f"\nBenchmarking with {n_sites} sites...")

        # Generate data
        data = generate_synthetic_dataset(
            n_sites=n_sites,
            n_variants=int(n_sites * 0.01),
            coverage=50
        )

        print(f"  Testing NumPy...")
        caller_numpy = LFDRVariantCaller()
        stats_numpy = benchmark_implementation(caller_numpy, data, n_runs=5)

        print(f"  Testing JAX...")
        caller_jax = JAXLFDRVariantCaller()
        stats_jax = benchmark_implementation(caller_jax, data, n_runs=5)

        speedup = stats_numpy['mean'] / stats_jax['mean']

        print(f"  NumPy: {stats_numpy['mean']:.3f} ± {stats_numpy['std']:.3f}s")
        print(f"  JAX:   {stats_jax['mean']:.3f} ± {stats_jax['std']:.3f}s")
        print(f"  Speedup: {speedup:.2f}x")

        results.append({
            'n_sites': n_sites,
            'numpy_mean': stats_numpy['mean'],
            'numpy_std': stats_numpy['std'],
            'jax_mean': stats_jax['mean'],
            'jax_std': stats_jax['std'],
            'speedup': speedup
        })

    df = pd.DataFrame(results)

    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path / 'performance_comparison.csv', index=False)

    return df


def plot_performance_comparison(
    results: pd.DataFrame,
    output_dir: str = "benchmarks/results"
):
    """
    Create performance comparison plots.

    Args:
        results: DataFrame from compare_numpy_vs_jax
        output_dir: Directory to save plots
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Set style
    sns.set_style("whitegrid")

    # Runtime comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Runtime vs dataset size
    ax1.errorbar(results['n_sites'], results['numpy_mean'],
                yerr=results['numpy_std'], label='NumPy',
                marker='o', capsize=5, linewidth=2)
    ax1.errorbar(results['n_sites'], results['jax_mean'],
                yerr=results['jax_std'], label='JAX',
                marker='s', capsize=5, linewidth=2)

    ax1.set_xlabel('Number of Sites', fontsize=12)
    ax1.set_ylabel('Runtime (seconds)', fontsize=12)
    ax1.set_title('Runtime Comparison: NumPy vs JAX', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Speedup
    ax2.plot(results['n_sites'], results['speedup'],
            marker='D', linewidth=2, markersize=8, color='green')
    ax2.axhline(y=1, color='red', linestyle='--', label='No speedup')

    ax2.set_xlabel('Number of Sites', fontsize=12)
    ax2.set_ylabel('Speedup (NumPy / JAX)', fontsize=12)
    ax2.set_title('JAX Speedup Over NumPy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / 'performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nPlots saved to {output_path}")


def main():
    """Run complete performance comparison."""
    print("=" * 60)
    print("LFDR-SNV Performance Benchmark: NumPy vs JAX")
    print("=" * 60)

    # Run benchmarks
    results = compare_numpy_vs_jax(
        n_sites_list=[1000, 5000, 10000, 25000],
        output_dir="benchmarks/results"
    )

    # Create plots
    plot_performance_comparison(results, output_dir="benchmarks/results")

    # Print summary
    print("\n" + "=" * 60)
    print("Summary:")
    print("=" * 60)
    print(f"Average speedup: {results['speedup'].mean():.2f}x")
    print(f"Max speedup: {results['speedup'].max():.2f}x at {results.loc[results['speedup'].idxmax(), 'n_sites']:.0f} sites")
    print("=" * 60)


if __name__ == '__main__':
    main()
