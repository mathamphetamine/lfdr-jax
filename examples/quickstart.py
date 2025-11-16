"""
Quick start example for lfdr-snv.

Demonstrates basic usage of the LFDR variant caller.
"""

import numpy as np
import pandas as pd
from lfdr_snv import LFDRVariantCaller, JAXLFDRVariantCaller
from lfdr_snv.metrics import compute_metrics


def create_example_data():
    """Create example sequencing data."""
    np.random.seed(42)

    print("Creating example dataset...")

    data = []

    # Add 10 true variant sites (high alternative allele frequency)
    for i in range(10):
        data.append({
            'CHR': 'chr1',
            'POS': i + 1000,
            'Ref': 'A',
            'Alt': 'C',
            'Depth': 100,
            'Ct.Ref': 25,
            'Ct.Alt': 73,
            'Ct.Alt1': 1,
            'Ct.Alt2': 1,
            'Ave.Base.Q.Ref': 35.0,
            'Ave.Base.Q.Alt': 35.0,
            'Ave.Map.Q.Ref': 40.0,
            'Ave.Map.Q.Alt': 40.0,
        })

    # Add 90 non-variant sites (mostly reference reads)
    for i in range(10, 100):
        data.append({
            'CHR': 'chr1',
            'POS': i + 1000,
            'Ref': 'A',
            'Alt': 'C',
            'Depth': 100,
            'Ct.Ref': 97,
            'Ct.Alt': 2,
            'Ct.Alt1': 1,
            'Ct.Alt2': 0,
            'Ave.Base.Q.Ref': 35.0,
            'Ave.Base.Q.Alt': 20.0,
            'Ave.Map.Q.Ref': 40.0,
            'Ave.Map.Q.Alt': 20.0,
        })

    return pd.DataFrame(data)


def example_basic_usage():
    """Example 1: Basic variant calling."""
    print("\n" + "=" * 60)
    print("Example 1: Basic Variant Calling")
    print("=" * 60)

    # Create sample data
    data = create_example_data()
    print(f"Dataset: {len(data)} sites")

    # Initialize caller
    caller = LFDRVariantCaller(
        lfdr_threshold=0.05,
        pi0_initial=0.95
    )

    # Call variants
    print("\nCalling variants...")
    results = caller.call_variants(data, verbose=True)

    # Display results
    variants = results[results['is_variant']]
    print(f"\n{len(variants)} variants called")

    print("\nTop 5 variant sites:")
    print(variants[['CHR', 'POS', 'Ct.Ref', 'Ct.Alt', 'LFDR']].head())


def example_jax_acceleration():
    """Example 2: Using JAX for speedup."""
    print("\n" + "=" * 60)
    print("Example 2: JAX-Accelerated Variant Calling")
    print("=" * 60)

    data = create_example_data()

    # JAX caller
    print("\nUsing JAX implementation...")
    caller_jax = JAXLFDRVariantCaller(lfdr_threshold=0.05)

    import time
    start = time.time()
    results = caller_jax.call_variants(data, verbose=True)
    elapsed = time.time() - start

    print(f"\nCompleted in {elapsed:.3f} seconds")
    print(f"Variants called: {results['is_variant'].sum()}")


def example_parameter_tuning():
    """Example 3: Tuning LFDR threshold."""
    print("\n" + "=" * 60)
    print("Example 3: Parameter Tuning")
    print("=" * 60)

    data = create_example_data()

    thresholds = [1e-10, 1e-5, 0.01, 0.1, 0.5]

    print("\nTesting different LFDR thresholds:")
    print(f"{'Threshold':<15} {'Variants Called':<20} {'π₀ Estimate':<15}")
    print("-" * 50)

    for threshold in thresholds:
        caller = LFDRVariantCaller(lfdr_threshold=threshold)
        results = caller.call_variants(data, verbose=False)

        n_variants = results['is_variant'].sum()
        pi0 = results['pi0'].iloc[0]

        print(f"{threshold:<15.2e} {n_variants:<20} {pi0:<15.4f}")


def example_benchmarking():
    """Example 4: Benchmarking against ground truth."""
    print("\n" + "=" * 60)
    print("Example 4: Benchmarking Against Ground Truth")
    print("=" * 60)

    data = create_example_data()

    # Create ground truth (first 10 sites are true variants)
    ground_truth = data.iloc[:10][['CHR', 'POS', 'Ref', 'Alt']].copy()
    ground_truth['REF'] = ground_truth['Ref']
    ground_truth['ALT'] = ground_truth['Alt']

    # Call variants
    caller = LFDRVariantCaller(lfdr_threshold=0.05)
    results = caller.call_variants(data, verbose=False)

    # Get calls
    calls = results[results['is_variant']][['CHR', 'POS', 'Ref', 'Alt']].copy()
    calls['REF'] = calls['Ref']
    calls['ALT'] = calls['Alt']

    # Compute metrics
    metrics = compute_metrics(calls, ground_truth)

    print("\nBenchmark Results:")
    print(f"  True Positives:  {metrics['tp']}")
    print(f"  False Positives: {metrics['fp']}")
    print(f"  False Negatives: {metrics['fn']}")
    print(f"  Precision:       {metrics['precision']:.3f}")
    print(f"  Recall:          {metrics['recall']:.3f}")
    print(f"  F1 Score:        {metrics['f1']:.3f}")


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("LFDR-SNV Quick Start Examples")
    print("=" * 60)

    # Run examples
    example_basic_usage()
    example_jax_acceleration()
    example_parameter_tuning()
    example_benchmarking()

    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()
