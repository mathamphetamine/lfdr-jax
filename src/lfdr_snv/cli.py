"""
Command-line interface for lfdr-snv.

Provides commands for calling variants and benchmarking performance.
"""

import click
import pandas as pd
import time
from pathlib import Path

from .core import LFDRVariantCaller
from .jax_core import JAXLFDRVariantCaller
from .io_utils import read_bam_readcount, write_vcf, read_vcf, load_ground_truth
from .metrics import compute_metrics, benchmark_summary


@click.group()
@click.version_option(version="0.1.0")
def main():
    """
    lfdr-snv: Fast Empirical Bayes LFDR-based SNV calling

    \b
    Example usage:
      # Call variants
      lfdr-snv call --readcounts input.txt --output variants.vcf

      # Benchmark against truth set
      lfdr-snv benchmark --calls variants.vcf --truth known.vcf
    """
    pass


@main.command()
@click.option(
    '--readcounts',
    required=True,
    type=click.Path(exists=True),
    help='Input file in bam-readcount format'
)
@click.option(
    '--output',
    required=True,
    type=click.Path(),
    help='Output VCF file'
)
@click.option(
    '--regions',
    type=click.Path(exists=True),
    help='BED file with regions to analyze'
)
@click.option(
    '--lfdr-threshold',
    default=0.01,
    type=float,
    help='LFDR cutoff for calling variants (default: 0.01)'
)
@click.option(
    '--pi0-initial',
    default=0.95,
    type=float,
    help='Initial estimate of non-variant proportion (default: 0.95)'
)
@click.option(
    '--bq-threshold',
    default=20.0,
    type=float,
    help='Minimum base quality (default: 20)'
)
@click.option(
    '--mq-threshold',
    default=20.0,
    type=float,
    help='Minimum mapping quality (default: 20)'
)
@click.option(
    '--depth-threshold',
    default=10,
    type=int,
    help='Minimum read depth (default: 10)'
)
@click.option(
    '--use-jax',
    is_flag=True,
    help='Use JAX-accelerated version (faster)'
)
@click.option(
    '--reference',
    default='unknown',
    help='Reference genome name for VCF header'
)
@click.option(
    '--sample',
    default='SAMPLE',
    help='Sample name for VCF'
)
@click.option(
    '--verbose',
    is_flag=True,
    help='Print detailed progress'
)
def call(
    readcounts,
    output,
    regions,
    lfdr_threshold,
    pi0_initial,
    bq_threshold,
    mq_threshold,
    depth_threshold,
    use_jax,
    reference,
    sample,
    verbose
):
    """
    Call variants from sequencing data.

    Reads bam-readcount format input and outputs variants in VCF format.
    """
    click.echo(f"Reading data from {readcounts}...")

    # Read data
    data = read_bam_readcount(readcounts, regions=regions)

    click.echo(f"Loaded {len(data)} sites")

    # Initialize caller
    if use_jax:
        click.echo("Using JAX-accelerated implementation")
        caller = JAXLFDRVariantCaller(
            bq_threshold=bq_threshold,
            mq_threshold=mq_threshold,
            pi0_initial=pi0_initial,
            lfdr_threshold=lfdr_threshold,
            depth_threshold=depth_threshold
        )
    else:
        click.echo("Using NumPy implementation")
        caller = LFDRVariantCaller(
            bq_threshold=bq_threshold,
            mq_threshold=mq_threshold,
            pi0_initial=pi0_initial,
            lfdr_threshold=lfdr_threshold,
            depth_threshold=depth_threshold
        )

    # Call variants
    click.echo("Estimating LFDR...")
    start_time = time.time()

    results = caller.call_variants(data, verbose=verbose)

    runtime = time.time() - start_time

    # Report results
    n_variants = results['is_variant'].sum()
    pi0 = results['pi0'].iloc[0]

    click.echo(f"\nCompleted in {runtime:.2f} seconds")
    click.echo(f"π₀ estimate: {pi0:.4f}")
    click.echo(f"Variants called: {n_variants}")

    # Write VCF
    click.echo(f"Writing variants to {output}...")
    write_vcf(results, output, reference=reference, sample_name=sample)

    click.echo("Done!")


@main.command()
@click.option(
    '--calls',
    required=True,
    type=click.Path(exists=True),
    help='Called variants VCF file'
)
@click.option(
    '--truth',
    required=True,
    type=click.Path(exists=True),
    help='Ground truth variants VCF file'
)
@click.option(
    '--output',
    type=click.Path(),
    help='Output CSV file for metrics (optional)'
)
@click.option(
    '--method-name',
    default='LFDR-SNV',
    help='Method name for report'
)
@click.option(
    '--position-tolerance',
    default=0,
    type=int,
    help='Position matching tolerance in bp (default: 0 = exact match)'
)
def benchmark(calls, truth, output, method_name, position_tolerance):
    """
    Benchmark variant calls against ground truth.

    Computes precision, recall, and F1 score.
    """
    click.echo(f"Loading called variants from {calls}...")
    calls_df = read_vcf(calls)

    click.echo(f"Loading ground truth from {truth}...")
    truth_df = read_vcf(truth)

    click.echo(f"Called variants: {len(calls_df)}")
    click.echo(f"True variants: {len(truth_df)}")

    # Compute metrics
    click.echo("\nComputing metrics...")
    metrics = compute_metrics(calls_df, truth_df, position_tolerance)

    # Display results
    click.echo("\n" + "=" * 50)
    click.echo(f"Benchmark Results: {method_name}")
    click.echo("=" * 50)
    click.echo(f"True Positives:  {metrics['tp']}")
    click.echo(f"False Positives: {metrics['fp']}")
    click.echo(f"False Negatives: {metrics['fn']}")
    click.echo(f"Precision:       {metrics['precision']:.4f}")
    click.echo(f"Recall:          {metrics['recall']:.4f}")
    click.echo(f"F1 Score:        {metrics['f1']:.4f}")
    click.echo("=" * 50)

    # Save to file if requested
    if output:
        summary = benchmark_summary(calls_df, truth_df, method_name)
        summary.to_csv(output, index=False)
        click.echo(f"\nMetrics saved to {output}")


@main.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option(
    '--use-jax/--no-jax',
    default=False,
    help='Compare NumPy vs JAX performance'
)
@click.option(
    '--n-iterations',
    default=5,
    type=int,
    help='Number of benchmark iterations (default: 5)'
)
def profile(input_file, use_jax, n_iterations):
    """
    Profile performance on a dataset.

    Measures runtime and memory usage.
    """
    click.echo(f"Loading data from {input_file}...")
    data = read_bam_readcount(input_file)
    click.echo(f"Loaded {len(data)} sites")

    # NumPy version
    click.echo("\nBenchmarking NumPy implementation...")
    caller_numpy = LFDRVariantCaller()

    times_numpy = []
    for i in range(n_iterations):
        start = time.time()
        _ = caller_numpy.estimate_lfdr(data, verbose=False)
        elapsed = time.time() - start
        times_numpy.append(elapsed)
        click.echo(f"  Iteration {i+1}: {elapsed:.3f}s")

    mean_numpy = sum(times_numpy) / len(times_numpy)
    std_numpy = (sum((t - mean_numpy)**2 for t in times_numpy) / len(times_numpy))**0.5

    click.echo(f"NumPy: {mean_numpy:.3f} ± {std_numpy:.3f}s")

    # JAX version
    if use_jax:
        click.echo("\nBenchmarking JAX implementation...")
        caller_jax = JAXLFDRVariantCaller()

        times_jax = []
        for i in range(n_iterations):
            start = time.time()
            _ = caller_jax.estimate_lfdr(data, verbose=False)
            elapsed = time.time() - start
            times_jax.append(elapsed)
            click.echo(f"  Iteration {i+1}: {elapsed:.3f}s")

        mean_jax = sum(times_jax) / len(times_jax)
        std_jax = (sum((t - mean_jax)**2 for t in times_jax) / len(times_jax))**0.5

        click.echo(f"JAX: {mean_jax:.3f} ± {std_jax:.3f}s")

        speedup = mean_numpy / mean_jax
        click.echo(f"\nSpeedup: {speedup:.2f}x")


if __name__ == '__main__':
    main()
