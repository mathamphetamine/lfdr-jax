"""
Generate synthetic sequencing data for benchmarking.

Creates datasets with known ground truth variants for testing accuracy.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_synthetic_site(
    is_variant: bool,
    coverage: int,
    error_rate: float,
    allele_freq: float = 0.5,
    base_quality: float = 30.0,
    mapping_quality: float = 40.0
) -> dict:
    """
    Generate a single synthetic sequencing site.

    Args:
        is_variant: Whether this is a true variant site
        coverage: Read depth
        error_rate: Sequencing error rate
        allele_freq: True allele frequency (if variant)
        base_quality: Base quality score
        mapping_quality: Mapping quality score

    Returns:
        Dictionary with site data
    """
    if is_variant:
        # Alternative allele should be present
        alt_count = np.random.binomial(coverage, allele_freq)
        ref_count = coverage - alt_count

        # Add some sequencing errors
        errors = np.random.binomial(coverage, error_rate)
        alt_count = max(0, alt_count - errors // 2)
        ref_count = max(0, ref_count - errors // 2)

    else:
        # Mostly reference reads
        ref_count = coverage
        alt_count = np.random.binomial(coverage, error_rate)
        ref_count -= alt_count

    # Other alternative bases (rare)
    alt1_count = np.random.binomial(max(1, coverage // 100), error_rate)
    alt2_count = np.random.binomial(max(1, coverage // 100), error_rate)

    # Quality scores with some variation
    bq_ref = base_quality + np.random.normal(0, 2)
    bq_alt = base_quality + np.random.normal(0, 2) if is_variant else base_quality - 5
    mq_ref = mapping_quality + np.random.normal(0, 3)
    mq_alt = mapping_quality + np.random.normal(0, 3) if is_variant else mapping_quality - 5

    return {
        'Ct.Ref': max(0, ref_count),
        'Ct.Alt': max(0, alt_count),
        'Ct.Alt1': alt1_count,
        'Ct.Alt2': alt2_count,
        'Ave.Base.Q.Ref': max(10, bq_ref),
        'Ave.Base.Q.Alt': max(10, bq_alt),
        'Ave.Map.Q.Ref': max(10, mq_ref),
        'Ave.Map.Q.Alt': max(10, mq_alt),
    }


def generate_synthetic_dataset(
    n_sites: int = 10000,
    n_variants: int = 100,
    coverage: int = 50,
    error_rate: float = 0.01,
    allele_freq: float = 0.5,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Generate a complete synthetic dataset.

    Args:
        n_sites: Total number of genomic sites
        n_variants: Number of true variant sites
        coverage: Mean read depth
        error_rate: Sequencing error rate
        allele_freq: Allele frequency for heterozygous variants
        random_seed: Random seed for reproducibility

    Returns:
        DataFrame with synthetic sequencing data and ground truth
    """
    np.random.seed(random_seed)

    # Randomly select variant positions
    variant_positions = np.random.choice(n_sites, n_variants, replace=False)
    variant_set = set(variant_positions)

    data = []

    for i in range(n_sites):
        is_variant = i in variant_set

        # Vary coverage slightly
        site_coverage = max(10, int(coverage + np.random.normal(0, coverage * 0.2)))

        # Generate site data
        site_data = generate_synthetic_site(
            is_variant=is_variant,
            coverage=site_coverage,
            error_rate=error_rate,
            allele_freq=allele_freq
        )

        # Add position information
        site_data.update({
            'CHR': 'chr1',
            'POS': i + 1000,
            'Ref': 'A',
            'Alt': 'C',
            'Depth': (site_data['Ct.Ref'] + site_data['Ct.Alt'] +
                     site_data['Ct.Alt1'] + site_data['Ct.Alt2']),
            'is_true_variant': is_variant
        })

        data.append(site_data)

    return pd.DataFrame(data)


def generate_benchmark_suite(output_dir: str = "benchmarks/data"):
    """
    Generate a suite of benchmark datasets with varying parameters.

    Creates datasets with different:
    - Coverage depths (10x, 30x, 50x, 100x)
    - Error rates (0.001, 0.01, 0.05)
    - Variant allele frequencies

    Args:
        output_dir: Directory to save datasets
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    configs = [
        # Vary coverage
        {"name": "coverage_10x", "coverage": 10, "error_rate": 0.01},
        {"name": "coverage_30x", "coverage": 30, "error_rate": 0.01},
        {"name": "coverage_50x", "coverage": 50, "error_rate": 0.01},
        {"name": "coverage_100x", "coverage": 100, "error_rate": 0.01},

        # Vary error rate
        {"name": "error_0.001", "coverage": 50, "error_rate": 0.001},
        {"name": "error_0.01", "coverage": 50, "error_rate": 0.01},
        {"name": "error_0.05", "coverage": 50, "error_rate": 0.05},

        # Vary allele frequency
        {"name": "af_0.3", "coverage": 50, "error_rate": 0.01, "allele_freq": 0.3},
        {"name": "af_0.5", "coverage": 50, "error_rate": 0.01, "allele_freq": 0.5},
        {"name": "af_0.9", "coverage": 50, "error_rate": 0.01, "allele_freq": 0.9},
    ]

    for config in configs:
        print(f"Generating {config['name']}...")

        dataset = generate_synthetic_dataset(
            n_sites=10000,
            n_variants=100,
            coverage=config['coverage'],
            error_rate=config['error_rate'],
            allele_freq=config.get('allele_freq', 0.5)
        )

        # Save dataset
        output_file = output_path / f"{config['name']}.csv"
        dataset.to_csv(output_file, index=False)

        # Save ground truth
        truth = dataset[dataset['is_true_variant']][['CHR', 'POS', 'Ref', 'Alt']]
        truth_file = output_path / f"{config['name']}_truth.csv"
        truth.to_csv(truth_file, index=False)

        print(f"  Saved to {output_file}")
        print(f"  True variants: {len(truth)}")

    print(f"\nGenerated {len(configs)} benchmark datasets in {output_path}")


if __name__ == '__main__':
    generate_benchmark_suite()
