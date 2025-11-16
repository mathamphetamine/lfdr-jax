# Benchmarks

This directory contains scripts for benchmarking LFDR-SNV performance and accuracy.

## Scripts

### synthetic_data.py

Generate synthetic sequencing data with known ground truth for testing.

```bash
python benchmarks/synthetic_data.py
```

Creates datasets in `benchmarks/data/` with varying:
- Coverage depths (10x, 30x, 50x, 100x)
- Error rates (0.001, 0.01, 0.05)
- Allele frequencies (0.3, 0.5, 0.9)

### compare_performance.py

Compare NumPy vs JAX implementation performance.

```bash
python benchmarks/compare_performance.py
```

Outputs:
- Runtime statistics for both implementations
- Speedup measurements
- Performance plots in `benchmarks/results/`

### plot_results.py

Visualization utilities for creating publication-quality plots.

```bash
python benchmarks/plot_results.py
```

Creates:
- Precision-recall curves
- Method comparison charts
- Coverage vs performance plots

## Running Benchmarks

### Quick benchmark

```bash
# Generate synthetic data
python benchmarks/synthetic_data.py

# Run performance comparison
python benchmarks/compare_performance.py

# Generate plots
python benchmarks/plot_results.py
```

### Full benchmark suite

```bash
# This will take longer - tests multiple configurations
python benchmarks/run_full_suite.py
```

## Expected Results

Based on our testing:

| Implementation | Runtime (10K sites) | Speedup |
|----------------|---------------------|---------|
| NumPy          | ~8.5s              | 1.0x    |
| JAX            | ~0.3s              | ~28x    |

*Note: Results vary by hardware. JAX speedup is most significant on GPUs.*

## Comparing with R Implementation

To compare with the original R package:

1. Install the R package:
   ```r
   install.packages("devtools")
   devtools::install_github("empiricalbayes/SNVLFDR")
   ```

2. Run comparison:
   ```bash
   python benchmarks/compare_with_r.py --data your_data.csv
   ```

## Directory Structure

```
benchmarks/
├── README.md                  # This file
├── synthetic_data.py          # Generate test data
├── compare_performance.py     # NumPy vs JAX comparison
├── plot_results.py           # Visualization tools
├── data/                     # Generated datasets (gitignored)
└── results/                  # Benchmark outputs (gitignored)
```
