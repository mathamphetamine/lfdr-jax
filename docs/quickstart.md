# Quick Start Guide

## Installation

```bash
# Using uv (recommended)
uv pip install -e .

# Or using pip
pip install -e .
```

## Basic Usage

### 1. Call Variants from Command Line

```bash
lfdr-snv call \
  --readcounts data/sample.txt \
  --output variants.vcf \
  --lfdr-threshold 0.01 \
  --use-jax
```

### 2. Python API - Basic Example

```python
from lfdr_snv import LFDRVariantCaller
import pandas as pd

# Load your data
data = pd.read_csv("readcounts.csv")

# Initialize caller
caller = LFDRVariantCaller(
    lfdr_threshold=0.01,  # Adjust this to control sensitivity
    pi0_initial=0.95       # Initial estimate of non-variant proportion
)

# Call variants
results = caller.call_variants(data, verbose=True)

# Get variants
variants = results[results['is_variant']]
print(f"Called {len(variants)} variants")
```

### 3. Using JAX for Speed

```python
from lfdr_snv import JAXLFDRVariantCaller

# Same API, much faster!
caller = JAXLFDRVariantCaller(lfdr_threshold=0.01)
results = caller.call_variants(data, verbose=True)
```

## Input Data Format

LFDR-SNV expects data in **bam-readcount format**. Each row represents a genomic site:

```
chr1  12345  A  100  A:70:30:35:0.98  C:20:28:33:0.95  G:8:25:30:0.92  T:2:20:28:0.90
```

Or as CSV with columns:
- `CHR`: Chromosome
- `POS`: Position
- `Ref`: Reference base
- `Alt`: Alternative base
- `Ct.Ref`: Reference read count
- `Ct.Alt`: Alternative read count
- `Ct.Alt1`, `Ct.Alt2`: Other alternative counts
- `Ave.Base.Q.Ref`, `Ave.Base.Q.Alt`: Average base qualities
- `Ave.Map.Q.Ref`, `Ave.Map.Q.Alt`: Average mapping qualities

## Tuning Parameters

### LFDR Threshold

This is the main parameter to tune:

- **Strict (high precision)**: `1e-100` to `1e-10`
- **Moderate**: `1e-5` to `0.01`
- **Lenient (high recall)**: `0.01` to `0.1`

```python
# High precision, may miss some variants
caller = LFDRVariantCaller(lfdr_threshold=1e-100)

# Balanced
caller = LFDRVariantCaller(lfdr_threshold=0.01)

# High recall, may have false positives
caller = LFDRVariantCaller(lfdr_threshold=0.1)
```

### Quality Thresholds

```python
caller = LFDRVariantCaller(
    bq_threshold=20.0,     # Minimum base quality
    mq_threshold=20.0,     # Minimum mapping quality
    depth_threshold=10     # Minimum coverage
)
```

## Benchmarking Your Results

```python
from lfdr_snv.io_utils import read_vcf
from lfdr_snv.metrics import compute_metrics

# Load ground truth
truth = read_vcf("ground_truth.vcf")

# Load your calls
calls = read_vcf("my_calls.vcf")

# Compute metrics
metrics = compute_metrics(calls, truth)

print(f"Precision: {metrics['precision']:.3f}")
print(f"Recall: {metrics['recall']:.3f}")
print(f"F1: {metrics['f1']:.3f}")
```

## Common Workflows

### Workflow 1: From BAM to VCF

```bash
# 1. Generate readcounts from BAM
bam-readcount -f reference.fa -l regions.bed sample.bam > readcounts.txt

# 2. Call variants
lfdr-snv call \
  --readcounts readcounts.txt \
  --output variants.vcf \
  --use-jax

# 3. Benchmark (optional)
lfdr-snv benchmark \
  --calls variants.vcf \
  --truth known_variants.vcf
```

### Workflow 2: Comparing Multiple Thresholds

```python
import pandas as pd
from lfdr_snv import LFDRVariantCaller

data = pd.read_csv("readcounts.csv")
thresholds = [1e-10, 1e-5, 0.01, 0.1]

for threshold in thresholds:
    caller = LFDRVariantCaller(lfdr_threshold=threshold)
    results = caller.call_variants(data, verbose=False)

    n_variants = results['is_variant'].sum()
    print(f"Threshold {threshold:.2e}: {n_variants} variants")
```

## Next Steps

- See [examples/quickstart.py](../examples/quickstart.py) for complete examples
- Read [API documentation](api.md) for detailed reference
- Check [benchmarks/](../benchmarks/) for performance comparisons
- Read the [original paper](https://doi.org/10.1038/s41598-024-51958-z) for mathematical details
