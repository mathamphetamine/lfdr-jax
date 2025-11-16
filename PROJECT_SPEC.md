# LFDR-SNV Implementation Specification

## Project Overview

Reimplement the LFDR-based SNV calling algorithm from Karimnezhad & Perkins (2024) in Python with JAX acceleration.

**Original Paper**: "Empirical Bayes single nucleotide variant-calling for next-generation sequencing data"
- DOI: 10.1038/s41598-024-51958-z
- Published: Scientific Reports, January 2024
- Original R package: https://github.com/empiricalbayes/SNVLFDR

## Scientific Background

### The Problem

SNV calling from NGS data is challenging because:
1. Multiple variant callers disagree widely on real datasets
2. Existing tools require many hand-tuned parameters
3. Most methods don't provide interpretable confidence scores
4. Site-by-site calling ignores information across regions

### The Solution (LFDR Method)

Uses Empirical Bayes to estimate Local False Discovery Rate (LFDR):
- Learns model parameters without prior information
- Uses information across ALL sites simultaneously
- Provides interpretable probability scores (LFDR ∈ [0,1])
- Few parameters to tune

### Mathematical Model

**Error Model**:
```
e_i = 10^(-Q_i/10)
where Q_i = weighted average of base quality and mapping quality
```

**Multinomial Model** at site i with K_i reads:
- R_i = reference reads
- M_i = alternative (dominant) reads
- X1_i, X2_i = other alternative reads

**Probabilities** (given alternative allele frequency θ_i):
```
p_Ri = θ_i(e_i/3) + (1-θ_i)(1-e_i)      # Prob of reference read
p_Mi = θ_i(1-e_i) + (1-θ_i)(e_i/3)      # Prob of alternative read
p_X1i = p_X2i = e_i/3                    # Prob of other reads
```

**Null Likelihood** (Equation 1):
```
P(X_i | θ_i = 0) = Multinomial_coef × (1-e_i)^R_i × (e_i/3)^(K_i - R_i)
```

**Alternative Likelihood** (Equation 5 - empirical estimate):
```
P(X_i | θ_i > 0) ≈ (1/s) Σ_{θ_l ∈ Θ_s} Multinomial(X_i | θ_l, e_i)
```
where Θ_s is the set of empirical allele frequencies from suspected variants.

**LFDR** (Equation 3):
```
ψ_i = π₀ f₀(X_i) / [π₀ f₀(X_i) + (1-π₀) f₁(X_i)]
```
where:
- π₀ = proportion of non-variant sites
- f₀ = null likelihood
- f₁ = alternative likelihood

**EM Algorithm** (Algorithm 1 in paper):
1. Initialize π₀ (e.g., 0.95) and Θ_s (allele frequencies where M_i > 0)
2. Compute f₀ for all sites (constant during EM)
3. Repeat until convergence:
   a. Compute f₁ using current Θ_s
   b. Compute LFDR for all sites
   c. Update π₀ = mean(LFDR > threshold)
   d. Update Θ_s = {AF at sites where LFDR ≤ threshold}
4. Call variants where LFDR ≤ threshold

### Performance Targets

From paper results on TST-GM12878 (514,761 sites):
- Precision: ~0.95
- Recall: ~0.97
- Convergence: 3-7 iterations
- **Our target**: 10-50x faster than R with JAX

## Implementation Requirements

### Package Structure

```
lfdr-snv/
├── src/lfdr_snv/
│   ├── __init__.py
│   ├── core.py              # NumPy implementation
│   ├── jax_core.py          # JAX-accelerated version
│   ├── io_utils.py          # Data I/O (bam-readcount, VCF)
│   ├── metrics.py           # Evaluation metrics
│   └── cli.py               # Command-line interface
├── tests/
│   ├── test_core.py
│   ├── test_jax_core.py
│   └── test_integration.py
├── benchmarks/
│   ├── compare_with_r.py
│   ├── synthetic_data.py
│   └── plot_results.py
├── examples/
│   └── quickstart.py
├── docs/
│   └── api.md
├── pyproject.toml
├── README.md
└── LICENSE
```

### Core Implementation (core.py)

**Class: LFDRVariantCaller**

```python
class LFDRVariantCaller:
    def __init__(
        self,
        bq_threshold: float = 20.0,      # Min base quality
        mq_threshold: float = 20.0,      # Min mapping quality
        pi0_initial: float = 0.95,       # Initial π₀
        af_threshold: float = 0.01,      # Min allele frequency
        depth_threshold: int = 10,       # Min coverage
        lfdr_threshold: float = 0.01,    # LFDR cutoff
        epsilon: float = 0.001,          # EM convergence threshold
    )

    def compute_error_rate(data: pd.DataFrame) -> np.ndarray
        # e_i = 10^(-Q_i/10)

    def compute_f0(data: pd.DataFrame, error: np.ndarray) -> np.ndarray
        # Equation 1: null likelihood

    def compute_f1(data: pd.DataFrame, theta: np.ndarray, error: np.ndarray) -> np.ndarray
        # Equation 5: alternative likelihood

    def estimate_lfdr(data: pd.DataFrame) -> Tuple[np.ndarray, float, int]
        # Main EM algorithm
        # Returns: (LFDR values, final π₀, num iterations)
```

**Key Implementation Notes**:
1. Use log-space for multinomial coefficients (numerical stability)
2. The f1 calculation is the bottleneck - vectorize aggressively
3. Match R package output exactly (for validation)

### JAX Implementation (jax_core.py)

**Optimization Strategy**:

```python
import jax
import jax.numpy as jnp
from jax import jit, vmap

# JIT-compile individual site calculations
@jit
def compute_f0_site(R, M, X1, X2, error):
    # Equation 1 for single site

# Vectorize over all sites
compute_f0_vectorized = vmap(compute_f0_site, in_axes=(0,0,0,0,0))

# Vectorize over theta values for f1
compute_f1_site_all_theta = vmap(
    compute_f1_site_single_theta,
    in_axes=(None, None, None, None, None, None, 0)
)
```

**Performance Optimizations**:
1. Use `jax.scipy.special.gammaln` for log factorials
2. Batch process multinomial calculations
3. Enable 64-bit precision: `jax.config.update("jax_enable_x64", True)`
4. Pre-compile during warmup

### Data I/O (io_utils.py)

Must parse **bam-readcount format**:
```
chr1  12345  A  100  A:70:30:35:...  C:20:28:33:...  G:8:25:30:...  T:2:20:28:...
```

Parse into:
```python
{
    'CHR': 'chr1',
    'POS': 12345,
    'Ref': 'A',
    'Ct.Ref': 70,
    'Ct.Alt': 20,      # Dominant alternative
    'Ct.Alt1': 8,
    'Ct.Alt2': 2,
    'Ave.Base.Q.Ref': 35,
    'Ave.Map.Q.Ref': 30,
    # ... etc
}
```

### CLI (cli.py)

```bash
# Call variants
lfdr-snv call \
  --bam input.bam \
  --reference hg19.fa \
  --regions regions.bed \
  --output variants.vcf \
  --lfdr-threshold 1e-100 \
  --use-jax

# Benchmark
lfdr-snv benchmark \
  --ground-truth known_variants.vcf \
  --calls my_calls.vcf \
  --output metrics.csv
```

### Testing Requirements

1. **Unit tests**: Each function tested independently
2. **Numerical accuracy**: Python output matches R to 1e-10
3. **Performance tests**: JAX is 10x+ faster than NumPy
4. **Integration tests**: Full workflow on example data

## Data Sources

### Real Data (from paper)

- **BioProject**: PRJNA614006
- **SRA Accessions**:
  - TST170-GM12877: 6 replicates (SRX7968204-209)
  - TST170-GM12878: 6 replicates (SRX7968199-203, etc.)
  - OF-GM12877: 3 replicates (SRX7968200, etc.)
  - OF-GM12878: 3 replicates (SRX7968201-203)
- **Ground Truth**: Genome in a Bottle (phs001224.v1.p1)

### Data Processing Pipeline

1. Download FASTQ from SRA
2. Align with BWA or Isaac (for TST170)
3. Run bam-readcount to generate input format
4. Run LFDR caller

## Benchmarking Plan

### Comparison 1: R vs Python vs JAX

- Same input data
- Measure: runtime, memory, numerical agreement
- Expected: JAX 20-30x faster, identical output

### Comparison 2: vs DeepVariant

- Same BAM files
- Metrics: Precision, Recall, F1, Runtime
- Expected: Comparable accuracy, faster on targeted panels

### Synthetic Data

Generate with known ground truth:
- Coverage: 10x, 30x, 50x, 100x
- Error rates: 0.001, 0.01, 0.05
- Variant AFs: 0.5 (heterozygous), 1.0 (homozygous)

## Deliverables Checklist

- [ ] Complete Python package installable via `uv`
- [ ] Both NumPy and JAX implementations
- [ ] CLI tool functional
- [ ] Comprehensive README with benchmarks
- [ ] All tests passing (pytest)
- [ ] Example workflow
- [ ] Benchmark showing >10x speedup
- [ ] Comparison with DeepVariant
- [ ] Documentation (docstrings + API docs)

## References

1. Karimnezhad & Perkins (2024). https://doi.org/10.1038/s41598-024-51958-z
2. Original R package: https://github.com/empiricalbayes/SNVLFDR
3. Data: https://www.ncbi.nlm.nih.gov/bioproject/PRJNA614006
4. Genome in a Bottle: https://www.nist.gov/programs-projects/genome-bottle
