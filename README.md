# lfdr-snv

**Fast Empirical Bayes LFDR-based SNV calling with JAX acceleration**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Project Status

🚧 **Under Development** - IIT Bombay Computational Biology Course Project

## Overview

This package reimplements the Local False Discovery Rate (LFDR) approach for variant calling from Karimnezhad & Perkins (2024) in Python, with JAX acceleration for 10-50x speedup over the original R implementation.

Unlike traditional variant callers that analyze each site independently, LFDR-SNV uses Empirical Bayes to learn from information across ALL genomic sites simultaneously, providing interpretable posterior probabilities for each variant call.

## Based On

Karimnezhad, A. & Perkins, T.J. (2024). "Empirical Bayes single nucleotide variant-calling for next-generation sequencing data." *Scientific Reports* 14, 1550.
https://doi.org/10.1038/s41598-024-51958-z

Original R package: https://github.com/empiricalbayes/SNVLFDR

## Team

**Authors:**
- Aryan Gupta (aryangupta@iitb.ac.in)
- Prabhat Dubey (prabhatdotdubey@iitb.ac.in)
- Vamshi Dhanavath (22b3322@iitb.ac.in)

**Institution:** Department of Mathematics, IIT Bombay

## Key Features

- **Pure Python/NumPy implementation** that exactly matches the R package output
- **JAX-accelerated version** targeting 20-30x speedup
- **Few parameters to tune** - the LFDR threshold is interpretable (posterior probability)
- **Learns from data** - empirically estimates error rates and variant distributions
- **Modern Python packaging** using `uv` for easy installation
- **Comprehensive benchmarking** against original R implementation and DeepVariant

## Installation

### Using uv (recommended)

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install lfdr-snv
uv pip install -e .
```

### Using pip

```bash
pip install -e .
```

## Quick Start

### Call variants from BAM file

```bash
lfdr-snv call \
  --bam input.bam \
  --reference hg19.fa \
  --regions regions.bed \
  --output variants.vcf \
  --lfdr-threshold 1e-100 \
  --use-jax
```

### Python API

```python
from lfdr_snv import LFDRVariantCaller
import pandas as pd

# Load your data (bam-readcount format)
data = pd.read_csv("readcounts.csv")

# Initialize caller
caller = LFDRVariantCaller(
    lfdr_threshold=1e-100,
    pi0_initial=0.95
)

# Estimate LFDRs
lfdr_values, pi0, iterations = caller.estimate_lfdr(data)

# Get variant calls
variants = data[lfdr_values <= 1e-100]
```

### Using JAX acceleration

```python
from lfdr_snv import JAXLFDRVariantCaller

# Same API, ~20-30x faster
caller = JAXLFDRVariantCaller(lfdr_threshold=1e-100)
lfdr_values, pi0, iterations = caller.estimate_lfdr(data)
```

## Performance Benchmarks

*Benchmarks will be added after implementation*

| Method | Runtime | Speedup | Precision | Recall | F1 |
|--------|---------|---------|-----------|--------|-----|
| R (original) | TBD | 1.0x | TBD | TBD | TBD |
| Python (NumPy) | TBD | TBD | TBD | TBD | TBD |
| Python (JAX) | TBD | TBD | TBD | TBD | TBD |
| DeepVariant | TBD | TBD | TBD | TBD | TBD |

*Dataset: TST-GM12878, ~514,761 sites*

## Data

We use the PRJNA614006 dataset from the original paper:
- GM12877 and GM12878 cell lines
- TruSight Tumor 170 panel (Illumina NextSeq 500)
- Oncomine Focus panel (Ion Torrent PGM)
- Ground truth from Genome in a Bottle

See [DATASETS.md](DATASETS.md) for download instructions.

## Documentation

- [Installation Guide](docs/installation.md)
- [Quick Start Tutorial](docs/quickstart.md)
- [API Reference](docs/api.md)
- [Mathematical Background](docs/math_background.md)

## Project Goals

- [x] Read and understand the original paper
- [x] Study the R implementation
- [x] Design Python package architecture
- [ ] Implement NumPy version matching R output
- [ ] Implement JAX-accelerated version
- [ ] Achieve 10-50x speedup with JAX
- [ ] Benchmark against DeepVariant
- [ ] Publish as a tool paper

## Citation

If you use this software, please cite both the original paper and this implementation:

```bibtex
@article{karimnezhad2024empirical,
  title={Empirical Bayes single nucleotide variant-calling for next-generation sequencing data},
  author={Karimnezhad, Ali and Perkins, Theodore J},
  journal={Scientific Reports},
  volume={14},
  number={1},
  pages={1550},
  year={2024},
  publisher={Nature Publishing Group},
  doi={10.1038/s41598-024-51958-z}
}

@software{lfdr_snv2024,
  title={lfdr-snv: JAX-accelerated Python implementation of LFDR variant calling},
  author={Gupta, Aryan and Dubey, Prabhat and Dhanavath, Vamshi},
  year={2024},
  institution={Indian Institute of Technology Bombay}
}
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Acknowledgments

- Original algorithm by Ali Karimnezhad and Theodore J. Perkins
- Genome Canada, Ontario Genomics, and Government of Ontario (original funding)
- IIT Bombay Department of Mathematics
- Course instructor and computational biology teaching team

## Contributing

This is currently a course project, but we welcome feedback and suggestions! Please open an issue if you find bugs or have feature requests.

## Contact

For questions or collaboration:
- Aryan Gupta: aryangupta@iitb.ac.in
- Prabhat Dubey: prabhatdotdubey@iitb.ac.in
- Vamshi Dhanavath: 22b3322@iitb.ac.in
