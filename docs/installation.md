# Installation Guide

## Requirements

- Python 3.9 or later
- NumPy, SciPy, Pandas
- JAX (optional, but recommended for speed)
- Click (for CLI)

## Quick Install

### Using uv (Recommended)

[uv](https://github.com/astral-sh/uv) is the fastest Python package installer:

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone repository
git clone https://github.com/mathamphetamine/lfdr-jax.git
cd lfdr-jax

# Install package
uv pip install -e .
```

### Using pip

```bash
git clone https://github.com/mathamphetamine/lfdr-jax.git
cd lfdr-jax
pip install -e .
```

## Install with Development Tools

```bash
# Install with dev dependencies
uv pip install -e ".[dev]"

# Or with pip
pip install -e ".[dev]"
```

This includes:
- pytest (testing)
- pytest-cov (coverage)
- black (formatting)
- ruff (linting)
- mypy (type checking)

## Install with Bioinformatics Tools

```bash
# Install with bio dependencies
uv pip install -e ".[bio]"
```

This adds:
- pysam (BAM/SAM file handling)
- cyvcf2 (fast VCF parsing)

## Verifying Installation

```bash
# Check CLI is available
lfdr-snv --version

# Run tests
pytest tests/

# Try example
python examples/quickstart.py
```

## Installing JAX

JAX installation depends on your system:

### CPU-only (all platforms)

```bash
pip install jax jaxlib
```

### GPU (CUDA)

```bash
# CUDA 12
pip install jax[cuda12]

# CUDA 11
pip install jax[cuda11]
```

### Apple Silicon (M1/M2)

```bash
pip install jax jaxlib
# Metal acceleration is automatically used
```

See [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html) for details.

## Optional Dependencies

### For working with real sequencing data

```bash
# Install bam-readcount (requires samtools)
conda install -c bioconda bam-readcount

# Or build from source
git clone https://github.com/genome/bam-readcount.git
cd bam-readcount
mkdir build && cd build
cmake ..
make
```

### For benchmarking

```bash
pip install matplotlib seaborn
```

## Troubleshooting

### JAX not found

If you get `ImportError: No module named 'jax'`:

```bash
pip install jax jaxlib
```

The package will work without JAX (using NumPy), but will be slower.

### Permission errors

If you get permission errors:

```bash
# Install in user mode
pip install --user -e .

# Or use a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e .
```

### Import errors

If imports fail after installation:

```bash
# Ensure package is in editable mode
pip install -e .

# Or add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/path/to/lfdr-jax/src"
```

## Uninstalling

```bash
pip uninstall lfdr-snv
```

## Platform-Specific Notes

### Linux

Standard installation should work. Install build tools if needed:

```bash
sudo apt-get install build-essential python3-dev
```

### macOS

Install Xcode command line tools:

```bash
xcode-select --install
```

### Windows

Install Microsoft C++ Build Tools from:
https://visualstudio.microsoft.com/visual-cpp-build-tools/

Then use pip as normal.

## Docker (Coming Soon)

A Docker container with all dependencies will be available:

```bash
docker pull lfdr-snv:latest
docker run -it lfdr-snv lfdr-snv --help
```
