"""
lfdr-snv: Fast Empirical Bayes LFDR-based SNV calling with JAX acceleration

This package implements the Local False Discovery Rate (LFDR) approach for variant calling
from Karimnezhad & Perkins (2024), with both NumPy and JAX-accelerated implementations.
"""

__version__ = "0.1.0"

from .core import LFDRVariantCaller

try:
    from .jax_core import JAXLFDRVariantCaller
    __all__ = ["LFDRVariantCaller", "JAXLFDRVariantCaller"]
except ImportError:
    # JAX not available
    __all__ = ["LFDRVariantCaller"]
