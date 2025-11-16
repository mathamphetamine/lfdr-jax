"""
Tests for JAX-accelerated implementation.

Verifies that JAX version produces same results as NumPy version.
"""

import pytest
import numpy as np
import pandas as pd

try:
    from lfdr_snv.jax_core import JAXLFDRVariantCaller
    from lfdr_snv.core import LFDRVariantCaller
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)

    n_sites = 50
    data = []

    for i in range(n_sites):
        if i < 10:
            ref_count = np.random.randint(5, 15)
            alt_count = np.random.randint(30, 50)
        else:
            ref_count = np.random.randint(40, 60)
            alt_count = np.random.randint(0, 5)

        data.append({
            'CHR': 'chr1',
            'POS': i + 1000,
            'Ref': 'A',
            'Alt': 'C',
            'Depth': ref_count + alt_count + 2,
            'Ct.Ref': ref_count,
            'Ct.Alt': alt_count,
            'Ct.Alt1': 1,
            'Ct.Alt2': 1,
            'Ave.Base.Q.Ref': 30.0,
            'Ave.Base.Q.Alt': 30.0,
            'Ave.Map.Q.Ref': 40.0,
            'Ave.Map.Q.Alt': 40.0,
        })

    return pd.DataFrame(data)


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed")
class TestJAXLFDRVariantCaller:
    """Test JAX implementation."""

    def test_initialization(self):
        """Test JAX caller initialization."""
        caller = JAXLFDRVariantCaller()

        assert caller.bq_threshold == 20.0
        assert caller.pi0_initial == 0.95

    def test_jax_numpy_equivalence(self, sample_data):
        """Test that JAX and NumPy produce same results."""
        # Set same random seed and parameters
        params = {
            'bq_threshold': 20.0,
            'mq_threshold': 20.0,
            'pi0_initial': 0.95,
            'lfdr_threshold': 0.05,
            'epsilon': 0.001
        }

        caller_numpy = LFDRVariantCaller(**params)
        caller_jax = JAXLFDRVariantCaller(**params)

        # Estimate LFDR
        lfdr_numpy, pi0_numpy, iter_numpy = caller_numpy.estimate_lfdr(
            sample_data, verbose=False
        )
        lfdr_jax, pi0_jax, iter_jax = caller_jax.estimate_lfdr(
            sample_data, verbose=False
        )

        # Results should be very close
        np.testing.assert_array_almost_equal(lfdr_numpy, lfdr_jax, decimal=6)
        assert abs(pi0_numpy - pi0_jax) < 1e-6
        assert iter_numpy == iter_jax

    def test_call_variants_equivalence(self, sample_data):
        """Test that both implementations call same variants."""
        caller_numpy = LFDRVariantCaller(lfdr_threshold=0.05)
        caller_jax = JAXLFDRVariantCaller(lfdr_threshold=0.05)

        results_numpy = caller_numpy.call_variants(sample_data, verbose=False)
        results_jax = caller_jax.call_variants(sample_data, verbose=False)

        # Should call same number of variants
        assert results_numpy['is_variant'].sum() == results_jax['is_variant'].sum()

        # LFDR values should match
        np.testing.assert_array_almost_equal(
            results_numpy['LFDR'].values,
            results_jax['LFDR'].values,
            decimal=6
        )

    def test_jax_performance(self, sample_data):
        """Test that JAX version runs (performance test elsewhere)."""
        import time

        caller = JAXLFDRVariantCaller()

        # Warmup
        _ = caller.estimate_lfdr(sample_data, verbose=False)

        # Time actual run
        start = time.time()
        _ = caller.estimate_lfdr(sample_data, verbose=False)
        elapsed = time.time() - start

        # Should complete in reasonable time
        assert elapsed < 10.0  # 10 seconds max for small dataset

    def test_error_rate_computation(self):
        """Test JAX error rate computation."""
        caller = JAXLFDRVariantCaller()

        bq = np.array([20, 30, 40])
        mq = np.array([20, 30, 40])

        error = caller.compute_error_rate(bq, mq)

        expected = np.power(10, -np.array([20, 30, 40]) / 10)
        np.testing.assert_array_almost_equal(error, expected)
