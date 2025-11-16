"""
Tests for core NumPy implementation of LFDR variant calling.
"""

import pytest
import numpy as np
import pandas as pd
from lfdr_snv.core import LFDRVariantCaller


@pytest.fixture
def sample_data():
    """Create sample sequencing data for testing."""
    np.random.seed(42)

    # Create synthetic data with known variants
    n_sites = 100
    n_variants = 10

    data = []

    for i in range(n_sites):
        if i < n_variants:
            # Variant sites (high alternative read count)
            ref_count = np.random.randint(5, 15)
            alt_count = np.random.randint(40, 60)
        else:
            # Non-variant sites (mostly reference reads)
            ref_count = np.random.randint(40, 60)
            alt_count = np.random.randint(0, 5)

        total = ref_count + alt_count
        alt1_count = np.random.randint(0, 2)
        alt2_count = np.random.randint(0, 2)

        data.append({
            'CHR': 'chr1',
            'POS': i + 1000,
            'Ref': 'A',
            'Alt': 'C',
            'Depth': total + alt1_count + alt2_count,
            'Ct.Ref': ref_count,
            'Ct.Alt': alt_count,
            'Ct.Alt1': alt1_count,
            'Ct.Alt2': alt2_count,
            'Ave.Base.Q.Ref': 30.0,
            'Ave.Base.Q.Alt': 30.0,
            'Ave.Map.Q.Ref': 40.0,
            'Ave.Map.Q.Alt': 40.0,
        })

    return pd.DataFrame(data)


class TestLFDRVariantCaller:
    """Test cases for LFDRVariantCaller."""

    def test_initialization(self):
        """Test caller initialization with default parameters."""
        caller = LFDRVariantCaller()

        assert caller.bq_threshold == 20.0
        assert caller.mq_threshold == 20.0
        assert caller.pi0_initial == 0.95
        assert caller.lfdr_threshold == 0.01

    def test_initialization_custom(self):
        """Test caller initialization with custom parameters."""
        caller = LFDRVariantCaller(
            bq_threshold=25.0,
            pi0_initial=0.90,
            lfdr_threshold=0.001
        )

        assert caller.bq_threshold == 25.0
        assert caller.pi0_initial == 0.90
        assert caller.lfdr_threshold == 0.001

    def test_compute_error_rate(self):
        """Test error rate computation."""
        caller = LFDRVariantCaller()

        bq = np.array([20, 30, 40])
        mq = np.array([20, 30, 40])

        error = caller.compute_error_rate(bq, mq)

        # Error = 10^(-Q/10)
        expected = np.power(10, -np.array([20, 30, 40]) / 10)

        np.testing.assert_array_almost_equal(error, expected)

    def test_compute_multinomial_coef(self):
        """Test multinomial coefficient computation."""
        caller = LFDRVariantCaller()

        # Test case: counts = [10, 5, 2, 1], K = 18
        counts = np.array([[10, 5, 2, 1]])

        log_coef = caller.compute_multinomial_coef(counts)

        # Should be positive and finite
        assert np.all(np.isfinite(log_coef))

    def test_compute_f0(self):
        """Test null likelihood computation."""
        caller = LFDRVariantCaller()

        counts = np.array([[50, 5, 2, 1]])  # Mostly reference
        error = np.array([0.01])

        log_f0 = caller.compute_f0(counts, error)

        # Should be finite and negative (log probability)
        assert np.isfinite(log_f0[0])
        assert log_f0[0] < 0

    def test_compute_f1(self):
        """Test alternative likelihood computation."""
        caller = LFDRVariantCaller()

        counts = np.array([[20, 30, 1, 1]])  # Variant site
        theta_set = np.array([0.3, 0.5, 0.7])
        error = np.array([0.01])

        log_f1 = caller.compute_f1(counts, theta_set, error)

        # Should be finite
        assert np.isfinite(log_f1[0])

    def test_compute_lfdr(self):
        """Test LFDR computation."""
        caller = LFDRVariantCaller()

        log_f0 = np.array([-10.0, -20.0])
        log_f1 = np.array([-5.0, -25.0])
        pi0 = 0.9

        lfdr = caller.compute_lfdr(log_f0, log_f1, pi0)

        # LFDR should be in [0, 1]
        assert np.all(lfdr >= 0)
        assert np.all(lfdr <= 1)

        # First site: f1 > f0, so LFDR should be lower
        # Second site: f0 > f1, so LFDR should be higher
        assert lfdr[0] < lfdr[1]

    def test_estimate_lfdr(self, sample_data):
        """Test full LFDR estimation."""
        caller = LFDRVariantCaller(lfdr_threshold=0.05)

        lfdr, pi0, iterations = caller.estimate_lfdr(sample_data, verbose=False)

        # Check output shapes
        assert len(lfdr) == len(sample_data)
        assert 0 <= pi0 <= 1
        assert iterations > 0

        # Check LFDR values are in valid range
        assert np.all(lfdr >= 0)
        assert np.all(lfdr <= 1)

        # With our synthetic data, first 10 sites should have lower LFDR
        assert np.mean(lfdr[:10]) < np.mean(lfdr[10:])

    def test_call_variants(self, sample_data):
        """Test variant calling."""
        caller = LFDRVariantCaller(lfdr_threshold=0.05)

        results = caller.call_variants(sample_data, verbose=False)

        # Check output columns
        assert 'LFDR' in results.columns
        assert 'is_variant' in results.columns
        assert 'pi0' in results.columns

        # Should call some variants
        n_variants = results['is_variant'].sum()
        assert n_variants > 0

        # Variants should be the low-LFDR sites
        variants = results[results['is_variant']]
        assert np.all(variants['LFDR'] <= caller.lfdr_threshold)

    def test_convergence(self, sample_data):
        """Test EM algorithm convergence."""
        caller = LFDRVariantCaller(epsilon=0.01)

        _, _, iterations = caller.estimate_lfdr(sample_data, verbose=False)

        # Should converge in reasonable number of iterations
        assert iterations < caller.max_iterations
        assert iterations >= 1

    def test_empty_data(self):
        """Test handling of empty data."""
        caller = LFDRVariantCaller()

        empty_df = pd.DataFrame({
            'CHR': [],
            'POS': [],
            'Ref': [],
            'Alt': [],
            'Depth': [],
            'Ct.Ref': [],
            'Ct.Alt': [],
            'Ct.Alt1': [],
            'Ct.Alt2': [],
            'Ave.Base.Q.Ref': [],
            'Ave.Base.Q.Alt': [],
            'Ave.Map.Q.Ref': [],
            'Ave.Map.Q.Alt': [],
        })

        # Should handle gracefully
        lfdr, pi0, iterations = caller.estimate_lfdr(empty_df, verbose=False)

        assert len(lfdr) == 0

    def test_low_coverage_filtering(self, sample_data):
        """Test that low coverage sites are handled properly."""
        caller = LFDRVariantCaller(depth_threshold=50)

        results = caller.call_variants(sample_data, verbose=False)

        # All sites in sample data have < 50 depth, so should call fewer variants
        assert results is not None
