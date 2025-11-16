"""
Integration tests for full workflow.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path

from lfdr_snv.core import LFDRVariantCaller
from lfdr_snv.io_utils import write_vcf, read_vcf
from lfdr_snv.metrics import compute_metrics


@pytest.fixture
def sample_workflow_data():
    """Create sample data for workflow testing."""
    np.random.seed(123)

    data = []
    for i in range(30):
        if i < 5:
            # True variants
            data.append({
                'CHR': 'chr1',
                'POS': i + 1000,
                'Ref': 'A',
                'Alt': 'C',
                'Depth': 100,
                'Ct.Ref': 20,
                'Ct.Alt': 78,
                'Ct.Alt1': 1,
                'Ct.Alt2': 1,
                'Ave.Base.Q.Ref': 35.0,
                'Ave.Base.Q.Alt': 35.0,
                'Ave.Map.Q.Ref': 40.0,
                'Ave.Map.Q.Alt': 40.0,
            })
        else:
            # Non-variants
            data.append({
                'CHR': 'chr1',
                'POS': i + 1000,
                'Ref': 'A',
                'Alt': 'C',
                'Depth': 100,
                'Ct.Ref': 98,
                'Ct.Alt': 1,
                'Ct.Alt1': 1,
                'Ct.Alt2': 0,
                'Ave.Base.Q.Ref': 35.0,
                'Ave.Base.Q.Alt': 20.0,
                'Ave.Map.Q.Ref': 40.0,
                'Ave.Map.Q.Alt': 20.0,
            })

    return pd.DataFrame(data)


class TestWorkflow:
    """Test complete variant calling workflow."""

    def test_full_pipeline(self, sample_workflow_data):
        """Test end-to-end variant calling."""
        # Call variants
        caller = LFDRVariantCaller(lfdr_threshold=0.1)
        results = caller.call_variants(sample_workflow_data, verbose=False)

        # Should identify variants
        assert results['is_variant'].sum() > 0

        # True variants should have low LFDR
        true_variant_lfdrs = results.iloc[:5]['LFDR']
        non_variant_lfdrs = results.iloc[5:]['LFDR']

        assert true_variant_lfdrs.mean() < non_variant_lfdrs.mean()

    def test_vcf_roundtrip(self, sample_workflow_data):
        """Test writing and reading VCF."""
        caller = LFDRVariantCaller(lfdr_threshold=0.1)
        results = caller.call_variants(sample_workflow_data, verbose=False)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.vcf', delete=False) as f:
            vcf_path = f.name

        try:
            # Write VCF
            write_vcf(results, vcf_path)

            # Read back
            vcf_data = read_vcf(vcf_path)

            # Should have correct number of variants
            n_variants = results['is_variant'].sum()
            assert len(vcf_data) == n_variants

            # Check positions match
            expected_positions = results[results['is_variant']]['POS'].values
            actual_positions = vcf_data['POS'].values

            np.testing.assert_array_equal(
                sorted(expected_positions),
                sorted(actual_positions)
            )

        finally:
            Path(vcf_path).unlink()

    def test_benchmarking(self, sample_workflow_data):
        """Test benchmarking against known truth."""
        # Call variants
        caller = LFDRVariantCaller(lfdr_threshold=0.1)
        results = caller.call_variants(sample_workflow_data, verbose=False)

        # Create ground truth (first 5 are true variants)
        truth = sample_workflow_data.iloc[:5][['CHR', 'POS', 'Ref', 'Alt']].copy()
        truth['REF'] = truth['Ref']
        truth['ALT'] = truth['Alt']

        # Get calls
        calls = results[results['is_variant']][['CHR', 'POS', 'Ref', 'Alt']].copy()
        calls['REF'] = calls['Ref']
        calls['ALT'] = calls['Alt']

        # Compute metrics
        metrics = compute_metrics(calls, truth)

        # Should have high recall (find most true variants)
        assert metrics['recall'] >= 0.6

        # Should have some precision
        assert metrics['precision'] > 0

    def test_parameter_sensitivity(self, sample_workflow_data):
        """Test that different LFDR thresholds change results."""
        caller_strict = LFDRVariantCaller(lfdr_threshold=1e-10)
        caller_lenient = LFDRVariantCaller(lfdr_threshold=0.5)

        results_strict = caller_strict.call_variants(sample_workflow_data, verbose=False)
        results_lenient = caller_lenient.call_variants(sample_workflow_data, verbose=False)

        # Lenient should call more variants
        assert results_lenient['is_variant'].sum() >= results_strict['is_variant'].sum()
