"""
JAX-accelerated LFDR variant calling implementation.

This module provides a JAX-optimized version of the LFDR algorithm, targeting
20-30x speedup over the NumPy implementation through JIT compilation and
vectorization.
"""

from typing import Tuple, Optional
import jax
import jax.numpy as jnp
from jax import jit, vmap
from jax.scipy.special import gammaln, logsumexp
import numpy as np
import pandas as pd

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)


class JAXLFDRVariantCaller:
    """
    JAX-accelerated Local False Discovery Rate variant caller.

    Uses the same algorithm as LFDRVariantCaller but with JAX JIT compilation
    and vectorization for significant speedup (target: 20-30x faster).

    Attributes:
        bq_threshold: Minimum base quality score (Phred scale)
        mq_threshold: Minimum mapping quality score (Phred scale)
        pi0_initial: Initial estimate of non-variant site proportion
        af_threshold: Minimum allele frequency to consider
        depth_threshold: Minimum read depth required
        lfdr_threshold: LFDR cutoff for calling variants
        epsilon: Convergence threshold for EM algorithm
        max_iterations: Maximum EM iterations
    """

    def __init__(
        self,
        bq_threshold: float = 20.0,
        mq_threshold: float = 20.0,
        pi0_initial: float = 0.95,
        af_threshold: float = 0.01,
        depth_threshold: int = 10,
        lfdr_threshold: float = 0.01,
        epsilon: float = 0.001,
        max_iterations: int = 100,
    ):
        """Initialize JAX LFDR variant caller with parameters."""
        self.bq_threshold = bq_threshold
        self.mq_threshold = mq_threshold
        self.pi0_initial = pi0_initial
        self.af_threshold = af_threshold
        self.depth_threshold = depth_threshold
        self.lfdr_threshold = lfdr_threshold
        self.epsilon = epsilon
        self.max_iterations = max_iterations

        # Pre-compile JAX functions during initialization
        self._warmup()

    def _warmup(self):
        """Pre-compile JAX functions with dummy data."""
        dummy_counts = jnp.array([[10, 5, 2, 1]], dtype=jnp.float64)
        dummy_error = jnp.array([0.01], dtype=jnp.float64)
        dummy_theta = jnp.array([0.5], dtype=jnp.float64)

        # Trigger compilation
        _ = self._compute_f0_jit(dummy_counts, dummy_error)
        _ = self._compute_f1_jit(dummy_counts, dummy_theta, dummy_error)

    @staticmethod
    @jit
    def _compute_error_rate_jit(
        base_quality: jnp.ndarray,
        mapping_quality: jnp.ndarray,
        w_bq: float = 0.5,
        w_mq: float = 0.5
    ) -> jnp.ndarray:
        """
        Compute error rate from quality scores (JIT-compiled).

        Args:
            base_quality: Base quality scores
            mapping_quality: Mapping quality scores
            w_bq, w_mq: Weights for averaging

        Returns:
            Error probabilities
        """
        avg_quality = w_bq * base_quality + w_mq * mapping_quality
        error = jnp.power(10.0, -avg_quality / 10.0)
        return error

    @staticmethod
    @jit
    def _compute_multinomial_coef_jit(counts: jnp.ndarray) -> jnp.ndarray:
        """
        Compute multinomial coefficient in log space (JIT-compiled).

        Args:
            counts: Array of shape (N, 4) with read counts

        Returns:
            Log multinomial coefficients
        """
        K = counts.sum(axis=1)
        log_coef = gammaln(K + 1) - gammaln(counts + 1).sum(axis=1)
        return log_coef

    @staticmethod
    @jit
    def _compute_f0_jit(
        counts: jnp.ndarray,
        error: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Compute null likelihood (JIT-compiled).

        Args:
            counts: Array of shape (N, 4)
            error: Error rates

        Returns:
            Log null likelihoods
        """
        R = counts[:, 0]
        K = counts.sum(axis=1)

        # Multinomial coefficient
        log_coef = gammaln(K + 1) - gammaln(counts + 1).sum(axis=1)

        # Log likelihood terms
        log_ref = R * jnp.log(1 - error + 1e-10)
        log_alt = (K - R) * jnp.log(error / 3 + 1e-10)

        return log_coef + log_ref + log_alt

    @staticmethod
    def _compute_multinomial_prob_single_theta(
        counts: jnp.ndarray,
        theta: float,
        error: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Compute multinomial probability for single theta value.

        Args:
            counts: Array of shape (N, 4)
            theta: Single allele frequency
            error: Error rates

        Returns:
            Log probabilities
        """
        R, M, X1, X2 = counts[:, 0], counts[:, 1], counts[:, 2], counts[:, 3]

        # Probabilities
        p_R = theta * (error / 3) + (1 - theta) * (1 - error)
        p_M = theta * (1 - error) + (1 - theta) * (error / 3)
        p_X1 = error / 3
        p_X2 = error / 3

        # Log multinomial
        log_coef = gammaln(counts.sum(axis=1) + 1) - gammaln(counts + 1).sum(axis=1)
        log_prob = (log_coef +
                   R * jnp.log(p_R + 1e-10) +
                   M * jnp.log(p_M + 1e-10) +
                   X1 * jnp.log(p_X1 + 1e-10) +
                   X2 * jnp.log(p_X2 + 1e-10))

        return log_prob

    @staticmethod
    @jit
    def _compute_f1_jit(
        counts: jnp.ndarray,
        theta_set: jnp.ndarray,
        error: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Compute alternative likelihood (JIT-compiled, vectorized).

        Uses vmap to vectorize over theta values for maximum performance.

        Args:
            counts: Array of shape (N, 4)
            theta_set: Array of allele frequencies
            error: Error rates

        Returns:
            Log alternative likelihoods
        """
        # Vectorize over theta values
        # For each theta, compute log prob for all sites
        compute_for_theta = lambda theta: JAXLFDRVariantCaller._compute_multinomial_prob_single_theta(
            counts, theta, error
        )

        # vmap over theta_set: shape (s, N) where s = len(theta_set), N = sites
        log_probs = vmap(compute_for_theta)(theta_set)

        # Average in log space: log(mean(exp(x))) = logsumexp(x) - log(len(x))
        # Transpose to (N, s), then logsumexp over s
        log_f1 = logsumexp(log_probs, axis=0) - jnp.log(len(theta_set))

        return log_f1

    @staticmethod
    @jit
    def _compute_lfdr_jit(
        log_f0: jnp.ndarray,
        log_f1: jnp.ndarray,
        pi0: float
    ) -> jnp.ndarray:
        """
        Compute LFDR (JIT-compiled).

        Args:
            log_f0: Null likelihoods
            log_f1: Alternative likelihoods
            pi0: Proportion of nulls

        Returns:
            LFDR values
        """
        log_pi0_f0 = jnp.log(pi0 + 1e-10) + log_f0
        log_pi1_f1 = jnp.log(1 - pi0 + 1e-10) + log_f1

        numerator = log_pi0_f0
        denominator = logsumexp(jnp.stack([log_pi0_f0, log_pi1_f1]), axis=0)

        log_lfdr = numerator - denominator
        lfdr = jnp.exp(log_lfdr)

        return jnp.clip(lfdr, 0, 1)

    def compute_error_rate(
        self,
        base_quality: np.ndarray,
        mapping_quality: np.ndarray,
        weights: Optional[Tuple[float, float]] = None
    ) -> np.ndarray:
        """
        Compute error rate from quality scores.

        Args:
            base_quality: Base quality scores
            mapping_quality: Mapping quality scores
            weights: (w_bq, w_mq) weights

        Returns:
            Error probabilities
        """
        if weights is None:
            weights = (0.5, 0.5)

        w_bq, w_mq = weights

        bq_jax = jnp.array(base_quality, dtype=jnp.float64)
        mq_jax = jnp.array(mapping_quality, dtype=jnp.float64)

        error_jax = self._compute_error_rate_jit(bq_jax, mq_jax, w_bq, w_mq)

        return np.array(error_jax)

    def estimate_lfdr(
        self,
        data: pd.DataFrame,
        verbose: bool = False
    ) -> Tuple[np.ndarray, float, int]:
        """
        Estimate LFDR via EM algorithm (JAX-accelerated).

        Same algorithm as core.LFDRVariantCaller but with JAX optimization.

        Args:
            data: DataFrame with read counts and quality scores
            verbose: Print iteration details

        Returns:
            lfdr: Array of LFDR values
            pi0: Final π₀ estimate
            iterations: Number of EM iterations
        """
        # Extract data
        counts_np = data[['Ct.Ref', 'Ct.Alt', 'Ct.Alt1', 'Ct.Alt2']].values
        counts = jnp.array(counts_np, dtype=jnp.float64)

        # Compute error rates
        bq = data[['Ave.Base.Q.Ref', 'Ave.Base.Q.Alt']].mean(axis=1).values
        mq = data[['Ave.Map.Q.Ref', 'Ave.Map.Q.Alt']].mean(axis=1).values

        error_np = self.compute_error_rate(bq, mq)
        error = jnp.array(error_np, dtype=jnp.float64)

        # Filter
        depth = counts.sum(axis=1)
        valid_mask = (
            (depth >= self.depth_threshold) &
            (bq >= self.bq_threshold) &
            (mq >= self.mq_threshold)
        )

        N_total = len(data)
        N_valid = int(valid_mask.sum())

        if verbose:
            print(f"Total sites: {N_total}")
            print(f"Valid sites: {N_valid}")

        # Initialize
        pi0 = self.pi0_initial

        # Allele frequencies
        af = counts[:, 1] / (depth + 1e-10)

        # Initialize theta set
        theta_mask = (af > self.af_threshold) & valid_mask
        theta_set = af[theta_mask]
        theta_set = theta_set[theta_set > 0]
        theta_set = jnp.array(theta_set, dtype=jnp.float64)

        # Compute f0 (constant)
        log_f0 = self._compute_f0_jit(counts, error)

        # EM iterations
        lfdr = jnp.ones(N_total, dtype=jnp.float64)

        for iteration in range(self.max_iterations):
            pi0_old = pi0

            # E-step
            if len(theta_set) > 0:
                log_f1 = self._compute_f1_jit(counts, theta_set, error)
            else:
                log_f1 = jnp.full(N_total, -jnp.inf, dtype=jnp.float64)

            lfdr = self._compute_lfdr_jit(log_f0, log_f1, pi0)

            # M-step
            pi0 = float((lfdr > self.lfdr_threshold).mean())

            # Update theta set
            variant_mask = (lfdr <= self.lfdr_threshold) & valid_mask
            theta_set = af[variant_mask]
            theta_set = theta_set[theta_set > 0]
            theta_set = jnp.array(theta_set, dtype=jnp.float64)

            if verbose:
                n_variants = int(variant_mask.sum())
                print(f"Iteration {iteration + 1}: π₀ = {pi0:.4f}, "
                      f"variants = {n_variants}, "
                      f"theta_set size = {len(theta_set)}")

            # Convergence
            if abs(pi0 - pi0_old) < self.epsilon:
                if verbose:
                    print(f"Converged after {iteration + 1} iterations")
                break

        return np.array(lfdr), pi0, iteration + 1

    def call_variants(
        self,
        data: pd.DataFrame,
        verbose: bool = False
    ) -> pd.DataFrame:
        """
        Call variants from sequencing data (JAX-accelerated).

        Args:
            data: Input DataFrame
            verbose: Print progress

        Returns:
            DataFrame with LFDR and variant calls
        """
        lfdr, pi0, iterations = self.estimate_lfdr(data, verbose=verbose)

        result = data.copy()
        result['LFDR'] = lfdr
        result['is_variant'] = lfdr <= self.lfdr_threshold
        result['pi0'] = pi0
        result['iterations'] = iterations

        if verbose:
            n_variants = result['is_variant'].sum()
            print(f"\nFinal results:")
            print(f"  π₀ = {pi0:.4f}")
            print(f"  Variants called: {n_variants}")
            print(f"  EM iterations: {iterations}")

        return result
