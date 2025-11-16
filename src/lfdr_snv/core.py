"""
Core LFDR variant calling implementation using NumPy.

This module implements the empirical Bayes LFDR framework from:
Karimnezhad & Perkins (2024). "Empirical Bayes single nucleotide variant-calling
for next-generation sequencing data." Scientific Reports 14, 1550.
"""

from typing import Tuple, Optional
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import gaussian_kde


class LFDRVariantCaller:
    """
    Local False Discovery Rate variant caller.

    Uses empirical Bayes to estimate LFDR for each genomic site, learning
    error distributions and variant allele frequencies from the data itself.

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
        """Initialize LFDR variant caller with parameters."""
        self.bq_threshold = bq_threshold
        self.mq_threshold = mq_threshold
        self.pi0_initial = pi0_initial
        self.af_threshold = af_threshold
        self.depth_threshold = depth_threshold
        self.lfdr_threshold = lfdr_threshold
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def compute_error_rate(
        self,
        base_quality: np.ndarray,
        mapping_quality: np.ndarray,
        weights: Optional[Tuple[float, float]] = None
    ) -> np.ndarray:
        """
        Compute error rate from quality scores.

        Implements: e_i = 10^(-Q_i/10)
        where Q_i is a weighted average of base and mapping quality.

        Args:
            base_quality: Base quality scores (Phred scale)
            mapping_quality: Mapping quality scores (Phred scale)
            weights: (w_bq, w_mq) weights for averaging. Default: (0.5, 0.5)

        Returns:
            Error probabilities for each site

        Example:
            >>> bq = np.array([30, 20, 40])
            >>> mq = np.array([30, 20, 40])
            >>> error = caller.compute_error_rate(bq, mq)
            >>> error
            array([0.001, 0.01, 0.0001])
        """
        if weights is None:
            weights = (0.5, 0.5)

        w_bq, w_mq = weights

        # Weighted average of quality scores
        avg_quality = w_bq * base_quality + w_mq * mapping_quality

        # Convert to error probability
        error = np.power(10.0, -avg_quality / 10.0)

        return error

    def compute_multinomial_coef(
        self,
        counts: np.ndarray
    ) -> np.ndarray:
        """
        Compute multinomial coefficient in log space.

        For counts [R, M, X1, X2]: coef = K! / (R! * M! * X1! * X2!)

        Args:
            counts: Array of shape (N, 4) with read counts [R, M, X1, X2]

        Returns:
            Log multinomial coefficients, shape (N,)
        """
        K = counts.sum(axis=1)  # Total reads per site

        # log(K!) - sum(log(counts!))
        log_coef = gammaln(K + 1) - gammaln(counts + 1).sum(axis=1)

        return log_coef

    def compute_f0(
        self,
        counts: np.ndarray,
        error: np.ndarray
    ) -> np.ndarray:
        """
        Compute null likelihood f0(X_i | θ_i = 0).

        Implements Equation 1 from paper:
        P(X_i | θ_i = 0) = Multinomial_coef × (1-e_i)^R_i × (e_i/3)^(K_i - R_i)

        Args:
            counts: Array of shape (N, 4) with [R, M, X1, X2] counts
            error: Error rates, shape (N,)

        Returns:
            Null likelihoods in log space, shape (N,)

        Mathematical details:
            Under the null (no variant), we expect:
            - Reference reads with prob (1 - e_i)
            - Each alternative base with prob e_i/3
        """
        R = counts[:, 0]  # Reference reads
        K = counts.sum(axis=1)  # Total reads

        # Compute in log space for numerical stability
        log_coef = self.compute_multinomial_coef(counts)

        # log((1-e)^R)
        log_ref_term = R * np.log(1 - error + 1e-10)

        # log((e/3)^(K-R))
        log_alt_term = (K - R) * np.log(error / 3 + 1e-10)

        log_f0 = log_coef + log_ref_term + log_alt_term

        return log_f0

    def compute_multinomial_prob(
        self,
        counts: np.ndarray,
        theta: float,
        error: np.ndarray
    ) -> np.ndarray:
        """
        Compute multinomial probability for given theta.

        Implements the multinomial likelihood with:
        p_R = θ(e/3) + (1-θ)(1-e)     # Reference base prob
        p_M = θ(1-e) + (1-θ)(e/3)     # Alternative base prob
        p_X1 = p_X2 = e/3             # Other bases prob

        Args:
            counts: Array of shape (N, 4) with [R, M, X1, X2]
            theta: Allele frequency value
            error: Error rates, shape (N,)

        Returns:
            Log probabilities, shape (N,)
        """
        R, M, X1, X2 = counts[:, 0], counts[:, 1], counts[:, 2], counts[:, 3]

        # Compute probabilities
        p_R = theta * (error / 3) + (1 - theta) * (1 - error)
        p_M = theta * (1 - error) + (1 - theta) * (error / 3)
        p_X1 = error / 3
        p_X2 = error / 3

        # Log multinomial likelihood
        log_coef = self.compute_multinomial_coef(counts)
        log_prob = (log_coef +
                   R * np.log(p_R + 1e-10) +
                   M * np.log(p_M + 1e-10) +
                   X1 * np.log(p_X1 + 1e-10) +
                   X2 * np.log(p_X2 + 1e-10))

        return log_prob

    def compute_f1(
        self,
        counts: np.ndarray,
        theta_set: np.ndarray,
        error: np.ndarray
    ) -> np.ndarray:
        """
        Compute alternative likelihood f1(X_i | θ_i > 0).

        Implements Equation 5 from paper (empirical estimate):
        P(X_i | θ_i > 0) ≈ (1/s) Σ_{θ_l ∈ Θ_s} Multinomial(X_i | θ_l, e_i)

        This averages the multinomial likelihood over all observed allele
        frequencies from suspected variant sites.

        Args:
            counts: Array of shape (N, 4) with read counts
            theta_set: Array of empirical allele frequencies
            error: Error rates, shape (N,)

        Returns:
            Alternative likelihoods in log space, shape (N,)
        """
        N = counts.shape[0]
        s = len(theta_set)

        if s == 0:
            # No variants suspected, return very low likelihood
            return np.full(N, -np.inf)

        # Compute likelihood for each theta value
        # Shape: (N, s) where N = sites, s = number of theta values
        log_probs = np.zeros((N, s))

        for j, theta in enumerate(theta_set):
            log_probs[:, j] = self.compute_multinomial_prob(counts, theta, error)

        # Average in log space: log(mean(exp(x))) = log(sum(exp(x))) - log(s)
        # Use logsumexp for numerical stability
        from scipy.special import logsumexp
        log_f1 = logsumexp(log_probs, axis=1) - np.log(s)

        return log_f1

    def compute_lfdr(
        self,
        log_f0: np.ndarray,
        log_f1: np.ndarray,
        pi0: float
    ) -> np.ndarray:
        """
        Compute Local False Discovery Rate.

        Implements Equation 3 from paper:
        LFDR_i = π₀ f₀(X_i) / [π₀ f₀(X_i) + (1-π₀) f₁(X_i)]

        Args:
            log_f0: Null likelihoods in log space
            log_f1: Alternative likelihoods in log space
            pi0: Proportion of null sites

        Returns:
            LFDR values, shape (N,)
        """
        # Compute in log space, then convert
        log_pi0_f0 = np.log(pi0 + 1e-10) + log_f0
        log_pi1_f1 = np.log(1 - pi0 + 1e-10) + log_f1

        # LFDR = pi0*f0 / (pi0*f0 + (1-pi0)*f1)
        # In log space: log(a/(a+b)) = log(a) - log(a+b)
        from scipy.special import logsumexp

        numerator = log_pi0_f0
        denominator = logsumexp(np.vstack([log_pi0_f0, log_pi1_f1]), axis=0)

        log_lfdr = numerator - denominator
        lfdr = np.exp(log_lfdr)

        # Clip to [0, 1] for numerical stability
        lfdr = np.clip(lfdr, 0, 1)

        return lfdr

    def estimate_lfdr(
        self,
        data: pd.DataFrame,
        verbose: bool = False
    ) -> Tuple[np.ndarray, float, int]:
        """
        Estimate LFDR via EM algorithm.

        Implements Algorithm 1 from the paper:
        1. Initialize π₀ and Θ (set of empirical allele frequencies)
        2. Compute f₀ (constant during EM)
        3. Iterate until convergence:
           a. Compute f₁ using current Θ
           b. Compute LFDR = π₀f₀/(π₀f₀ + (1-π₀)f₁)
           c. Update π₀ = mean(LFDR > threshold)
           d. Update Θ from low-LFDR sites

        Args:
            data: DataFrame with columns:
                  - Ct.Ref: Reference read count
                  - Ct.Alt: Alternative read count
                  - Ct.Alt1: Other alternative 1 count
                  - Ct.Alt2: Other alternative 2 count
                  - Ave.Base.Q.Ref, Ave.Base.Q.Alt: Base qualities
                  - Ave.Map.Q.Ref, Ave.Map.Q.Alt: Mapping qualities
            verbose: Print iteration details

        Returns:
            lfdr: Array of LFDR values per site
            pi0: Final estimate of π₀
            iterations: Number of EM iterations

        Example:
            >>> caller = LFDRVariantCaller()
            >>> lfdr, pi0, iters = caller.estimate_lfdr(data)
            >>> variants = data[lfdr <= 1e-100]
        """
        # Extract read counts
        counts = data[['Ct.Ref', 'Ct.Alt', 'Ct.Alt1', 'Ct.Alt2']].values

        # Compute error rates
        # Weighted average of base quality and mapping quality
        bq = data[['Ave.Base.Q.Ref', 'Ave.Base.Q.Alt']].mean(axis=1).values
        mq = data[['Ave.Map.Q.Ref', 'Ave.Map.Q.Alt']].mean(axis=1).values
        error = self.compute_error_rate(bq, mq)

        # Compute total depth
        depth = counts.sum(axis=1)

        # Filter low-quality sites
        valid_mask = (
            (depth >= self.depth_threshold) &
            (bq >= self.bq_threshold) &
            (mq >= self.mq_threshold)
        )

        N_total = len(data)
        N_valid = valid_mask.sum()

        if verbose:
            print(f"Total sites: {N_total}")
            print(f"Valid sites after filtering: {N_valid}")

        # Initialize
        pi0 = self.pi0_initial

        # Compute allele frequencies
        af = counts[:, 1] / (depth + 1e-10)  # Alt / Total

        # Initialize theta set: sites with any alternative reads
        theta_set = af[(af > self.af_threshold) & valid_mask]
        theta_set = theta_set[theta_set > 0]

        # Compute f0 (constant during EM)
        log_f0 = self.compute_f0(counts, error)

        # EM iterations
        lfdr = np.ones(N_total)  # Initialize to 1

        for iteration in range(self.max_iterations):
            pi0_old = pi0

            # E-step: Compute f1 and LFDR
            log_f1 = self.compute_f1(counts, theta_set, error)
            lfdr = self.compute_lfdr(log_f0, log_f1, pi0)

            # M-step: Update pi0
            # π₀ = proportion of sites with high LFDR (likely null)
            pi0 = (lfdr > self.lfdr_threshold).mean()

            # Update theta set: allele frequencies from low-LFDR sites
            variant_mask = (lfdr <= self.lfdr_threshold) & valid_mask
            theta_set = af[variant_mask]
            theta_set = theta_set[theta_set > 0]

            if verbose:
                print(f"Iteration {iteration + 1}: π₀ = {pi0:.4f}, "
                      f"variants = {variant_mask.sum()}, "
                      f"theta_set size = {len(theta_set)}")

            # Check convergence
            if abs(pi0 - pi0_old) < self.epsilon:
                if verbose:
                    print(f"Converged after {iteration + 1} iterations")
                break

        return lfdr, pi0, iteration + 1

    def call_variants(
        self,
        data: pd.DataFrame,
        verbose: bool = False
    ) -> pd.DataFrame:
        """
        Call variants from sequencing data.

        Args:
            data: Input DataFrame with read counts and quality scores
            verbose: Print progress information

        Returns:
            DataFrame with original data plus:
            - LFDR: Local false discovery rate
            - is_variant: Boolean indicator (LFDR <= threshold)
            - pi0: Estimated proportion of null sites
        """
        # Estimate LFDR
        lfdr, pi0, iterations = self.estimate_lfdr(data, verbose=verbose)

        # Add results to dataframe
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
