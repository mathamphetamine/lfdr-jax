"""
Evaluation metrics for variant calling.

Implements precision, recall, F1, and confusion matrix calculations.
"""

from typing import Tuple, Dict
import pandas as pd
import numpy as np


def match_variants(
    calls: pd.DataFrame,
    truth: pd.DataFrame,
    position_tolerance: int = 0
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Match called variants to ground truth.

    Args:
        calls: DataFrame with called variants (CHR, POS, REF, ALT)
        truth: DataFrame with true variants (CHR, POS, REF, ALT)
        position_tolerance: Allow position differences up to this many bp

    Returns:
        true_positives: Matched variants
        false_positives: Called but not in truth
        false_negatives: In truth but not called
    """
    # Create variant identifiers
    def make_id(row, tol=0):
        if tol == 0:
            return f"{row['CHR']}:{row['POS']}:{row['REF']}>{row['ALT']}"
        else:
            return f"{row['CHR']}:{row['POS']}"

    calls = calls.copy()
    truth = truth.copy()

    if position_tolerance == 0:
        # Exact matching
        calls['var_id'] = calls.apply(make_id, axis=1)
        truth['var_id'] = truth.apply(make_id, axis=1)

        true_positives = calls[calls['var_id'].isin(truth['var_id'])]
        false_positives = calls[~calls['var_id'].isin(truth['var_id'])]
        false_negatives = truth[~truth['var_id'].isin(calls['var_id'])]

    else:
        # Position-based matching with tolerance
        tp_list = []
        fp_list = []

        for _, call in calls.iterrows():
            matched = False
            for _, true_var in truth.iterrows():
                if (call['CHR'] == true_var['CHR'] and
                    abs(call['POS'] - true_var['POS']) <= position_tolerance):
                    tp_list.append(call)
                    matched = True
                    break

            if not matched:
                fp_list.append(call)

        # Find false negatives
        fn_list = []
        for _, true_var in truth.iterrows():
            matched = False
            for _, call in calls.iterrows():
                if (call['CHR'] == true_var['CHR'] and
                    abs(call['POS'] - true_var['POS']) <= position_tolerance):
                    matched = True
                    break

            if not matched:
                fn_list.append(true_var)

        true_positives = pd.DataFrame(tp_list) if tp_list else pd.DataFrame()
        false_positives = pd.DataFrame(fp_list) if fp_list else pd.DataFrame()
        false_negatives = pd.DataFrame(fn_list) if fn_list else pd.DataFrame()

    return true_positives, false_positives, false_negatives


def compute_metrics(
    calls: pd.DataFrame,
    truth: pd.DataFrame,
    position_tolerance: int = 0
) -> Dict[str, float]:
    """
    Compute precision, recall, and F1 score.

    Args:
        calls: Called variants DataFrame
        truth: Ground truth variants DataFrame
        position_tolerance: Position matching tolerance (bp)

    Returns:
        Dictionary with metrics:
        - tp: True positives count
        - fp: False positives count
        - fn: False negatives count
        - precision: TP / (TP + FP)
        - recall: TP / (TP + FN)
        - f1: 2 * (precision * recall) / (precision + recall)

    Example:
        >>> metrics = compute_metrics(my_calls, ground_truth)
        >>> print(f"Precision: {metrics['precision']:.3f}")
        >>> print(f"Recall: {metrics['recall']:.3f}")
        >>> print(f"F1: {metrics['f1']:.3f}")
    """
    tp, fp, fn = match_variants(calls, truth, position_tolerance)

    n_tp = len(tp)
    n_fp = len(fp)
    n_fn = len(fn)

    # Precision: what fraction of calls are correct?
    precision = n_tp / (n_tp + n_fp) if (n_tp + n_fp) > 0 else 0.0

    # Recall (sensitivity): what fraction of true variants were found?
    recall = n_tp / (n_tp + n_fn) if (n_tp + n_fn) > 0 else 0.0

    # F1: harmonic mean of precision and recall
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'tp': n_tp,
        'fp': n_fp,
        'fn': n_fn,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def confusion_matrix(
    calls: pd.DataFrame,
    truth: pd.DataFrame,
    position_tolerance: int = 0
) -> np.ndarray:
    """
    Compute confusion matrix.

    Args:
        calls: Called variants
        truth: Ground truth variants
        position_tolerance: Position matching tolerance

    Returns:
        2x2 confusion matrix:
        [[TN, FP],
         [FN, TP]]
    """
    tp, fp, fn = match_variants(calls, truth, position_tolerance)

    n_tp = len(tp)
    n_fp = len(fp)
    n_fn = len(fn)

    # TN is undefined in variant calling (we don't know all non-variant sites)
    # So we set it to 0
    n_tn = 0

    return np.array([[n_tn, n_fp],
                     [n_fn, n_tp]])


def precision_recall_curve(
    data: pd.DataFrame,
    truth: pd.DataFrame,
    score_column: str = 'LFDR',
    n_thresholds: int = 100,
    descending: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute precision-recall curve by varying threshold.

    Args:
        data: DataFrame with all sites and scores
        truth: Ground truth variants
        score_column: Column to use for thresholding (e.g., 'LFDR')
        n_thresholds: Number of threshold points
        descending: If True, lower scores are better (e.g., for LFDR)

    Returns:
        thresholds: Threshold values used
        precisions: Precision at each threshold
        recalls: Recall at each threshold

    Example:
        >>> thresholds, precisions, recalls = precision_recall_curve(
        ...     data, ground_truth, score_column='LFDR', descending=True
        ... )
        >>> # Plot PR curve
        >>> plt.plot(recalls, precisions)
    """
    scores = data[score_column].values
    thresholds = np.linspace(scores.min(), scores.max(), n_thresholds)

    precisions = []
    recalls = []

    for threshold in thresholds:
        # Select variants based on threshold
        if descending:
            # Lower scores are better (e.g., LFDR, p-value)
            calls = data[data[score_column] <= threshold]
        else:
            # Higher scores are better (e.g., quality score)
            calls = data[data[score_column] >= threshold]

        if len(calls) == 0:
            precisions.append(0.0)
            recalls.append(0.0)
            continue

        metrics = compute_metrics(calls, truth)
        precisions.append(metrics['precision'])
        recalls.append(metrics['recall'])

    return thresholds, np.array(precisions), np.array(recalls)


def benchmark_summary(
    calls: pd.DataFrame,
    truth: pd.DataFrame,
    method_name: str = "LFDR-SNV",
    runtime: float = None
) -> pd.DataFrame:
    """
    Generate benchmark summary table.

    Args:
        calls: Called variants
        truth: Ground truth
        method_name: Name of the method
        runtime: Optional runtime in seconds

    Returns:
        DataFrame with summary statistics
    """
    metrics = compute_metrics(calls, truth)

    summary = {
        'Method': method_name,
        'Called': len(calls),
        'True_Variants': len(truth),
        'TP': metrics['tp'],
        'FP': metrics['fp'],
        'FN': metrics['fn'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall'],
        'F1': metrics['f1']
    }

    if runtime is not None:
        summary['Runtime_sec'] = runtime

    return pd.DataFrame([summary])
