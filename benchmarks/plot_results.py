"""
Visualization utilities for benchmark results.

Creates publication-quality plots for performance and accuracy comparisons.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def plot_precision_recall_curve(
    precisions: np.ndarray,
    recalls: np.ndarray,
    method_name: str = "LFDR-SNV",
    output_path: str = None
):
    """
    Plot precision-recall curve.

    Args:
        precisions: Precision values
        recalls: Recall values
        method_name: Name for legend
        output_path: Where to save plot
    """
    plt.figure(figsize=(8, 6))

    plt.plot(recalls, precisions, linewidth=2, label=method_name)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)

    plt.xlim([0, 1])
    plt.ylim([0, 1])

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_method_comparison(
    results_df: pd.DataFrame,
    output_path: str = None
):
    """
    Compare multiple methods side-by-side.

    Args:
        results_df: DataFrame with columns: Method, Precision, Recall, F1, Runtime_sec
        output_path: Where to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Metrics to plot
    metrics = ['Precision', 'Recall', 'F1', 'Runtime_sec']
    titles = ['Precision', 'Recall', 'F1 Score', 'Runtime (seconds)']
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

    for ax, metric, title, color in zip(axes.flat, metrics, titles, colors):
        if metric in results_df.columns:
            bars = ax.bar(results_df['Method'], results_df[metric], color=color, alpha=0.7)

            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=10)

            ax.set_ylabel(title, fontsize=12)
            ax.set_title(title, fontsize=13, fontweight='bold')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_coverage_vs_performance(
    coverage_results: pd.DataFrame,
    output_path: str = None
):
    """
    Plot how performance varies with coverage depth.

    Args:
        coverage_results: DataFrame with columns: coverage, precision, recall, f1
        output_path: Where to save plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(coverage_results['coverage'], coverage_results['precision'],
           marker='o', linewidth=2, label='Precision', markersize=8)
    ax.plot(coverage_results['coverage'], coverage_results['recall'],
           marker='s', linewidth=2, label='Recall', markersize=8)
    ax.plot(coverage_results['coverage'], coverage_results['f1'],
           marker='^', linewidth=2, label='F1 Score', markersize=8)

    ax.set_xlabel('Coverage Depth', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Performance vs Coverage Depth', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
    else:
        plt.show()

    plt.close()


def create_summary_table(
    results_list: list,
    output_path: str = None
):
    """
    Create a formatted summary table.

    Args:
        results_list: List of result dictionaries
        output_path: Where to save table (CSV)
    """
    df = pd.DataFrame(results_list)

    # Format columns
    if 'Precision' in df.columns:
        df['Precision'] = df['Precision'].apply(lambda x: f"{x:.3f}")
    if 'Recall' in df.columns:
        df['Recall'] = df['Recall'].apply(lambda x: f"{x:.3f}")
    if 'F1' in df.columns:
        df['F1'] = df['F1'].apply(lambda x: f"{x:.3f}")
    if 'Runtime_sec' in df.columns:
        df['Runtime'] = df['Runtime_sec'].apply(lambda x: f"{x:.2f}s")

    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Table saved to {output_path}")

    return df


def main():
    """Example usage."""
    # Example data
    example_results = pd.DataFrame({
        'Method': ['LFDR-SNV (NumPy)', 'LFDR-SNV (JAX)', 'GATK', 'DeepVariant'],
        'Precision': [0.95, 0.95, 0.92, 0.94],
        'Recall': [0.97, 0.97, 0.89, 0.96],
        'F1': [0.96, 0.96, 0.90, 0.95],
        'Runtime_sec': [145, 5.2, 380, 420]
    })

    output_dir = Path("benchmarks/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create comparison plot
    plot_method_comparison(
        example_results,
        output_path=output_dir / "method_comparison.png"
    )

    print("\nExample plots created!")


if __name__ == '__main__':
    main()
