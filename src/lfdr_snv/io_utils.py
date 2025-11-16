"""
I/O utilities for reading and writing genomic data formats.

Handles bam-readcount format, VCF files, and BED regions.
"""

from typing import Optional, List, Dict, Tuple
import pandas as pd
from pathlib import Path
import re


def parse_bam_readcount_line(line: str) -> Optional[Dict]:
    """
    Parse a single line from bam-readcount output.

    Format:
    chr pos ref depth base:count:avg_mapping_quality:avg_basequality:...

    Args:
        line: Single line from bam-readcount file

    Returns:
        Dictionary with parsed values or None if invalid
    """
    parts = line.strip().split('\t')

    if len(parts) < 5:
        return None

    try:
        chr_name = parts[0]
        pos = int(parts[1])
        ref_base = parts[2]
        depth = int(parts[3])

        # Parse base-specific fields
        base_info = {}
        for base_data in parts[4:]:
            fields = base_data.split(':')
            if len(fields) < 8:
                continue

            base = fields[0]
            count = int(fields[1])
            avg_mq = float(fields[2])
            avg_bq = float(fields[3])

            base_info[base] = {
                'count': count,
                'avg_mq': avg_mq,
                'avg_bq': avg_bq
            }

        # Identify reference and alternative bases
        ref_count = base_info.get(ref_base, {}).get('count', 0)
        ref_bq = base_info.get(ref_base, {}).get('avg_bq', 0)
        ref_mq = base_info.get(ref_base, {}).get('avg_mq', 0)

        # Find dominant alternative
        alt_bases = [b for b in ['A', 'C', 'G', 'T'] if b != ref_base]
        alt_counts = [(b, base_info.get(b, {}).get('count', 0)) for b in alt_bases]
        alt_counts.sort(key=lambda x: x[1], reverse=True)

        alt_base = alt_counts[0][0]
        alt_count = alt_counts[0][1]
        alt_bq = base_info.get(alt_base, {}).get('avg_bq', 0)
        alt_mq = base_info.get(alt_base, {}).get('avg_mq', 0)

        alt1_count = alt_counts[1][1] if len(alt_counts) > 1 else 0
        alt2_count = alt_counts[2][1] if len(alt_counts) > 2 else 0

        return {
            'CHR': chr_name,
            'POS': pos,
            'Ref': ref_base,
            'Alt': alt_base,
            'Depth': depth,
            'Ct.Ref': ref_count,
            'Ct.Alt': alt_count,
            'Ct.Alt1': alt1_count,
            'Ct.Alt2': alt2_count,
            'Ave.Base.Q.Ref': ref_bq,
            'Ave.Base.Q.Alt': alt_bq,
            'Ave.Map.Q.Ref': ref_mq,
            'Ave.Map.Q.Alt': alt_mq,
        }

    except (ValueError, IndexError) as e:
        return None


def read_bam_readcount(
    filepath: str,
    regions: Optional[str] = None
) -> pd.DataFrame:
    """
    Read bam-readcount format file.

    Args:
        filepath: Path to bam-readcount output file
        regions: Optional BED file to filter regions

    Returns:
        DataFrame with columns:
        - CHR, POS, Ref, Alt
        - Depth, Ct.Ref, Ct.Alt, Ct.Alt1, Ct.Alt2
        - Ave.Base.Q.Ref, Ave.Base.Q.Alt
        - Ave.Map.Q.Ref, Ave.Map.Q.Alt
    """
    records = []

    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue

            record = parse_bam_readcount_line(line)
            if record is not None:
                records.append(record)

    df = pd.DataFrame(records)

    # Filter by regions if provided
    if regions is not None:
        region_df = read_bed(regions)
        df = filter_by_regions(df, region_df)

    return df


def read_bed(filepath: str) -> pd.DataFrame:
    """
    Read BED format file.

    Args:
        filepath: Path to BED file

    Returns:
        DataFrame with columns: CHR, START, END
    """
    df = pd.read_csv(
        filepath,
        sep='\t',
        header=None,
        names=['CHR', 'START', 'END'],
        usecols=[0, 1, 2]
    )
    return df


def filter_by_regions(
    data: pd.DataFrame,
    regions: pd.DataFrame
) -> pd.DataFrame:
    """
    Filter variant data by genomic regions.

    Args:
        data: Variant DataFrame with CHR, POS columns
        regions: Region DataFrame with CHR, START, END columns

    Returns:
        Filtered DataFrame
    """
    filtered = []

    for _, region in regions.iterrows():
        chr_match = data['CHR'] == region['CHR']
        pos_match = (data['POS'] >= region['START']) & (data['POS'] <= region['END'])
        filtered.append(data[chr_match & pos_match])

    if filtered:
        return pd.concat(filtered, ignore_index=True)
    else:
        return pd.DataFrame()


def write_vcf(
    data: pd.DataFrame,
    output_path: str,
    reference: str = "unknown",
    sample_name: str = "SAMPLE"
):
    """
    Write variants to VCF format.

    Args:
        data: DataFrame with variant calls (must have is_variant column)
        output_path: Output VCF file path
        reference: Reference genome name
        sample_name: Sample identifier
    """
    variants = data[data['is_variant']].copy()

    with open(output_path, 'w') as f:
        # Write header
        f.write("##fileformat=VCFv4.2\n")
        f.write(f"##reference={reference}\n")
        f.write("##INFO=<ID=DP,Number=1,Type=Integer,Description=\"Total Depth\">\n")
        f.write("##INFO=<ID=AF,Number=1,Type=Float,Description=\"Allele Frequency\">\n")
        f.write("##INFO=<ID=LFDR,Number=1,Type=Float,Description=\"Local False Discovery Rate\">\n")
        f.write("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n")
        f.write("##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Read Depth\">\n")
        f.write("##FORMAT=<ID=AD,Number=R,Type=Integer,Description=\"Allelic Depths\">\n")
        f.write(f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample_name}\n")

        # Write variants
        for _, row in variants.iterrows():
            chrom = row['CHR']
            pos = row['POS']
            ref = row['Ref']
            alt = row['Alt']
            depth = int(row['Depth'])
            af = row['Ct.Alt'] / max(row['Depth'], 1)
            lfdr = row['LFDR']

            # Quality score from LFDR
            qual = -10 * np.log10(max(lfdr, 1e-100))

            # Info field
            info = f"DP={depth};AF={af:.4f};LFDR={lfdr:.2e}"

            # Format field
            gt = "0/1" if af < 0.9 else "1/1"  # Heuristic genotype
            ad = f"{int(row['Ct.Ref'])},{int(row['Ct.Alt'])}"
            format_str = f"GT:DP:AD"
            sample_str = f"{gt}:{depth}:{ad}"

            f.write(f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t{qual:.2f}\t"
                   f"PASS\t{info}\t{format_str}\t{sample_str}\n")


def read_vcf(filepath: str) -> pd.DataFrame:
    """
    Read VCF file into DataFrame.

    Args:
        filepath: Path to VCF file

    Returns:
        DataFrame with CHR, POS, REF, ALT columns
    """
    records = []

    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue

            parts = line.strip().split('\t')
            if len(parts) < 5:
                continue

            records.append({
                'CHR': parts[0],
                'POS': int(parts[1]),
                'REF': parts[3],
                'ALT': parts[4]
            })

    return pd.DataFrame(records)


def load_ground_truth(
    vcf_path: str,
    regions: Optional[str] = None
) -> pd.DataFrame:
    """
    Load ground truth variants from VCF.

    Args:
        vcf_path: Path to ground truth VCF
        regions: Optional BED file to filter regions

    Returns:
        DataFrame with known variants
    """
    df = read_vcf(vcf_path)

    if regions is not None:
        region_df = read_bed(regions)
        df = filter_by_regions(df, region_df)

    return df


# For VCF writing, need numpy
import numpy as np
