# Dataset Information

## Source

**BioProject**: PRJNA614006

**Title**: "Accuracy and Reproducibility of Somatic Point Mutation Calling in Clinical-Type Targeted Sequencing Data"

**Submitted by**: Ottawa Hospital Research Institute

## Available Runs (18 total)

### TruSight Tumor 170 - GM12877 (6 replicates)

- **Platform**: Illumina NextSeq 500
- **Coverage**: 514,761 bases across 170 genes
- **Expected variants**: 336
- **SRA Accessions**: SRX7968204-209

### TruSight Tumor 170 - GM12878 (6 replicates)

- **Platform**: Illumina NextSeq 500
- **Coverage**: 514,761 bases across 170 genes
- **Expected variants**: 343
- **SRA Accessions**: SRX7968199-203, etc.

### Oncomine Focus - GM12877 (3 replicates)

- **Platform**: Ion Torrent PGM
- **Coverage**: 29,008 bases across 47 genes
- **Expected variants**: 24

### Oncomine Focus - GM12878 (3 replicates)

- **Platform**: Ion Torrent PGM
- **Coverage**: 29,008 bases across 47 genes
- **Expected variants**: 26

## Ground Truth

**Genome in a Bottle** high-confidence variant calls
**Accession**: phs001224.v1.p1

## Download Instructions

### Install SRA Toolkit

```bash
# Using conda
conda install -c bioconda sra-tools

# Or using apt (Ubuntu/Debian)
sudo apt-get install sra-toolkit
```

### Download Specific Run

```bash
# Example: Download TST170-GM12877 replicate 1
prefetch SRX7968204

# Convert to FASTQ
fastq-dump --split-files SRX7968204

# Or download all TST170-GM12877 replicates
for srx in SRX7968204 SRX7968205 SRX7968206 SRX7968207 SRX7968208 SRX7968209; do
    prefetch $srx
    fastq-dump --split-files $srx
done
```

### Download All Datasets

```bash
# Create directory structure
mkdir -p data/{tst170,oncomine}/{gm12877,gm12878}

# Download all TST170 runs
# GM12877
for srx in SRX7968204 SRX7968205 SRX7968206 SRX7968207 SRX7968208 SRX7968209; do
    prefetch $srx
    fastq-dump --outdir data/tst170/gm12877 --split-files $srx
done

# GM12878
for srx in SRX7968199 SRX7968200 SRX7968201 SRX7968202 SRX7968203; do
    prefetch $srx
    fastq-dump --outdir data/tst170/gm12878 --split-files $srx
done

# Download Oncomine Focus runs
# (Add similar loops for Oncomine runs)
```

## Data Processing Pipeline

See `scripts/download_and_process.sh` for the complete pipeline:

1. **Download FASTQ** from SRA
2. **Quality Control** with FastQC
3. **Alignment** with BWA-MEM (Illumina) or TMAP (Ion Torrent)
4. **Post-processing** (sort, mark duplicates, index)
5. **Generate readcounts** with bam-readcount
6. **Call variants** with lfdr-snv

## Example Processing Workflow

```bash
# 1. Align reads
bwa mem -t 8 hg19.fa sample_R1.fastq sample_R2.fastq | \
  samtools sort -@ 8 -o sample.sorted.bam

# 2. Mark duplicates
samtools markdup sample.sorted.bam sample.dedup.bam

# 3. Index BAM
samtools index sample.dedup.bam

# 4. Generate readcounts (bam-readcount format)
bam-readcount \
  -f hg19.fa \
  -l regions.bed \
  sample.dedup.bam > sample.readcounts.txt

# 5. Call variants with lfdr-snv
lfdr-snv call \
  --readcounts sample.readcounts.txt \
  --output sample.lfdr.vcf \
  --lfdr-threshold 1e-100
```

## Ground Truth Variants

Download Genome in a Bottle high-confidence calls:

```bash
# Download GIAB truth set for NA12878 (same as GM12878)
wget ftp://ftp-trace.ncbi.nlm.nih.gov/giab/ftp/release/NA12878_HG001/latest/GRCh37/HG001_GRCh37_GIAB_highconf_CG-IllFB-IllGATKHC-Ion-10X-SOLID_CHROM1-X_v.3.3.2_highconf_nosomaticdel_noCENorHET7.vcf.gz

# Decompress
gunzip HG001_GRCh37_GIAB_highconf_CG-IllFB-IllGATKHC-Ion-10X-SOLID_CHROM1-X_v.3.3.2_highconf_nosomaticdel_noCENorHET7.vcf.gz
```

## Expected Results

Based on the original paper:

| Dataset | Platform | Sites | True Variants | Precision | Recall |
|---------|----------|-------|---------------|-----------|--------|
| TST170-GM12877 | NextSeq | 514,761 | 336 | ~0.95 | ~0.97 |
| TST170-GM12878 | NextSeq | 514,761 | 343 | ~0.95 | ~0.97 |
| OF-GM12877 | PGM | 29,008 | 24 | ~0.93 | ~0.96 |
| OF-GM12878 | PGM | 29,008 | 26 | ~0.93 | ~0.96 |

## Storage Requirements

- **Raw FASTQ**: ~5-10 GB per replicate
- **Aligned BAM**: ~2-5 GB per replicate
- **Total for all replicates**: ~100-150 GB

## Citations

If using this data, cite:

```bibtex
@article{prjna614006,
  title={Accuracy and Reproducibility of Somatic Point Mutation Calling in Clinical-Type Targeted Sequencing Data},
  author={Ottawa Hospital Research Institute},
  journal={NCBI BioProject},
  year={2020},
  note={BioProject: PRJNA614006}
}
```
