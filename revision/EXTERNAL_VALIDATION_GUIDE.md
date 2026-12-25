# External validation guide (reviewer comment 5)

**Goal.** Run the finished model, unchanged, on patients who were not in the 801 TCGA
samples, and report what happens. Nothing from this step may be used to change the genes,
k or classifier.

The scripts were tested on **simulated** files in the GDC format, not on real GDC
downloads. Menu names on the GDC website may differ slightly from the steps below; if a
step does not match, the goal of each step is stated so you can adapt it.

## Why CPTAC

CPTAC is a separate patient cohort from TCGA, and its RNA-seq data is open access through
the NCI Genomic Data Commons (GDC). It covers breast, colon, kidney (clear cell) and lung
adenocarcinoma. **Check whether it has a prostate cohort**; if not, either validate on four
classes and say so, or add a separate prostate RNA-seq cohort (e.g. from GEO) as a folder
named `PRAD` in step 1.

## Step 1 - Download (done by the student; ~1-2 GB)

On https://portal.gdc.cancer.gov, repeat once per cancer type (BRCA, COAD, KIRC, LUAD):

1. Go to *Repository*. Filter **Program = CPTAC**.
2. Filter the cancer type using the primary site / disease type (breast; colon; kidney,
   clear cell renal cell carcinoma; lung, adenocarcinoma).
3. Filter **Data Category = Transcriptome Profiling**, **Data Type = Gene Expression
   Quantification**, **Workflow Type = STAR - Counts**, **Access = open**.
4. Add all files to the cart. From the cart download (a) the **Sample Sheet** (.tsv) and
   (b) the files, preferably with the GDC Data Transfer Tool (`gdc-client`) and the cart's
   manifest.
5. Put each cancer type in its own folder, with the sample sheet inside it:

```
gdc_downloads/
    BRCA/  gdc_sample_sheet....tsv   + downloaded files
    COAD/  ...
    KIRC/  ...
    LUAD/  ...
```

Do **not** upload these raw files to GitHub.

## Step 2 - Extract only the 16 panel genes

```bash
cd revision
python 05_extract_gdc_panel_genes.py --gdc-dir /path/to/gdc_downloads
```

This keeps **primary tumour** samples only and **one sample per patient**, and writes
`revision/external/external_16genes.csv` (columns: `sample_id`, `cancer_type`, then the 16
gene symbols; default value column `tpm_unstranded`). Check the printed sample counts per
cancer type. This small file can go on GitHub (see `external/external_16genes_template.csv`
for the exact format).

If a gene symbol is not found, the script stops and lists it (GDC may use a newer symbol);
match by Entrez or Ensembl ID instead and fix the column name.

## Step 3 - Validate

```bash
python 06_external_validation.py --input external/external_16genes.csv --units tpm
```

Outputs go to `results/external/`: accuracy, Macro F1 with bootstrap 95% CI, per-class
table, confusion matrix, per-sample predictions, and `external_gene_range_check.csv`
(training vs external mean/SD per gene - a quick view of how different the two data
sources are).

Two versions are reported:

* **direct** - the model exactly as trained. If the external values are on a different
  scale than the UCI training data, expect a drop that reflects pipeline differences, not
  only biology.
* **recalibrated** - each gene is z-scored within the external cohort (labels never
  used). **Unreliable if a cancer type is missing or the class mix is very different from
  training**; the simulated test with no prostate samples showed exactly this.
  Report it as a sensitivity analysis, not as the main result.


## Update (recommended route): download the expression files by script, not by cart

The portal's cart download turned out to be capped at about 100 MB, and the portal cohort
filters let other histologies through (for example lung squamous cell carcinoma inside
"bronchus and lung"; non-clear-cell kidney tumours). The current GDC sample sheet also uses
the columns `Tissue Type` and `Tumor Descriptor` instead of `Sample Type`.

So: download only the **Sample Sheet** (.tsv) for each cancer type into its folder (BRCA,
COAD, KIRC, LUAD), then run

```bash
python 05a_download_gdc_files.py --gdc-dir /path/to/gdc_downloads --dry-run   # look at the counts
python 05a_download_gdc_files.py --gdc-dir /path/to/gdc_downloads             # download
python 05_extract_gdc_panel_genes.py --gdc-dir /path/to/gdc_downloads
python 06_external_validation.py --input external/external_16genes.csv --units tpm
```

`05a` asks the public GDC API for each patient's primary site and diagnosis, keeps only the
intended histology (rules at the top of the script; override with `--rule`), writes a
`..._FILTERED.tsv` sheet and a `selection_report_<class>.csv`, and downloads one file per
patient. The tests of this step used a mocked API; the real GDC API was not reachable from
the development environment, so report any error text.

## What to write in the paper

* Methods: cohort, how samples were chosen (primary tumour, one per patient), data type
  and unit (e.g. `tpm_unstranded`, log2(x+1)), download date, and that the model was
  applied without any retraining or re-selection.
* Results: report the **direct** result as the main external figure, with the CI and
  confusion matrix, and the recalibrated result as a sensitivity analysis.
* If performance is lower than on the TCGA test set, say so plainly and discuss platform
  and pipeline differences. A lower honest number answers the reviewer better than none.
* Limitations: cancer types not covered (e.g. no prostate), different processing pipeline,
  primary tumours only.
* Response letter: state what cohort was used and where the code and data file are.
