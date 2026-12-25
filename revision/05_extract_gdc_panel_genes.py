"""
Step 5 - Build the small external-validation file from GDC (CPTAC) downloads.

Input layout (one folder per cancer type, named with the TCGA-style code):

    gdc_downloads/
        BRCA/   <- files from the GDC cart (gdc-client) + the cart's "Sample Sheet" .tsv
        COAD/
        KIRC/
        LUAD/
        PRAD/   (only if you have a prostate cohort)

Each folder needs the GDC *Sample Sheet* (a .tsv with columns File ID, File Name, Case ID,
Sample ID, and either Sample Type or Tissue Type + Tumor Descriptor) so we can keep PRIMARY
TUMOUR samples only and one sample per patient. If 05a_download_gdc_files.py was run, the
filtered sheet it wrote (name contains 'FILTERED') is used instead.

Output: revision/external/external_16genes.csv  with columns
    sample_id, cancer_type, <16 gene symbols>
holding the value column you choose (default tpm_unstranded) for ONLY the 16 panel genes.

Run:  python 05_extract_gdc_panel_genes.py --gdc-dir /path/to/gdc_downloads
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pipeline_lib import REPO_ROOT, RESULTS_DIR  # noqa: E402

VALID_CLASSES = {"BRCA", "COAD", "KIRC", "LUAD", "PRAD"}

parser = argparse.ArgumentParser()
parser.add_argument("--gdc-dir", required=True, type=Path)
parser.add_argument("--value-column", default="tpm_unstranded",
                    help="column of the GDC STAR gene-counts file to keep "
                         "(tpm_unstranded, fpkm_unstranded, fpkm_uq_unstranded, unstranded)")
parser.add_argument("--out", type=Path,
                    default=REPO_ROOT / "revision" / "external" / "external_16genes.csv")
args = parser.parse_args()

panel = pd.read_csv(RESULTS_DIR / "final_panel_table.csv")
symbols = panel["symbol"].tolist()
print("Panel genes:", symbols)

rows = []
for class_dir in sorted(p for p in args.gdc_dir.iterdir() if p.is_dir()):
    cls = class_dir.name.upper()
    if cls not in VALID_CLASSES:
        print(f"Skipping folder {class_dir.name!r} (not one of {sorted(VALID_CLASSES)})")
        continue
    all_sheets = [s for s in sorted(class_dir.glob("*.tsv"))
                  if "star_gene_counts" not in s.name and "sample" in s.name.lower()]
    sheets = [s for s in all_sheets if "filtered" in s.name.lower()] or all_sheets
    if not sheets:
        sys.exit(f"{class_dir}: no GDC sample sheet (.tsv) found. Download it from the cart.")
    sheet = pd.read_csv(sheets[0], sep="\t")
    print(f"{cls}: using sample sheet {sheets[0].name}")
    n0 = len(sheet)
    if "Sample Type" in sheet.columns:            # older GDC sample-sheet format
        is_primary = sheet["Sample Type"].str.startswith("Primary Tumor", na=False)
    elif {"Tissue Type", "Tumor Descriptor"} <= set(sheet.columns):   # current format
        # exact match: rows such as "Primary, Primary" are files built from several samples
        is_primary = (sheet["Tissue Type"] == "Tumor") & (sheet["Tumor Descriptor"] == "Primary")
    else:
        sys.exit(f"{sheets[0].name}: expected 'Sample Type' or 'Tissue Type'+'Tumor Descriptor' "
                 f"columns; found {list(sheet.columns)}")
    need = {"File Name", "Case ID", "Sample ID"}
    if not need <= set(sheet.columns):
        sys.exit(f"{sheets[0].name}: missing columns {need - set(sheet.columns)}")
    sheet = sheet[is_primary]
    sheet = sheet.drop_duplicates(subset="Case ID", keep="first")
    print(f"{cls}: {n0} files in sample sheet -> {len(sheet)} primary-tumour, one per patient")
    for _, rec in sheet.iterrows():
        hits = list(class_dir.rglob(rec["File Name"]))
        if not hits:
            print(f"  WARNING: file not found: {rec['File Name']}")
            continue
        table = pd.read_csv(hits[0], sep="\t", comment="#")
        if args.value_column not in table.columns:
            sys.exit(f"{hits[0].name}: no column {args.value_column!r}; has {list(table.columns)}")
        table = table.dropna(subset=["gene_name"]).drop_duplicates("gene_name")
        values = table.set_index("gene_name")[args.value_column]
        missing = [s for s in symbols if s not in values.index]
        if missing:
            sys.exit(f"Panel genes not found by symbol in {hits[0].name}: {missing}. "
                     "A gene may have been renamed; match by Entrez ID / Ensembl ID instead.")
        row = {"sample_id": rec["Sample ID"], "cancer_type": cls}
        row.update({s: float(values[s]) for s in symbols})
        rows.append(row)

if not rows:
    sys.exit("No samples extracted.")
out = pd.DataFrame(rows)
args.out.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(args.out, index=False)
print(f"\nWrote {args.out}  ({len(out)} samples)")
print(out["cancer_type"].value_counts().to_string())
print(f"Value column: {args.value_column}.  Pass --units tpm (or fpkm) to 06_external_validation.py.")
