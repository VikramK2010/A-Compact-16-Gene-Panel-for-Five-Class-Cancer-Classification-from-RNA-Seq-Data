"""
Step 4b - Select the right patients and download their expression files straight from the GDC.

Why: the browser cart download is capped (~100 MB) and the cohort filters in the portal let
other histologies through (e.g. lung squamous cell inside "bronchus and lung").  This script
needs ONLY the sample sheets (.tsv) in each class folder; it

  1. keeps primary-tumour rows, one per patient (current or older sample-sheet format),
  2. asks the public GDC API for each patient's primary site and primary diagnosis,
  3. keeps only the intended histology (rules below; override with --rule CLASS=REGEX),
  4. writes <class>/gdc_sample_sheet_FILTERED.tsv and <class>/selection_report_<class>.csv,
  5. downloads the gene-count file of each kept patient to <class>/files/ (open access).

Run first with --dry-run: it prints the diagnosis breakdown and downloads nothing.  Check that
the counts look right, then run again without --dry-run.

    python 05a_download_gdc_files.py --gdc-dir /content/gdc_downloads --dry-run
    python 05a_download_gdc_files.py --gdc-dir /content/gdc_downloads
    python 05_extract_gdc_panel_genes.py --gdc-dir /content/gdc_downloads

Default rules (regex, case-insensitive, matched against "primary site | primary diagnosis"):
    BRCA  breast
    COAD  colon
    KIRC  kidney.*clear cell
    LUAD  lung.*adenocarcinoma   (squamous diagnoses are excluded)
Nothing here uses model results; selection depends only on public clinical labels.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://api.gdc.cancer.gov"
DEFAULT_RULES = {
    "BRCA": r"breast",
    "COAD": r"colon",
    "KIRC": r"kidney.*clear cell",
    "LUAD": r"lung.*adenocarcinoma",
}
EXCLUDE = {"LUAD": r"squamous"}

parser = argparse.ArgumentParser()
parser.add_argument("--gdc-dir", required=True, type=Path)
parser.add_argument("--dry-run", action="store_true")
parser.add_argument("--rule", action="append", default=[],
                    help="override a class rule, e.g. --rule 'KIRC=kidney.*(clear cell|renal cell)'")
args = parser.parse_args()
rules = dict(DEFAULT_RULES)
for r in args.rule:
    k, v = r.split("=", 1)
    rules[k.strip().upper()] = v


def primary_rows(sheet):
    if "Sample Type" in sheet.columns:
        keep = sheet["Sample Type"].str.startswith("Primary Tumor", na=False)
    else:
        keep = (sheet["Tissue Type"] == "Tumor") & (sheet["Tumor Descriptor"] == "Primary")
    return sheet[keep].drop_duplicates("Case ID", keep="first").copy()


def case_metadata(case_ids):
    """Public clinical labels for a list of GDC case submitter ids."""
    out = {}
    ids = list(case_ids)
    for i in range(0, len(ids), 200):
        body = {"filters": {"op": "in", "content": {"field": "submitter_id", "value": ids[i:i + 200]}},
                "fields": "submitter_id,primary_site,disease_type,diagnoses.primary_diagnosis",
                "size": 1000, "format": "JSON"}
        for attempt in range(3):
            resp = requests.post(f"{API}/cases", json=body, timeout=60)
            if resp.status_code == 200:
                break
            time.sleep(3)
        resp.raise_for_status()
        for hit in resp.json()["data"]["hits"]:
            dx = "; ".join(sorted({d.get("primary_diagnosis", "") or "" for d in hit.get("diagnoses", [])}))
            out[hit["submitter_id"]] = (hit.get("primary_site", "") or "", dx,
                                        hit.get("disease_type", "") or "")
    return out


def download(file_id, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for attempt in range(4):
        try:
            with requests.get(f"{API}/data/{file_id}", stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dest, "wb") as fh:
                    for chunk in r.iter_content(1 << 16):
                        fh.write(chunk)
            if dest.stat().st_size > 0:
                return True
        except requests.RequestException as e:
            print(f"    retry {attempt + 1} for {dest.name}: {e}")
            time.sleep(5)
    return False


for class_dir in sorted(p for p in args.gdc_dir.iterdir() if p.is_dir()):
    cls = class_dir.name.upper()
    if cls not in rules:
        print(f"Skipping folder {class_dir.name!r}")
        continue
    sheets = [s for s in sorted(class_dir.glob("*.tsv"))
              if "sample" in s.name.lower() and "filtered" not in s.name.lower()]
    if not sheets:
        sys.exit(f"{class_dir}: no sample sheet (.tsv) found")
    sheet = pd.read_csv(sheets[0], sep="\t")
    prim = primary_rows(sheet)
    meta = case_metadata(prim["Case ID"])
    prim["primary_site"] = prim["Case ID"].map(lambda c: meta.get(c, ("", "", ""))[0])
    prim["primary_diagnosis"] = prim["Case ID"].map(lambda c: meta.get(c, ("", "", ""))[1])
    prim["disease_type"] = prim["Case ID"].map(lambda c: meta.get(c, ("", "", ""))[2])
    text = (prim["primary_site"] + " | " + prim["primary_diagnosis"] + " | " + prim["disease_type"]).str.lower()
    keep = text.str.contains(rules[cls], flags=re.I, regex=True)
    if cls in EXCLUDE:
        keep &= ~text.str.contains(EXCLUDE[cls], flags=re.I, regex=True)
    print(f"\n=== {cls}: sheet rows {len(sheet)} -> primary tumour, one per patient: {len(prim)} "
          f"-> matching '{rules[cls]}': {int(keep.sum())}")
    print("Diagnosis breakdown (site | diagnosis -> patients, kept?):")
    brk = (prim.assign(kept=keep).groupby(["primary_site", "primary_diagnosis", "kept"])
           .size().reset_index(name="patients"))
    print(brk.to_string(index=False))
    prim.assign(kept=keep).to_csv(class_dir / f"selection_report_{cls}.csv", index=False)
    chosen = prim[keep]
    if args.dry_run:
        continue
    out_sheet = chosen[sheet.columns]
    out_sheet.to_csv(class_dir / "gdc_sample_sheet_FILTERED.tsv", sep="\t", index=False)
    (class_dir / "files").mkdir(exist_ok=True)
    failed = []
    for n, (_, rec) in enumerate(chosen.iterrows(), 1):
        ok = download(rec["File ID"], class_dir / "files" / rec["File Name"])
        if not ok:
            failed.append(rec["File Name"])
        if n % 20 == 0 or n == len(chosen):
            print(f"  downloaded {n}/{len(chosen)}", flush=True)
    if failed:
        print(f"  WARNING: {len(failed)} files failed to download: {failed[:5]} ...")
print("\nDone." + ("  (dry run: nothing downloaded)" if args.dry_run else ""))
