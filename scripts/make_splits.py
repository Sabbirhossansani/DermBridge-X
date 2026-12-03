"""
Deterministic Lesion-Disjoint 5-Fold Stratified Cross-Validation Split Generator
& Cross-Cohort Clinical Class Alignment Registry for DermBridge-X.

Guarantees:
  - Strict lesion_id grouping (paired clinical + dermoscopic views ALWAYS in same fold)
  - Stratified across all 11 MILK10k classes (including rare MAL_OTH n=9 -> >=1 per fold)
  - Saves milk10k_5fold_splits.csv + class_alignment.json for 100% reproducible
    benchmarking across all 15 baselines, 8 ablations, and 3 external cohorts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

MILK10K_CLASSES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
    "MAL_OTH", "MEL", "NV", "SCCKA", "VASC",
]

CROSS_COHORT_ALIGNMENT = {
    "milk10k_classes": MILK10K_CLASSES,
    "derm7pt_to_milk10k": {
        "melanoma (less than 0.76 mm)": "MEL",
        "melanoma (in situ)": "MEL",
        "melanoma (0.76 to 1.5 mm)": "MEL",
        "melanoma (more than 1.5 mm)": "MEL",
        "melanoma metastasis": "MEL",
        "melanoma": "MEL",
        "clark nevus": "NV",
        "reed or spitz nevus": "NV",
        "dermal nevus": "NV",
        "blue nevus": "NV",
        "congenital nevus": "NV",
        "combined nevus": "NV",
        "recurrent nevus": "NV",
        "seborrheic keratosis": "BKL",
        "lentigo": "BKL",
        "basal cell carcinoma": "BCC",
        "vascular lesion": "VASC",
        "dermatofibroma": "DF",
    },
    "pad_ufes_20_to_milk10k": {
        "BCC": "BCC",
        "ACK": "AKIEC",
        "NEV": "NV",
        "SEK": "BKL",
        "SCC": "SCCKA",
        "MEL": "MEL",
    },
    "ham10000_to_milk10k": {
        "nv": "NV",
        "mel": "MEL",
        "bkl": "BKL",
        "bcc": "BCC",
        "akiec": "AKIEC",
        "vasc": "VASC",
        "df": "DF",
    },
}


def main():
    parser = argparse.ArgumentParser(description="Generate deterministic 5-fold lesion-disjoint MILK10k splits.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory containing milk10k/")
    args = parser.parse_args()
    data_dir = args.data_dir
    milk_dir = data_dir / "milk10k"
    meta = pd.read_csv(milk_dir / "MILK10k_Training_Metadata.csv")
    gt = pd.read_csv(milk_dir / "MILK10k_Training_GroundTruth.csv")
    supp = pd.read_csv(milk_dir / "MILK10k_Training_Supplement.csv")

    gt["label_name"] = gt[MILK10K_CLASSES].idxmax(axis=1)
    gt["label_idx"] = gt["label_name"].map({c: i for i, c in enumerate(MILK10K_CLASSES)})

    # Build lesion-level table (1 row per unique lesion_id, pairing clinical + dermoscopic paths)
    clin = meta[meta["image_type"] == "clinical: close-up"].set_index("lesion_id")
    derm = meta[meta["image_type"] == "dermoscopic"].set_index("lesion_id")
    assert len(clin) == len(gt) and len(derm) == len(gt), "Paired view mismatch!"

    lesions = gt[["lesion_id", "label_name", "label_idx"]].copy()
    lesions["clin_isic_id"] = lesions["lesion_id"].map(clin["isic_id"])
    lesions["derm_isic_id"] = lesions["lesion_id"].map(derm["isic_id"])
    lesions["age_approx"] = lesions["lesion_id"].map(derm["age_approx"])
    lesions["sex"] = lesions["lesion_id"].map(derm["sex"])
    lesions["skin_tone_class"] = lesions["lesion_id"].map(derm["skin_tone_class"])
    lesions["site"] = lesions["lesion_id"].map(derm["site"])

    # Attach invasion thickness & biopsy confirmation from Supplement (via derm_isic_id)
    supp_idx = supp.set_index("isic_id")
    lesions["diagnosis_confirm_type"] = lesions["derm_isic_id"].map(supp_idx["diagnosis_confirm_type"])
    lesions["invasion_thickness_interval"] = lesions["derm_isic_id"].map(supp_idx["invasion_thickness_interval"])

    # Attach both clinical and dermoscopic MONET concept scores (and lesion mean)
    monet_cols = [c for c in meta.columns if c.startswith("MONET_")]
    for mc in monet_cols:
        lesions[f"clin_{mc}"] = lesions["lesion_id"].map(clin[mc])
        lesions[f"derm_{mc}"] = lesions["lesion_id"].map(derm[mc])
        lesions[mc] = 0.5 * (lesions[f"clin_{mc}"] + lesions[f"derm_{mc}"])

    # Stratified 5-fold split on unique lesion_id (guaranteed zero lesion leakage!)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lesions["fold"] = -1
    for fold_idx, (_tr, va) in enumerate(skf.split(lesions, lesions["label_idx"])):
        lesions.loc[va, "fold"] = fold_idx

    assert (lesions["fold"] >= 0).all()
    assert lesions["lesion_id"].nunique() == len(lesions)

    out_csv = milk_dir / "milk10k_5fold_splits.csv"
    lesions.to_csv(out_csv, index=False)

    align_json = data_dir / "class_alignment.json"
    align_json.write_text(json.dumps(CROSS_COHORT_ALIGNMENT, indent=2), encoding="utf-8")

    print(f"Saved 5-fold lesion-disjoint splits -> {out_csv} ({len(lesions)} lesions)")
    print("Fold x Class distribution:")
    print(pd.crosstab(lesions["label_name"], lesions["fold"]))
    print("\nFold x Skin Tone distribution:")
    print(pd.crosstab(lesions["skin_tone_class"], lesions["fold"]))


if __name__ == "__main__":
    main()
