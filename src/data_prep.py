"""
Dataset construction pipeline for the MTL thalassemia / anemia model.

Builds two supervised datasets from the raw source files (see README
for download links -- the public Kaggle/institutional files are not
redistributed in this repository):

  Task 1 (thalassemia carrier detection, binary)
  Task 2 (WHO anemia severity, 4-class: None/Mild/Moderate/Severe)

Both tasks share the same six input features, available on
essentially any basic hematology analyzer:
    RBC, MCV, MCH, MCHC, WBC, PLT

Usage
-----
    python src/data_prep.py --data-dir /path/to/raw/files

Expects the following files in --data-dir:
    alphanorm.csv
    twoalphas.csv
    diagnosed_cbc_data_v4.csv
    SKILICARSLAN_Anemia_DataSet.xlsx
    Alpha-2_200322.xlsx
    Alpha-2_addition-230622.xlsx
    alpha2-research_pilot.xlsx
"""

import argparse
import os

import numpy as np
import pandas as pd

FEATURES = ["RBC", "MCV", "MCH", "MCHC", "WBC", "PLT"]

REQUIRED_FILES = [
    "alphanorm.csv",
    "twoalphas.csv",
    "diagnosed_cbc_data_v4.csv",
    "SKILICARSLAN_Anemia_DataSet.xlsx",
    "Alpha-2_200322.xlsx",
    "Alpha-2_addition-230622.xlsx",
    "alpha2-research_pilot.xlsx",
]

RENAME_THAL = {
    "hb": "HGB", "rbc": "RBC", "mcv": "MCV", "mch": "MCH",
    "mchc": "MCHC", "wbc": "WBC", "plt": "PLT", "rdw": "RDW",
}

RENAME_A2 = {
    "Hb": "HGB", "RBC count": "RBC",
    "MCV": "MCV", "MCH": "MCH", "MCHC": "MCHC",
}

EXCLUDE_DIAGNOSES = ["Leukemia", "Thrombocytopenia", "Leukemia with thrombocytopenia"]


def who_severity(hgb):
    """Map an HGB value (g/dL) to a WHO anemia severity class.

    0 = None (HGB >= 12.0)
    1 = Mild (10.0 <= HGB < 12.0)
    2 = Moderate (7.0 <= HGB < 10.0)
    3 = Severe (HGB < 7.0)
    """
    try:
        hgb = float(hgb)
    except (TypeError, ValueError):
        return np.nan
    if hgb >= 12.0:
        return 0
    if hgb >= 10.0:
        return 1
    if hgb >= 7.0:
        return 2
    return 3


def load_raw_files(data_dir: str):
    missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(data_dir, f))]
    if missing:
        raise FileNotFoundError(
            f"Missing required raw data files in {data_dir}: {missing}. "
            "See README for download instructions."
        )

    df_alpha = pd.read_csv(os.path.join(data_dir, "alphanorm.csv"))
    df_two = pd.read_csv(os.path.join(data_dir, "twoalphas.csv"))
    df_cbc = pd.read_csv(os.path.join(data_dir, "diagnosed_cbc_data_v4.csv"))
    df_skil = pd.read_excel(os.path.join(data_dir, "SKILICARSLAN_Anemia_DataSet.xlsx"))
    df_a200 = pd.read_excel(os.path.join(data_dir, "Alpha-2_200322.xlsx"))
    df_aadd = pd.read_excel(os.path.join(data_dir, "Alpha-2_addition-230622.xlsx"))
    df_pilot = pd.read_excel(os.path.join(data_dir, "alpha2-research_pilot.xlsx"))

    return df_alpha, df_two, df_cbc, df_skil, df_a200, df_aadd, df_pilot


def build_task1(df_alpha, df_two, df_cbc, df_a200, df_aadd, df_pilot, verbose=True):
    """Build the thalassemia carrier-detection dataset (Task 1)."""
    df_alpha_c = df_alpha.rename(columns=RENAME_THAL)
    df_two_c = df_two.rename(columns=RENAME_THAL)

    df_alpha_c["task1_label"] = 1
    df_two_c["task1_label"] = 1

    df_norm_orig = df_alpha.rename(columns=RENAME_THAL).copy()
    df_norm_orig = df_norm_orig[
        df_norm_orig["phenotype"].str.strip().str.lower() == "normal"
    ].copy()
    df_norm_orig["task1_label"] = 0

    df_healthy = df_cbc[df_cbc["Diagnosis"] == "Healthy"].copy()
    df_healthy["task1_label"] = 0
    df_healthy = df_healthy[FEATURES + ["task1_label"]].dropna()

    df_a200_c = df_a200.rename(columns=RENAME_A2).copy()
    df_aadd_c = df_aadd.rename(columns=RENAME_A2).copy()
    df_pilot_c = df_pilot.rename(columns=RENAME_A2).copy()

    df_a200_c["task1_label"] = df_a200_c["Group"].apply(lambda x: 0 if x == 1 else 1)
    df_aadd_c["task1_label"] = df_aadd_c["Group"].apply(lambda x: 0 if x == 1 else 1)
    df_pilot_c["task1_label"] = df_pilot_c["Diagnosis"].apply(lambda x: 0 if x == 11 else 1)

    for df_s in [df_a200_c, df_aadd_c, df_pilot_c]:
        for col in ["WBC", "PLT"]:
            if col not in df_s.columns:
                df_s[col] = np.nan

    df_task1_raw = pd.concat(
        [
            df_alpha_c[FEATURES + ["task1_label"]],
            df_two_c[FEATURES + ["task1_label"]],
            df_norm_orig[FEATURES + ["task1_label"]],
            df_healthy,
            df_a200_c[FEATURES + ["task1_label"]],
            df_aadd_c[FEATURES + ["task1_label"]],
            df_pilot_c[FEATURES + ["task1_label"]],
        ],
        ignore_index=True,
    )

    n_before = len(df_task1_raw)
    df_task1 = df_task1_raw.copy()
    df_task1["WBC"] = df_task1["WBC"].fillna(df_task1["WBC"].median())
    df_task1["PLT"] = df_task1["PLT"].fillna(df_task1["PLT"].median())
    df_task1 = df_task1.dropna()
    n_after = len(df_task1)

    if verbose:
        print(f"[Task 1] combined rows before cleaning : {n_before}")
        print(f"[Task 1] dropped for missing RBC/MCV/MCH/MCHC (post WBC/PLT imputation): "
              f"{n_before - n_after}")
        print(f"[Task 1] final total                    : {n_after}")
        print(f"[Task 1] Thalassemia (1)                 : {(df_task1['task1_label'] == 1).sum()}")
        print(f"[Task 1] Normal (0)                      : {(df_task1['task1_label'] == 0).sum()}")

    return df_task1


def build_task2(df_cbc, df_skil, verbose=True):
    """Build the WHO anemia-severity dataset (Task 2)."""
    df_cbc_c = df_cbc[~df_cbc["Diagnosis"].isin(EXCLUDE_DIAGNOSES)].copy()
    n_cbc_before = len(df_cbc_c)
    df_cbc_c["task2_label"] = df_cbc_c["HGB"].apply(who_severity)
    df_cbc_sub = df_cbc_c[FEATURES + ["task2_label"]].dropna()
    n_cbc_after = len(df_cbc_sub)

    df_skil_c = df_skil.copy()
    n_skil_before = len(df_skil_c)
    df_skil_c["task2_label"] = df_skil_c["HGB"].apply(who_severity)
    df_skil_sub = df_skil_c[FEATURES + ["task2_label"]].dropna()
    n_skil_after = len(df_skil_sub)

    df_task2 = pd.concat([df_cbc_sub, df_skil_sub], ignore_index=True).dropna()

    if verbose:
        sev_names = {0: "None", 1: "Mild", 2: "Moderate", 3: "Severe"}
        print(f"[Task 2] diagnosed_cbc rows before dropna : {n_cbc_before}, "
              f"after: {n_cbc_after} (dropped {n_cbc_before - n_cbc_after})")
        print(f"[Task 2] SKILICARSLAN rows before dropna  : {n_skil_before}, "
              f"after: {n_skil_after} (dropped {n_skil_before - n_skil_after})")
        print(f"[Task 2] final total                      : {len(df_task2)}")
        for k, v in df_task2["task2_label"].value_counts().sort_index().items():
            print(f"    {sev_names[k]:10s}: {v}")

    return df_task2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Directory containing the raw source files")
    parser.add_argument("--out-dir", default="processed", help="Where to write task1.csv / task2.csv")
    args = parser.parse_args()

    df_alpha, df_two, df_cbc, df_skil, df_a200, df_aadd, df_pilot = load_raw_files(args.data_dir)

    df_task1 = build_task1(df_alpha, df_two, df_cbc, df_a200, df_aadd, df_pilot)
    df_task2 = build_task2(df_cbc, df_skil)

    os.makedirs(args.out_dir, exist_ok=True)
    df_task1.to_csv(os.path.join(args.out_dir, "task1.csv"), index=False)
    df_task2.to_csv(os.path.join(args.out_dir, "task2.csv"), index=False)
    print(f"\nSaved {args.out_dir}/task1.csv and {args.out_dir}/task2.csv")


if __name__ == "__main__":
    main()
