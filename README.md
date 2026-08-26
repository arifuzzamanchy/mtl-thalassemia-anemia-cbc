# Multi-Task Learning for Thalassemia Carrier Detection and Anemia Severity Prediction

Code accompanying the paper *"Multi-Task Learning for Joint Thalassemia Carrier
Detection and Anemia Severity Prediction Using Routine CBC Parameters"*
(Md. Arifuzzaman Chy, Mithun Dutta — Rangamati Science and Technology University).

A hard-parameter-sharing Multi-Task Learning (MTL) model that jointly predicts
(1) thalassemia carrier status and (2) WHO anemia severity grade from six
routine Complete Blood Count (CBC) parameters — RBC, MCV, MCH, MCHC, WBC, PLT
— available on essentially any basic hematology analyzer.

## Results summary

| Task | Metric | MTL Ensemble | 95% CI |
|---|---|---|---|
| Thalassemia carrier detection | AUROC | 0.9410 | [0.9137, 0.9649] |
| WHO anemia severity (4-class) | Macro F1 | 0.9280 | [0.8956, 0.9557] |
| SKILICARSLAN-naive variant (n=15,300, previously unseen) | Accuracy / Weighted F1 | 90.9% / 0.91 | — |

**Note on the third row:** the main MTL ensemble's Task 2 training pool includes 80% of the SKILICARSLAN dataset, so its internal test performance is not a clean generalization estimate for that source. A separate ensemble variant — trained with SKILICARSLAN fully excluded — was evaluated once on the complete, unseen SKILICARSLAN cohort to obtain this honest estimate. See Section IV of the paper for details.

See the paper for full baseline comparisons, ablations, calibration analysis, and SHAP-based interpretability results.

## Repository structure

```
.
├── src/
│   ├── model.py        # MTLModel definition (shared backbone + 2 heads)
│   ├── data_prep.py     # Builds Task 1 / Task 2 datasets from raw source files
│   └── train_mtl.py     # Trains the 3-seed MTL ensemble
├── notebooks/
│   └── full_pipeline.ipynb   # Original end-to-end analysis notebook
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

```bash
git clone https://github.com/arifuzzamanchy/mtl-thalassemia-anemia-cbc.git
cd mtl-thalassemia-anemia-cbc
pip install -r requirements.txt
```

## Data

This repository does **not** redistribute the raw patient-level CBC data.
All source datasets are third-party public releases; download them from
their original hosts and place them in a single directory:

| File | Source |
|---|---|
| `alphanorm.csv` | Kaggle — letslive, "Alpha thalassemia dataset – carriers vs normal" |
| `twoalphas.csv` | Kaggle — plenoi, "Thalassemia dataset" |
| `diagnosed_cbc_data_v4.csv` | Kaggle — E. Aboelnaga, "Anemia types classification" |
| `SKILICARSLAN_Anemia_DataSet.xlsx` | Kaggle — S. Hoca, "Anemia disease dataset" |
| `Alpha-2_200322.xlsx`, `Alpha-2_addition-230622.xlsx`, `alpha2-research_pilot.xlsx` | Thai alpha-thalassemia genotyping cohort (see paper references) |

## Reproducing the results

```bash
# 1. Build the two task datasets from the raw files
python src/data_prep.py --data-dir /path/to/raw/files --out-dir processed

# 2. Train the 3-seed MTL ensemble
python src/train_mtl.py --task1-csv processed/task1.csv \
                         --task2-csv processed/task2.csv \
                         --out-dir models
```

`data_prep.py` prints the number of records dropped at each cleaning step
(missing CBC values, excluded diagnoses) for full transparency.

The complete original analysis — including baseline models, SHAP explainability, calibration, and the SKILICARSLAN generalization check — is in `notebooks/full_pipeline.ipynb`.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{chy2026mtl,
  title     = {Multi-Task Learning for Joint Thalassemia Carrier Detection and Anemia Severity Prediction Using Routine CBC Parameters},
  author    = {Chy, Md. Arifuzzaman and Dutta, Mithun},
  booktitle = {Proceedings of [venue]},
  year      = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Contact

Md. Arifuzzaman Chy — arifuzzaman.chy@rmstu.edu.bd
Dept. of Computer Science and Engineering, Rangamati Science and Technology University
