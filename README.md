# Caoug: A Novel Residual Marker-Guided Camouflage Augmentation Method for Multi-Class Fraud Detection under Feature Camouflage Drift

This repository contains the code, configuration and result tables for the article **"Caoug: A Novel Residual Marker-Guided Camouflage Augmentation Method for Multi-Class Fraud Detection under Feature Camouflage Drift"**, submitted to the *International Journal of Intelligent Engineering and Systems* (IJIES).

Authors: Izra Noor Zahara Aliya, Kelly Rossa Sungkono\*, Riyanarto Sarno, Agus Tri Haryono, Siska Arifiani, Bilqis Amaliah
Department of Informatics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia
\*Corresponding author: kelly@its.ac.id

## Overview

Fraud classes are usually recognised by a few strong features (class markers). When fraudsters change their behaviour so that some of these markers look like legitimate transactions (feature camouflage), a model trained on past data loses recall for that class, while other classes are not affected.

**Caoug** is a training-time augmentation method that prepares a static classifier for this kind of drift. For every fraud class it:

1. **Finds the strong markers** of the class using the Kolmogorov-Smirnov (KS) statistic against the other classes on the training data, relative to the strongest marker of the class (threshold ρ).
2. **Builds residual-marker samples**: a random subset of the strong markers (1 to |M<sub>c</sub>| − 1 features) takes the values of a legitimate donor row, while at least one strong marker always stays intact as residual evidence of the class.
3. **Adds a KS-guided masking component** that masks features in proportion to their discriminative power, so the model does not rely on a single marker.
4. **Allocates synthetic samples by class fragility**, giving more samples to classes whose decisions depend on fewer markers.

No stream label is used to train, calibrate or select anything. Caoug parameters are selected on a clean validation period with separate selection seeds.

## Dataset

The experiments use the public **Enterprise Fraud Dataset** from Kaggle:
[mohamedadeldesak/enterprise-fraud-dataset](https://www.kaggle.com/datasets/mohamedadeldesak/enterprise-fraud-dataset) (`enterprise_fraud_dataset.csv`).

- Six classes: `legit`, `identity_theft`, `account_takeover`, `card_testing`, `fraud_ring`, `synthetic_identity`.
- The dataset is synthetic. It contains a built-in camouflage drift from 11 April 2025, mainly in the `identity_theft` class.
- Chronological split: TRAIN from 1 January to 20 March 2025, VALIDATION from 21 to 31 March 2025, and the April 2025 stream as the test period.
- Identifiers, `timestamp`, `day`, `label` and `financial_loss` are excluded from the features to avoid leakage.

The dataset is not redistributed in this repository. The notebook downloads it with `kagglehub`, or reads it from a local folder.

## Repository structure

```
.
├── caoug_experiments.ipynb   # every experiment of the article, from preprocessing to figures
├── requirements.txt
├── results/
│   ├── config.json           # full configuration and run tag of the reported run
│   ├── tables/               # every result table (CSV)
│   └── figures/              # every figure (PNG and PDF)
└── README.md
```

## Installation

Python 3.10 or newer is recommended.

```bash
git clone [repository URL]
cd caoug
pip install -r requirements.txt
```

A CUDA GPU is optional. XGBoost uses it automatically when PyTorch detects one, which shortens the full run considerably.

## Running the experiments

1. Open `caoug_experiments.ipynb` (Kaggle, Colab or a local Jupyter server).
2. Make sure the dataset is reachable:
   - on Kaggle, attach the dataset to the notebook;
   - elsewhere, `kagglehub` downloads it automatically (a Kaggle API token is needed), or place `enterprise_fraud_dataset.csv` in the working folder.
3. In the configuration cell, choose the mode:
   - `QUICK_TEST = True` runs a reduced version of every experiment (3 seeds) to check the code. **These numbers are not for reporting.**
   - `QUICK_TEST = False` runs the full protocol with 10 seeds (42 to 51).
4. Run all cells.

Every seed is cached in `run/seed_<seed>_<run tag>.pkl`, so an interrupted run continues from the last finished seed. The run tag is a hash of the whole configuration, so changing any setting starts a fresh cache.

All tables are written to `tables/`, all figures to `figures/`, and everything is zipped into `hasil_caoug.zip` at the end.

## Experiments

| Experiment | Question |
|---|---|
| Natural drift (April) | Does Caoug improve detection on the dataset's built-in camouflage drift? |
| Simulated drift scenarios | Does it hold when other classes are camouflaged, including six additional drift mechanisms? |
| Stream evaluation | How does every method behave block by block (5,000 transactions per block)? |
| Rolling windows | Are the gains stable when the training window moves? |
| Ablation | What does each component of Caoug contribute? |
| Sensitivity | How sensitive is Caoug to ρ, λ and the augmentation ratio? |
| Learners | Does Caoug help XGBoost, LightGBM, Random Forest and MLP? |
| Error analysis and calibration | Where do the remaining errors come from, and are the probabilities calibrated (Brier score, log loss, ECE)? |
| Feature attribution | Does the model use more markers after augmentation (SHAP)? |
| Oracle retraining | How close is a static Caoug model to retraining with true labels (delay 0 and 2 blocks)? |
| Cost and scalability | What is the training cost for different training sizes? |

Baselines: no augmentation (weighted and unweighted), random oversampling, SMOTE, Borderline-SMOTE, ADASYN, Mixup, and SCARF-style feature swapping.

Statistics: mean and standard deviation over 10 seeds, day-level bootstrap confidence intervals as the primary evidence, and paired Wilcoxon tests with Holm correction as secondary evidence.

## Main results

XGBoost on the natural April drift, mean over 10 seeds (full results in `results/tables/natural_summary.csv`):

| Method | Macro-F1 | MCC | F1 `identity_theft` | Recall `identity_theft` |
|---|---|---|---|---|
| No augmentation | 0.911 | 0.815 | 0.582 | 0.412 |
| SMOTE | 0.911 | 0.815 | 0.582 | 0.412 |
| SCARF-style swap | 0.871 | 0.812 | 0.630 | 0.468 |
| **Caoug** | **0.951** | **0.902** | **0.822** | **0.702** |

Caoug raises the F1 of the camouflaged class by about 0.24, while the F1 of the other classes changes by less than 0.01.

## Citation

The article is under review. Please cite it as follows until the published reference is available:

```bibtex
@article{aliya2027caoug,
  title   = {Caoug: A Novel Residual Marker-Guided Camouflage Augmentation Method for Multi-Class Fraud Detection under Feature Camouflage Drift},
  author  = {Aliya, Izra Noor Zahara and Sungkono, Kelly Rossa and Sarno, Riyanarto and Haryono, Agus Tri and Arifiani, Siska and Amaliah, Bilqis},
  journal = {International Journal of Intelligent Engineering and Systems},
  year    = {2027},
  note    = {Under review}
}
```

## Acknowledgment

This work was funded by the Department of Informatics, Institut Teknologi Sepuluh Nopember, through the Departmental Grant Scheme - Batch I, year 2026 (Grant No. 3053/PKS/ITS/2026).

## License

This code is released under the MIT License. See `LICENSE` for details.
