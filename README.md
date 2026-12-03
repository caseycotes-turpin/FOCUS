# FOCUS — Eye-Tracking-Based Task Engagement Detection on Standalone VR

Code accompanying the paper:

> C. Côtes-Turpin, F. Avellaneda and M. Bonenfant, "Embedded Eye-Tracking in Standalone VR: An Edge-Computing Pipeline for Real-Time Task Engagement Monitoring," in *Proc. IEEE International Conference on Artificial Intelligence and eXtended and Virtual Reality (AIxVR)*, 2027.

This repository contains everything needed to reproduce the classification results reported in the paper (Table II, Fig. 2 and the statistical tests): the Unity scripts used to record eye-tracking data on a Pico Neo 3 Pro Eye, and the Python pipeline that labels the data, extracts window-level features, and evaluates the models with Leave-One-Subject-Out (LOSO) cross-validation.

## Repository structure

```
.
├── python/
│   ├── 01_ground_truth.py          # sample-level labels (Engaged / Disengaged)
│   ├── 02_feature_engineering.py   # 1000 ms sliding windows -> 9 oculometric features
│   ├── 03_merge_covariates.py      # adds participant covariates (fatigue, VR experience, age, sex)
│   ├── 04_loso_distillation.py     # LOSO evaluation of all models + statistical tests
│   └── 05_figure_results.py        # Fig. 2 (confusion matrix, per-participant AUC-ROC)
├── unity/
│   ├── EyeTrackingDataLogger.cs    # per-frame eye-tracking logging + real-time I-VT
│   ├── SpawnSystem.cs              # experimental timeline (baseline, two target waves)
│   ├── Target.cs                   # task targets (tag "stimuli")
│   └── Distraction.cs              # distractor objects (tag "distraction")
├── requirements.txt
└── LICENSE
```

## Data availability

The dataset (raw 72 Hz telemetry of 25 participants and derived features) will be released with a forthcoming data descriptor. In the meantime, the anonymized feature dataset is available from the authors upon reasonable request. Data files are therefore not included in this repository.

## Requirements

**Python** (results in the paper were produced with these exact versions; other versions of scikit-learn or XGBoost may give slightly different numbers):

- Python 3.13
- scikit-learn 1.7.2
- XGBoost 1.7.6
- pandas, NumPy, SciPy, Matplotlib

```bash
pip install -r requirements.txt
```

**Unity** (data acquisition only):

- Unity 6000.4.0f1
- PICO Unity Integration SDK 3.3.2
- Tobii XR SDK 3.0.1
- TextMeshPro
- Headset: Pico Neo 3 Pro Eye (72 Hz eye tracking)

## Reproducing the results

Run the scripts in order. Steps 1–3 read and write files in the current working directory.

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `01_ground_truth.py` | `001.csv` … `025.csv` (one raw recording per participant) | `dataset_global_labellise.csv` |
| 2 | `02_feature_engineering.py` | `dataset_global_labellise.csv` | `dataset_features_stw.csv` |
| 3 | `03_merge_covariates.py` | `dataset_features_stw.csv`, `Metadata-confouding_2eanalyse.csv` | `dataset_final_ml.csv` |
| 4 | `04_loso_distillation.py` | `dataset_final_ml.csv` | `results.json` |
| 5 | `05_figure_results.py` | `results.json` | `results_loso.pdf` |

```bash
cd data/                                   # folder containing the raw recordings
python ../python/01_ground_truth.py
python ../python/02_feature_engineering.py
python ../python/03_merge_covariates.py
python ../python/04_loso_distillation.py dataset_final_ml.csv results.json
python ../python/05_figure_results.py results.json results_loso.pdf
```

Step 4 takes a few minutes on a laptop (25 outer folds, each with an inner 5-fold threshold search).

### Method summary

- **Ground truth.** Samples in the 2 s (144 samples) preceding a score increment are labeled *Engaged* (1). Samples where the gaze hits an object tagged `autre` (other), and that are not already labeled *Engaged*, are labeled *Disengaged* (0). Other samples are discarded.
- **Windows.** 72-sample windows (1000 ms at 72 Hz) with a step of 36 samples (50% overlap), computed separately for each participant. Each window takes the majority label of its samples. This yields 13,245 windows (65.7% Engaged, 34.3% Disengaged).
- **Features.** Mean, maximum and variance of angular velocity; proportions of fixation and saccade samples (I-VT, 30 deg/s); number of blink samples; variance of each component of the gaze direction vector; plus four participant covariates (KSS fatigue score, VR experience, age, sex).
- **Models.** Majority-class baseline, MLP (one hidden layer of 16 units), XGBoost (library defaults), Random Forest (50 trees, max depth 10, balanced class weights). The decision threshold on P(Disengaged) is selected in each LOSO fold by maximizing Macro-F1 in an inner 5-fold group cross-validation on the training participants only.
- **Born-Again Tree.** In each fold, a decision tree (max depth 8) is trained to reproduce the Random Forest's thresholded decisions on the training windows (teacher–student distillation inspired by Vidal & Schiffer, ICML 2020).
- **Statistics.** Friedman test on per-participant AUC-ROC, followed by pairwise Wilcoxon signed-rank tests with Bonferroni correction.

### Expected results

Means across the 25 LOSO folds:

| Model | Accuracy | Macro-F1 | AUC-ROC | Precision (Dis.) | Recall (Dis.) |
|---|---|---|---|---|---|
| Baseline (majority) | 65.7% | 0.396 | 0.500 | 0.000 | 0.000 |
| MLP | 62.7% | 0.535 | 0.606 | 0.478 | 0.393 |
| XGBoost | 63.7% | 0.575 | 0.621 | 0.458 | 0.424 |
| Random Forest | 63.1% | 0.574 | 0.630 | 0.460 | 0.450 |
| Born-Again Tree | 62.8% | 0.565 | 0.592 | 0.455 | 0.417 |

Friedman test: χ² = 55.42, p < 0.001.

## Unity data acquisition

`EyeTrackingDataLogger.cs` records one CSV row per rendered frame in the headset's persistent storage. Attach it to a child of the main camera: its local rotation follows the combined gaze orientation returned by the PICO SDK. Each row contains:

| Column | Description |
|---|---|
| `Temps(s)` | Time since application start (s) |
| `Clignement` | Blink (both eyes openness < 0.1) |
| `VitesseAngulaire` | Angular gaze velocity (deg/s) |
| `EtatRegard` | I-VT state: `Fixation`, `Saccade` or `Blink` |
| `DirRegardX/Y/Z` | Combined gaze direction (unit vector) |
| `TagObjetTouche` | Tag of the object hit by the gaze ray: `stimuli`, `distraction`, `autre` (other) or `Rien` (nothing) |
| `NomObjetTouche` | Name of the object hit |
| `Score` | Current task score |

Column names are in French because the Python pipeline expects them.

`SpawnSystem.cs` drives the session timeline: a 5 s resting baseline, a first wave of 50 targets (one every 3 s), a 5 s pause, a second wave of 50 targets (one every 2 s), then the application quits. Targets (`Target.cs`) face the participant and disappear after 3 s.

The logger reads the task score from a `LaserProjectile.score` static field provided by the interaction script of the project.

The on-device real-time inference pipeline is not part of this repository.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{cotesturpin2027focus,
  author    = {C{\^o}tes-Turpin, Casey and Avellaneda, Florent and Bonenfant, Maude},
  title     = {Embedded Eye-Tracking in Standalone {VR}: An Edge-Computing Pipeline for Real-Time Task Engagement Monitoring},
  booktitle = {Proceedings of the IEEE International Conference on Artificial Intelligence and eXtended and Virtual Reality (AIxVR)},
  year      = {2027},
  note      = {To appear}
}
```

## Ethics

Data were collected with the approval of the CERPE-Plurifacultaire research ethics committee of the Université du Québec à Montréal (certificate no. 2025-6632). All participants provided informed written consent.

## License

The code is released under the MIT License (see `LICENSE`). The license does not cover the dataset.

## Contact

Casey Côtes-Turpin — Université du Québec à Montréal
