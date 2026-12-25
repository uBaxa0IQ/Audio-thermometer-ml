# Predicting water temperature from pouring sounds

How accurately can a short recording predict the temperature of water in °C?
This project compares **Random Forest** and **CatBoost** on the same recordings,
tunes both pipelines with **Optuna**, and explains individual predictions with **TreeSHAP**.

## Results on 450 recordings

| Regressor | 5-fold tuning MAE ± SD (°C) | Holdout MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|---:|
| Random Forest | 10.46 ± 1.43 | 9.43 | 12.69 | 0.752 |
| **CatBoost** | **9.62 ± 0.85** | **9.38** | **12.51** | **0.759** |

**CatBoost** is the default in the app because it scored better during tuning.
The 90-recording holdout gives nearly equal overall errors. The paired MAE
difference (CatBoost minus Random Forest) was −0.05 °C with a 95% bootstrap
interval of −1.60 to +1.46 °C across 10,000 resamples. This leaves the ranking
uncertain. The interval does not account for training variability or correlations
between recordings from the same session.

![Predicted versus measured values and global SHAP contributions](docs/comparison.png)

The overall MAE hides a reversal between recording groups.

| Original rate | Holdout recordings | Random Forest MAE (°C) | CatBoost MAE (°C) |
|---|---:|---:|---:|
| 44.1 kHz | 71 | 8.37 | 7.65 |
| 48 kHz | 19 | 13.38 | 15.82 |

Recording setup and sample rate vary together in this dataset. The smaller
group contains just 19 test recordings, so the breakdown is descriptive.
Both models assigned the largest mean absolute SHAP contribution to
`spectral_contrast_5`. CatBoost also relied heavily on `spectral_contrast_6`,
while the forest used it much less. These are associations learned by the models.

The selected CatBoost pipeline uses unsmoothed audio, depth 3 and 584 iterations.
The forest uses Gaussian smoothing and 200 trees with maximum depth 10.
Both use time-shift augmentation.

These numbers describe a **mixed-source internal holdout**. The project already used
these recordings in earlier coursework. A random recording split does not establish
performance on unseen microphones, rooms or recording sessions. In the
[original experiments](docs/coursework.md), small cross-source checks produced
errors around 21–22 °C. The historical 8.23 °C mixed-set MAE also involved choosing
preprocessing on the test data, so it is unsuitable as a baseline for this comparison.

## Evaluation design

1. Read only `dataset/merge_dataset/*.wav`, sort by filename, reject duplicate decoded
   mono audio, and read the measured temperature from the filename prefix.
   Each recording has exactly one row in the split manifest.
2. Reserve 90 recordings. Stratify by original sample rate and temperature band
   (below 30, 30 to below 60, and 60 °C or above). Use the same stratification for
   five shuffled folds on the other 360 recordings. Seed 52 fixes the split.
   Neither original sample rate nor filename is a predictor.
3. Resample to 22,050 Hz mono. Compute 52 numeric features with librosa:
   39 MFCC statistics (means, standard deviations, mean deltas), four spectral
   descriptors (centroid, bandwidth, rolloff, flatness), seven spectral contrast
   values, zero-crossing rate and RMS. Feature names follow the extraction order.
4. Tune each pipeline for 20 sequential Optuna TPE trials on the same folds.
   Precompute deterministic variants per training recording. Each trial chooses
   raw or Gaussian-smoothed audio (σ = 1 sample), with or without a 70 ms circular
   shift as an additional training example. Only fitting rows can contribute
   shifted copies. Validation and holdout contain originals only.
5. Minimize mean validation MAE. For CatBoost use RMSE loss and early stopping on
   validation MAE (45 rounds, maximum 600 trees). Refit with the median best tree
   count across the winning trial's folds. For Random Forest tune the tree count,
   depth, minimum leaf size, feature fraction and bootstrap sampling.
   [Search spaces](code/tuning.py) and [selected parameters](docs/run.json) are available.
6. Refit both on the 360 training recordings and choose the GUI default by CV MAE
   before evaluating the 90 holdout recordings. CV scores are tuning results.
   The holdout compares two complete tuned pipelines. A paired bootstrap resamples
   recordings with both model errors together, keeping the trained models fixed.
7. Compute tree-path-dependent SHAP values and verify that the expected value plus
   all 52 signed contributions reproduces every prediction. Importance is the mean
   absolute contribution on the holdout. Correlated features can share attribution.

## Run locally

Tested with Python 3.12.3 on Windows. The WAV files are excluded from Git.
Place one copy of each recording under `dataset/merge_dataset/`, using names such
as `23.5_001.wav`. The benchmark includes 352 files recorded at 44.1 kHz from
[Audio Thermometer, Rohlin & Thulin, Uppsala University (2022)](https://uu.diva-portal.org/smash/record.jsf?pid=diva2:1668412)
(CC BY-NC 4.0) and 98 personal recordings at 48 kHz. Exact reproduction
requires the same files. The tests generate temporary synthetic data.

From the repository root in PowerShell, create an environment for a fresh checkout.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code\requirements.txt
```

Run the tests, train, then open the desktop app.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe code\main.py --trials 20 --jobs 4
.\.venv\Scripts\python.exe code\gui.py
```

Select a WAV and a model, then click **Predict Temperature**. The GUI uses the
same preprocessing as training. Input filenames need no temperature label.
The chart displays the ten largest signed SHAP contributions in °C for this recording.

## Artifacts

`code/comparison_results/` is generated locally. Use `--data` and `--out` to
run a separate experiment without changing the GUI defaults.

| Files | Contents |
|---|---|
| `split.csv` | Source rate, label, audio fingerprint and fold (−1 for holdout) |
| `*_trials.csv`, `*_best.json` | Search history, fold scores and chosen hyperparameters |
| `run.json`, `*.joblib` | Feature schema, selected model and both fitted regressors |
| `metrics.csv`, `by_rate.csv`, `paired_difference.csv` | Overall scores, group breakdown and paired MAE difference |
| `predictions.csv`, `*_shap.csv` | Predictions, absolute errors and per-recording explanations |
| `importance.csv`, `comparison.png` | Global feature attributions and comparison chart |

The earlier grid search is available as `code/coursework.py`. It now uses a
separate validation subset for preprocessing and keeps augmented copies out of
validation folds. Its outputs go to `code/coursework_results/`, leaving the
[historical plots](code/final_analysis_results/) intact.
