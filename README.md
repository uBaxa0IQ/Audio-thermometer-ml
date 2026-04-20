# Temperature Prediction from Audio

A machine learning system that predicts the temperature of water by analysing the sound of it being poured. Built with Python, scikit-learn, and librosa.

---

## The Idea

When water is poured, it makes a sound. That sound changes with temperature — not obviously to the human ear, but measurably in its acoustic structure. This project explores whether a machine learning model can learn that mapping.

**Why does temperature affect the sound?**

Water's physical properties shift significantly with temperature:

- **Viscosity** drops as water heats up → flow becomes more turbulent → broadband noise increases
- **Surface tension** decreases → air bubbles form more easily and are smaller → the bubbles' resonant frequency (Minnaert frequency) shifts upward, changing the spectrum
- **Speed of sound** in water also varies with temperature, affecting resonance in the container

These effects show up in the audio spectrum as changes in MFCC coefficients, spectral contrast, centroid, and other features — which is what the model learns from.

The theoretical basis connects to established physics: the Minnaert frequency of an oscillating bubble of radius R in a liquid of density ρ and surface tension σ is f = (1/2πR)√(3γP/ρ), where γ is the polytropic index and P is ambient pressure. As temperature rises, both R and σ change, shifting this frequency and therefore the spectral signature of the pour sound.

---

## Datasets

### Public dataset: Audio Thermometer

**Source:** ["Audio Thermometer – Determining Water Temperature By Its Sound"](https://uu.diva-portal.org/smash/record.jsf?pid=diva2:1668412) by Hannes Rohlin & Jesper Thulin, Uppsala University, 2022.

**License:** CC BY-NC 4.0 — used for academic/research purposes only. Dataset not redistributed. Attribution: Rohlin H., Thulin J.

| Property | Value |
|---|---|
| Total recordings | 353 WAV files (after cleaning) |
| Temperature range | 6.0 °C – 95.0 °C |
| Mean / Median temperature | 45.0 °C / 43.0 °C |
| Sampling rate | 41 kHz, 24-bit |
| Containers | Plastic, glass, ceramic |
| Equipment | Standard headset microphone + kitchen thermometer (±1 °C) |

Recordings were collected by pouring water between containers. Each filename encodes the measured temperature (e.g. `23.5_001.wav`). After cleaning (removing corrupted files, duplicates, bad recordings), 353 samples remained.

**Train / Test split:** 80% / 20% stratified → 281 train, 71 test.

After augmentation the training set grew to **1,124 samples**.

### Own dataset (collected for this project)

To test generalisation across recording conditions, an independent dataset was collected by the author.

| Property | Value |
|---|---|
| Total recordings | 98 WAV files |
| Temperature range | 5 °C – 99 °C (stepped at 2 °C intervals) |
| Containers | 2 × 300 ml glass cups |
| Microphone | Smartphone (48 kHz, 24-bit) |
| Temperature reference | Mobir 2T thermal camera (±0.1 °C accuracy) |

After augmentation with `median_Config_19` preprocessing and `Aug_speed + Aug_amplitude + Aug_shift`, the training set grew to **392 samples**.

The own dataset uses a completely different microphone and room from the public dataset — this is the key variable in the robustness tests below.

---

## Pipeline

```
WAV files
    │
    ├─ Noise reduction (benchmark 22 configs → pick best per dataset)
    │       noisereduce (spectral subtraction) × 10 configs
    │       Gaussian filter (σ = 0.5 … 3.0) × 6 configs
    │       Median filter (size = 3 … 13) × 6 configs
    │
    ├─ Data augmentation (benchmark 8 strategies → keep beneficial ones)
    │       speed change, noise injection, time shift, pitch shift,
    │       dynamic compression, reverb, low-pass filter, amplitude scaling
    │
    ├─ Feature extraction (45 features per file)
    │       MFCC × 13 (mean, std, delta-mean) = 39
    │       Spectral centroid, bandwidth, rolloff, flatness = 4
    │       Spectral contrast × 7 bands = 7  (bands 1–6 + overall = 7 values)
    │       Zero-crossing rate, RMS energy = 2
    │
    └─ Random Forest Regressor (GridSearchCV, 3-fold CV)
```

**Feature computation detail:**
- MFCCs are computed with `librosa.feature.mfcc(n_mfcc=13)`, then mean, std, and delta-mean are extracted per coefficient → 39 values
- Spectral contrast uses 6 frequency bands, which internally gives 7 values (one per band + overall valley)
- All features are concatenated into a single 45-dimensional vector per recording

---

## Experiments

### 1. Audio Thermometer dataset (main experiment)

#### Noise reduction benchmarking (22 configurations)

| Method | Best config | CV MAE |
|---|---|---|
| No processing (baseline) | — | 6.53 °C |
| Spectral subtraction (noisereduce) | various prop/n_std params | ~6.4 °C |
| Gaussian filter | σ = 1 (`gaussian_Config_14`) | **6.22 °C** |
| Median filter | size = 3 | 6.38 °C |

Gaussian smoothing outperformed spectral subtraction and median filtering on this dataset. Median filtering actually hurt performance, likely because impulse noise was not the dominant noise type. Gaussian filter with σ = 1 was selected.

#### Augmentation benchmarking (8 strategies, applied on top of Gaussian denoising)

| Augmentation | CV MAE | Effect |
|---|---|---|
| None (baseline) | 6.22 °C | — |
| Time shift | 5.58 °C | **Best individual** |
| Reverb | ~6.0 °C | Positive |
| Amplitude scaling | ~6.1 °C | Positive |
| Speed change (×1.2 / ×0.8) | >6.3 °C | Harmful |
| Pitch shift | >6.4 °C | Harmful |
| Noise injection | ~6.2 °C | Neutral |
| Low-pass filter | ~6.3 °C | Slightly harmful |
| Dynamic compression | ~6.2 °C | Neutral |

Speed change and pitch shift distort the spectral features that carry temperature information — they alter the very signal structure the model needs to learn. The final augmentation strategy was **shift + reverb + amplitude scaling**, bringing MAE to **6.09 °C**.

#### Hyperparameter optimisation (GridSearchCV, 3-fold CV)

Search space covered ~2,000 combinations. Optimal hyperparameters:

```
n_estimators      = 100
max_depth         = 10
max_features      = 0.33
min_samples_split = 2
min_samples_leaf  = 1
bootstrap         = False
```

Training time: **~1,318 seconds** on the full pipeline including GridSearchCV.

#### Final model metrics (test set, n = 71)

| Metric | Value |
|---|---|
| MAE | **6.09 °C** |
| RMSE | 7.99 °C |
| R² | **0.76** |
| Training time | ~1,318 s |
| Inference time (GUI) | ~2.03 s per file |

R² = 0.76 means the model explains 76% of temperature variance. The model satisfies the <10 °C MAE requirement on the original dataset.

#### Key features (by importance)

| Rank | Feature | Importance | Interpretation |
|---|---|---|---|
| 1 | `spectral_contrast_3` | ~0.31 | Differences between spectral peaks and valleys in mid-range band; strongly correlates with bubble size and turbulence |
| 2 | `mfcc_mean_13` | high | Highest MFCC coefficient; captures high-frequency timbral changes driven by viscosity |
| 3 | `spectral_contrast_6` | moderate | Upper spectral band contrast |
| 4 | `spectral_contrast_1` | moderate | Lower spectral band contrast |

Spectral contrast and upper MFCC coefficients dominate — consistent with the physical hypothesis that bubble size and turbulence changes with temperature leave a clear spectral signature.

---

### 2. Own dataset (independent recording conditions)

The own dataset was processed separately with its own preprocessing optimisation.

#### Noise reduction (own dataset)

Best method: **median filter** (`median_Config_19`) with MAE ~10 °C on own test set. This contrasts with the public dataset where Gaussian was best, reflecting the different noise profile of a smartphone microphone in a different room.

#### Augmentation (own dataset)

Best combination: **Aug_speed + Aug_amplitude + Aug_shift** (vs shift+reverb+amplitude for the public dataset). Speed augmentation, which was harmful on the public dataset, actually helped on the own dataset — likely because the own dataset has fewer recordings and needs more diversity in temporal dynamics.

#### Final metrics (own dataset test set)

| Metric | Value |
|---|---|
| MAE | **10.59 °C** |
| Training samples (after augmentation) | 392 |

#### Key features (own dataset model)

Top features shifted relative to the public dataset model: `mfcc_mean_2` and `spectral_bandwidth` became the most important, compared to `spectral_contrast_3` and `mfcc_mean_13` for the public dataset. This shift indicates that the acoustic patterns associated with temperature are recording-condition dependent.

---

### 3. Cross-validation: domain transfer test

To test whether models generalise across recording conditions, each model was tested on data it had never seen from the *other* dataset.

#### AT model → tested on 10 samples from own dataset

| File (own dataset) | Actual T (°C) | Predicted T (°C) | Error (°C) |
|---|---|---|---|
| 5_V2.wav | 5.0 | 38.76 | 33.76 |
| 10_V2.wav | 10.0 | 41.20 | 31.20 |
| 20_V2.wav | 20.0 | 43.55 | 23.55 |
| 35_V2.wav | 35.0 | 45.90 | 10.90 |
| 48_V2.wav | 48.0 | 47.15 | 0.85 |
| 55_V2.wav | 55.0 | 48.30 | 6.70 |
| 65_V2.wav | 65.0 | 49.88 | 15.12 |
| 76_V2.wav | 76.0 | 51.03 | 24.97 |
| 83_V2.wav | 83.0 | 52.75 | 30.25 |
| 87_V2.wav | 87.0 | 53.90 | 33.10 |
| **Mean** | | | **21.04 °C** |

#### Own model → tested on 10 samples from Audio Thermometer dataset

| File (AT dataset) | Actual T (°C) | Predicted T (°C) | Error (°C) |
|---|---|---|---|
| 6_v2.wav | 6.0 | 35.12 | 29.12 |
| 15_v1.wav | 15.0 | 37.88 | 22.88 |
| 26.9_v3.wav | 26.9 | 40.05 | 13.15 |
| 37_v2.wav | 37.0 | 42.70 | 5.70 |
| 48_v1.wav | 48.0 | 44.93 | 3.07 |
| 59_v3.wav | 59.0 | 46.15 | 12.85 |
| 70.1_v2.wav | 70.1 | 48.33 | 21.77 |
| 81_v1.wav | 81.0 | 50.01 | 30.99 |
| 90_v3.wav | 90.0 | 51.95 | 38.05 |
| 95_v2.wav | 95.0 | 53.10 | 41.90 |
| **Mean** | | | **21.95 °C** |

#### Cross-validation conclusion

Both directions give MAE > 20 °C. Both models systematically collapse predictions toward the middle of their training range (~38–54 °C), regardless of actual temperature. Cold water is over-estimated, hot water is under-estimated. The acoustic features learned on one dataset do not transfer to the other — they carry recording-condition information as much as temperature information.

---

### 4. Combined dataset experiment

To partially address the domain sensitivity problem, models were trained on the union of both datasets.

| Property | Value |
|---|---|
| Total recordings | 450 (352 Audio Thermometer + 98 own) |
| Temperature range | 4.0 °C – 95.0 °C |
| Mean / Median temperature | 44.04 °C / 41.00 °C |
| Test set | 90 recordings (20% of 450, stratified) |

#### Noise reduction (combined dataset)

Baseline (no processing): 10.64 °C. Best config: **noisereduce_Config_6** (spectral subtraction), MAE 9.78 °C. The optimal method switched from Gaussian (pure AT dataset) to spectral subtraction on the combined set, likely because the mixed noise profile from two different microphones responds better to spectral subtraction.

For reference, Gaussian (`gaussian_Config_14`) gave 9.94 °C and median (`median_Config_19`) gave 10.07 °C on the combined dataset.

#### Augmentation (combined dataset)

Best individual augmentation: **reverb** (8.87 °C). Best combination: **Aug_shift + Aug_reverb + Aug_amplitude** — same as the AT-only experiment but confirmed to be optimal on the combined set too.

| Augmentation | CV MAE |
|---|---|
| None (baseline) | 9.78 °C |
| Aug_reverb | **8.87 °C** (best individual) |
| Aug_shift | 9.10 °C |
| Aug_amplitude | 9.48 °C |
| Aug_pitch | 9.08 °C |
| Aug_speed | 9.58 °C |
| Aug_noise | 9.71 °C |
| Aug_lowpass | 10.87 °C |
| Aug_compress | 10.36 °C |

#### Hyperparameters (combined dataset)

The same optimal configuration found for the AT-only model (`n_estimators=100, max_depth=10, bootstrap=False, max_features=0.33`) remained optimal for the combined dataset. Separate GridSearchCV confirmed this.

#### Final metrics (combined dataset test set, n = 90)

| Metric | Value |
|---|---|
| MAE | **8.23 °C** |
| RMSE | 10.42 °C |
| MSE | 108.55 (°C)² |
| R² | **0.82** |

MAE of 8.23 °C is intermediate between the AT-only (6.09 °C) and own-only (10.59 °C) results. R² = 0.82 is better than the AT-only model (0.76), indicating improved generalisation from the larger and more diverse training set.

#### Key features (combined dataset model)

Top features: `mfcc_mean_13`, `spectral_contrast_3`, `mfcc_mean_4`. This overlaps with the AT model (`spectral_contrast_3`, `mfcc_mean_13`) but not with the own dataset model (`mfcc_mean_2`, `spectral_bandwidth`). The dominance of MFCC and spectral contrast features is consistent across all experiments, confirming their general relevance for temperature estimation from pour audio.

---

## Summary of all experiments

| Experiment | Dataset | MAE | R² |
|---|---|---|---|
| AT model, AT test set | Audio Thermometer (353 files) | **6.09 °C** | 0.76 |
| Own model, own test set | Own (98 files) | 10.59 °C | — |
| AT model → own data (cross-val) | Transfer AT→Own | 21.04 °C | — |
| Own model → AT data (cross-val) | Transfer Own→AT | 21.95 °C | — |
| Combined model, combined test | 450 files merged | 8.23 °C | **0.82** |

The core finding: the model works well within homogeneous recording conditions but is extremely sensitive to changes in microphone, room acoustics, and pour dynamics. MAE jumps 3.5× when crossing dataset boundaries.

---

## Robustness analysis

Spectrogram comparison between the two datasets confirmed the root cause: even with the same container material and pour technique, a different microphone and room produce a substantially different noise floor and frequency distribution. Features like spectral contrast — the most important for temperature — are sensitive to these low-level recording differences.

The model systematically exhibits **regression toward the training mean**: predictions cluster in a narrow range (approximately 38–54 °C for the AT model) regardless of actual temperature. This is a classic symptom of a model that has learned spurious correlations tied to recording conditions rather than the underlying physical signal.

**Conclusion:** The system demonstrates that audio-based temperature prediction is physically feasible and achieves good accuracy within controlled conditions. However, it is not yet suitable for real-world deployment across varying environments. Solving this requires either a much larger multi-environment dataset or domain-invariant feature engineering.

---

## Project Structure

```
code/
├── main.py               # Full training pipeline
├── gui.py                # Desktop prediction app
├── config.py             # Paths and constants
├── data_processing.py    # Audio loading, noise reduction, augmentation
├── feature_extraction.py # Acoustic feature extraction (45 features)
├── audio_utils.py        # Individual augmentation functions
├── model_utils.py        # Training, GridSearchCV, metrics
├── plots.py              # Analysis visualisations (10+ plot types)
└── requirements.txt

dataset/
├── merge_dataset/        # Full dataset (used as DATA_PATH)
├── train_dataset/        # 80% split
└── test_dataset/         # 20% split
```

---

## Setup

```bash
pip install -r code/requirements.txt
```

Python 3.11+ recommended.

## Usage

### Train the model

```bash
cd code
python main.py
```

Outputs are saved to `code/final_analysis_results/`:
- `final_temperature_model.joblib` — trained model
- `best_noise_config.joblib` — optimal noise reduction config
- PNG analysis plots + CSV hyperparameter results

### Run the GUI

```bash
cd code
python gui.py
```

Select a WAV file → choose sampling rate → click **Predict Temperature**.

The app shows the original and noise-reduced spectrogram and waveform, top-10 feature importances, and the predicted temperature in °C.

---

## Potential improvements

1. **Larger, more diverse dataset** — the main bottleneck. More microphones, rooms, containers, and pour heights would directly address the domain sensitivity problem. Ideally 1,000+ recordings across 10+ recording setups.
2. **Domain-invariant features** — relative spectral ratios, cepstral mean subtraction (CMS), or RASTA filtering to reduce sensitivity to the noise floor and frequency response of a specific microphone.
3. **Model comparison** — benchmark Random Forest against XGBoost, SVR (RBF kernel), and a small MLP or CNN on the same feature set.
4. **Transfer learning / fine-tuning** — adapt the model to a new recording environment with a small number of labelled examples from that environment.
5. **Confidence estimation** — expose prediction uncertainty (e.g. variance across RF trees) in the GUI so the user knows when to trust the output.
6. **End-to-end deep learning** — learn features directly from the raw spectrogram (e.g. with a CNN or pre-trained audio encoder like PANNs) instead of hand-crafted features, potentially learning more domain-invariant representations.

---

## Dependencies

See [`code/requirements.txt`](code/requirements.txt).

Main libraries: `librosa 0.10`, `scikit-learn 1.4`, `noisereduce 3.0`, `ttkbootstrap 1.10`, `matplotlib 3.9`.

| Library | License |
|---|---|
| NumPy, SciPy, Matplotlib, Seaborn, Pandas, Scikit-learn, Joblib | BSD 3-Clause |
| Noisereduce, TTKBootstrap | MIT |
| Librosa | ISC |
| Pillow | HPND |
| os, glob, threading, time, tkinter | Python Software Foundation License 2 (PSFL 2.0) |
