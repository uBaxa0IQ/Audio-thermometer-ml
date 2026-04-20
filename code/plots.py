import os
import glob

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import librosa
import librosa.display
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import FEATURE_NAMES, DATA_PATH, RANDOM_STATE, N_JOBS


def _min_max_normalize(X: np.ndarray) -> np.ndarray:
    X = np.array(X)
    X_min, X_max = np.min(X, axis=0), np.max(X, axis=0)
    denom = np.where(X_max - X_min == 0, 1, X_max - X_min)
    return (X - X_min) / denom


def plot_temperature_distribution(y_train: np.ndarray, y_test: np.ndarray, output_dir: str) -> None:
    plt.figure(figsize=(10, 6))
    sns.histplot(y_train, kde=True, bins=30, color="skyblue", label=f"Train (N={len(y_train)})")
    sns.histplot(y_test, kde=True, bins=30, color="lightcoral", label=f"Test (N={len(y_test)})")
    plt.title("Temperature Distribution")
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(axis="y", alpha=0.5)
    plt.savefig(os.path.join(output_dir, "1_temperature_distribution.png"))
    plt.close()


def plot_accuracy_vs_temperature(y_test: np.ndarray, y_pred: np.ndarray, final_metrics: dict, output_dir: str) -> None:
    plt.figure(figsize=(12, 7))
    n_bins = 10
    if len(y_test) <= 1:
        plt.close()
        return

    min_temp, max_temp = min(y_test), max(y_test)
    if min_temp == max_temp:
        temp_bins = np.array([min_temp - 0.5, max_temp + 0.5])
        n_bins = 1
    else:
        temp_bins = np.linspace(min_temp, max_temp, n_bins + 1)

    bin_centers = (temp_bins[:-1] + temp_bins[1:]) / 2
    bin_indices = np.digitize(y_test, temp_bins[1:-1])
    mae_by_temp = [
        mean_absolute_error(y_test[bin_indices == i], y_pred[bin_indices == i])
        if np.sum(bin_indices == i) > 0 else np.nan
        for i in range(n_bins)
    ]

    ax1 = plt.gca()
    sns.histplot(y_test, bins=temp_bins, kde=False, color="skyblue", alpha=0.6, ax=ax1, label="Test temperature distribution")
    ax1.set_xlabel("Temperature (°C)")
    ax1.set_ylabel("Count (test samples)", color="skyblue")
    ax1.tick_params(axis="y", labelcolor="skyblue")

    ax2 = ax1.twinx()
    ax2.plot(bin_centers, mae_by_temp, "r-o", linewidth=2, markersize=8, label="MAE per bin")
    ax2.set_ylabel("MAE (°C)", color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.6)

    plt.title(f"Test Performance by Temperature (Overall MAE: {final_metrics['MAE']:.2f}°C)")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc="upper right")
    plt.savefig(os.path.join(output_dir, "2_accuracy_vs_temperature.png"))
    plt.close()


def plot_feature_importance(final_model, output_dir: str) -> None:
    rf = final_model.named_steps.get("rf")
    if not (rf and hasattr(rf, "feature_importances_")):
        return
    importances = rf.feature_importances_
    if len(FEATURE_NAMES) != len(importances):
        return

    n = min(len(FEATURE_NAMES), 30)
    indices = np.argsort(importances)[::-1]
    plt.figure(figsize=(12, max(7, n * 0.3)))
    plt.barh(range(n), importances[indices][:n][::-1], align="center")
    plt.yticks(range(n), np.array(FEATURE_NAMES)[indices][:n][::-1])
    plt.title(f"Top {n} Feature Importances (Final Model)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "3_feature_importance.png"))
    plt.close()


def plot_correlation_matrix(final_model, X_train_final: np.ndarray, output_dir: str) -> None:
    if X_train_final.shape[1] != len(FEATURE_NAMES):
        return
    X_norm = _min_max_normalize(X_train_final)
    corr = pd.DataFrame(X_norm, columns=FEATURE_NAMES).corr()
    plt.figure(figsize=(16, 14))
    sns.heatmap(corr, cmap="coolwarm", annot=False, linewidths=0.5, square=False)
    plt.title("Feature Correlation Matrix (Min-Max Normalized)")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "4_correlation_matrix.png"))
    plt.close()


def plot_learning_curves(
    final_model, X_train_final: np.ndarray, y_train_final: np.ndarray,
    output_dir: str, best_noise_config=None, final_augmentation_strategy=None,
) -> None:
    from data_processing import process_files

    rf = final_model.named_steps["rf"]
    rf_params = {
        "n_estimators": rf.n_estimators,
        "max_depth": rf.max_depth,
        "min_samples_split": rf.min_samples_split,
        "min_samples_leaf": rf.min_samples_leaf,
        "max_features": rf.max_features,
        "bootstrap": rf.bootstrap,
        "max_samples": rf.max_samples if rf.bootstrap else None,
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
    }

    all_files = [f for f in glob.glob(DATA_PATH) if f.lower().endswith(".wav")]
    if not all_files:
        print("No wav files found for learning curves.")
        return

    train_scores, test_scores, train_sizes = [], [], []
    for train_ratio in np.linspace(0.1, 0.9, 8):
        train_files, test_files = train_test_split(
            all_files, train_size=train_ratio, test_size=1.0 - train_ratio, random_state=RANDOM_STATE
        )
        X_tr, y_tr, _, _ = process_files(train_files, noise_config=best_noise_config,
                                          augmentation_strategy=final_augmentation_strategy, is_train=True)
        X_te, y_te, _, _ = process_files(test_files, noise_config=best_noise_config, is_train=False)
        if X_tr.shape[0] == 0 or X_te.shape[0] == 0:
            continue

        model = Pipeline([("rf", RandomForestRegressor(**rf_params))])
        model.fit(X_tr, y_tr)
        train_scores.append(mean_absolute_error(y_tr, model.predict(X_tr)))
        test_scores.append(mean_absolute_error(y_te, model.predict(X_te)))
        train_sizes.append(X_tr.shape[0])

    if not train_sizes:
        print("No data collected for learning curves.")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_scores, "o-", color="r", label="Train MAE")
    plt.plot(train_sizes, test_scores, "o-", color="g", label="Test MAE")
    plt.title("Learning Curves (MAE)")
    plt.xlabel("Number of Training Samples")
    plt.ylabel("Mean Absolute Error (°C)")
    plt.legend(loc="best")
    plt.grid(True)
    plt.ylim(bottom=0)
    plt.savefig(os.path.join(output_dir, "5_learning_curves.png"))
    plt.close()


def plot_residuals(y_test: np.ndarray, y_pred: np.ndarray, output_dir: str) -> None:
    residuals = y_test - y_pred
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, alpha=0.5, edgecolors="k", s=40)
    plt.hlines(0, min(y_pred), max(y_pred), colors="r", linestyles="dashed", lw=2)
    plt.xlabel("Predicted Temperature (°C)")
    plt.ylabel("Residuals (Actual − Predicted) (°C)")
    plt.title("Residuals Plot (Test Set)")
    plt.grid(True, alpha=0.5)
    plt.savefig(os.path.join(output_dir, "6_residuals_plot.png"))
    plt.close()


def plot_actual_vs_predicted(y_test: np.ndarray, y_pred: np.ndarray, final_metrics: dict, output_dir: str) -> None:
    sort_idx = np.argsort(y_test)
    plt.figure(figsize=(12, 6))
    plt.plot(y_test[sort_idx], "bo-", markersize=4, linewidth=1, label="Actual Temperature")
    plt.plot(y_pred[sort_idx], "ro-", markersize=4, linewidth=1, alpha=0.7, label="Predicted Temperature")
    metrics_text = f"MAE: {final_metrics['MAE']:.2f}\nR²: {final_metrics['R²']:.2f}"
    plt.text(0.05, 0.95, metrics_text, transform=plt.gca().transAxes, fontsize=11,
             verticalalignment="top", bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.8))
    plt.title("Actual vs. Predicted Temperature (Test Set, sorted by actual)")
    plt.xlabel("Sample Index (sorted by actual temperature)")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(True, alpha=0.6)
    plt.savefig(os.path.join(output_dir, "7_actual_vs_predicted.png"))
    plt.close()


def plot_noise_reduction_effect(y, y_processed_dict: dict, sr: int, output_dir: str, file_name: str, noise_configs) -> None:
    n_plots = len(noise_configs) + 1
    plt.figure(figsize=(12, n_plots * 4))

    plt.subplot(n_plots, 1, 1)
    librosa.display.specshow(
        librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max),
        sr=sr, x_axis="time", y_axis="hz"
    )
    plt.colorbar(format="%+2.0f dB")
    plt.title(f"Original Spectrogram ({file_name})")

    for i, (config_name, y_processed) in enumerate(y_processed_dict.items(), 1):
        plt.subplot(n_plots, 1, i + 1)
        librosa.display.specshow(
            librosa.amplitude_to_db(np.abs(librosa.stft(y_processed)), ref=np.max),
            sr=sr, x_axis="time", y_axis="hz"
        )
        plt.colorbar(format="%+2.0f dB")
        plt.title(f"After {config_name} ({file_name})")

    plt.tight_layout(h_pad=4.0)
    plt.savefig(os.path.join(output_dir, f"12_noise_reduction_spectrogram_{file_name}.png"), bbox_inches="tight")
    plt.close()


def plot_augmentation_mae(augmentation_results: list, output_dir: str, best_noise_config_name: str) -> None:
    no_aug = next(r for r in augmentation_results if r["strategy_name"] == "No_Aug")
    no_aug_mae = no_aug["metrics"]["MAE"]
    others = [r for r in augmentation_results if r["strategy_name"] != "No_Aug"]
    names = [r["strategy_name"] for r in others]
    maes = [r["metrics"]["MAE"] for r in others]
    colors = ["orange" if m < no_aug_mae else "lightgreen" for m in maes]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, maes, color=colors)
    plt.axhline(y=no_aug_mae, color="red", linestyle="--", label=f"No-augmentation MAE: {no_aug_mae:.2f}")
    plt.xlabel("Augmentation Strategy")
    plt.ylabel("Mean Absolute Error (MAE)")
    plt.title(f"MAE by Augmentation Strategy (with {best_noise_config_name})")
    plt.xticks(rotation=45, ha="right")
    for bar in bars:
        yval = bar.get_height()
        txt = f"{yval:.2f}" if np.isfinite(yval) else "N/A"
        plt.text(bar.get_x() + bar.get_width() / 2, max(yval, 0) + 0.05, txt, ha="center", va="bottom")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "augmentation_mae.png"))
    plt.close()


def plot_mae_vs_n_estimators(final_hyperparam_results: pd.DataFrame, output_dir: str) -> None:
    df = final_hyperparam_results
    group_cols = ["rf__max_depth", "rf__min_samples_split", "rf__min_samples_leaf",
                  "rf__max_features", "rf__bootstrap", "rf__max_samples"]
    plt.figure(figsize=(12, 8))
    for _, combo in df[group_cols].drop_duplicates().iterrows():
        mask = (df[group_cols] == combo).all(axis=1)
        subset = df[mask][["rf__n_estimators", "mean_train_score"]].sort_values("rf__n_estimators")
        plt.plot(subset["rf__n_estimators"], subset["mean_train_score"], alpha=0.3, linewidth=1)

    best = df.loc[df["mean_test_score"].idxmin()]
    best_mask = (df[group_cols] == best[group_cols]).all(axis=1)
    best_subset = df[best_mask][["rf__n_estimators", "mean_train_score"]].sort_values("rf__n_estimators")
    plt.plot(best_subset["rf__n_estimators"], best_subset["mean_train_score"], "r-", linewidth=2, label="Best model params")
    plt.xlabel("Number of Trees (n_estimators)")
    plt.ylabel("Train MAE (°C)")
    plt.title("Train MAE vs. n_estimators across Hyperparameter Combinations")
    plt.grid(True, alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "8_train_mae_vs_n_estimators.png"), dpi=300)
    plt.close()


def plot_mae_vs_max_depth(final_hyperparam_results: pd.DataFrame, output_dir: str) -> None:
    df = final_hyperparam_results.copy()
    df["rf__max_depth"] = df["rf__max_depth"].replace("None", np.nan)
    group_cols = ["rf__n_estimators", "rf__min_samples_split", "rf__min_samples_leaf",
                  "rf__max_features", "rf__bootstrap", "rf__max_samples"]
    plt.figure(figsize=(12, 8))
    for _, combo in df[group_cols].drop_duplicates().iterrows():
        mask = (df[group_cols] == combo).all(axis=1)
        subset = df[mask][["rf__max_depth", "mean_train_score"]].sort_values("rf__max_depth")
        plt.plot(subset["rf__max_depth"], subset["mean_train_score"], alpha=0.3, linewidth=1)

    best = df.loc[df["mean_test_score"].idxmin()]
    best_mask = (df[group_cols] == best[group_cols]).all(axis=1)
    best_subset = df[best_mask][["rf__max_depth", "mean_train_score"]].sort_values("rf__max_depth")
    plt.plot(best_subset["rf__max_depth"], best_subset["mean_train_score"], "r-", linewidth=2, label="Best model params")
    plt.xlabel("Max Depth (max_depth)")
    plt.ylabel("Train MAE (°C)")
    plt.title("Train MAE vs. max_depth across Hyperparameter Combinations")
    plt.grid(True, alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "9_train_mae_vs_max_depth.png"), dpi=300)
    plt.close()


def plot_augmentation_effect(y, y_augmented_dict: dict, sr: int, output_dir: str, file_name: str) -> None:
    n = len(y_augmented_dict) + 1
    plt.figure(figsize=(12, n * 3))
    plt.subplot(n, 1, 1)
    librosa.display.specshow(
        librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max),
        sr=sr, x_axis="time", y_axis="hz"
    )
    plt.colorbar(format="%+2.0f dB")
    plt.title(f"Original Spectrogram ({file_name})")

    for i, (aug_name, y_aug) in enumerate(y_augmented_dict.items(), 1):
        plt.subplot(n, 1, i + 1)
        librosa.display.specshow(
            librosa.amplitude_to_db(np.abs(librosa.stft(y_aug)), ref=np.max),
            sr=sr, x_axis="time", y_axis="hz"
        )
        plt.colorbar(format="%+2.0f dB")
        plt.title(f"After {aug_name} ({file_name})")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"14_augmentation_spectrogram_{file_name}.png"))
    plt.close()


def plot_noise_reduction_mae(noise_results: list, output_dir: str) -> None:
    no_nr = next(r for r in noise_results if r["config_name"] == "No_NR")
    no_nr_mae = no_nr["metrics"]["MAE"]
    others = [r for r in noise_results if r["config_name"] != "No_NR"]
    names = [r["config_name"] for r in others]
    maes = [r["metrics"]["MAE"] for r in others]
    colors = ["skyblue"] * len(names)
    if maes:
        colors[int(np.argmin(maes))] = "orange"

    plt.figure(figsize=(12, 6))
    bars = plt.bar(names, maes, color=colors)
    plt.axhline(y=no_nr_mae, color="red", linestyle="--", label=f"No noise reduction MAE: {no_nr_mae:.2f}")
    plt.xlabel("Noise Reduction Config")
    plt.ylabel("Mean Absolute Error (MAE)")
    plt.title("MAE by Noise Reduction Configuration")
    plt.xticks(rotation=45, ha="right")
    for bar in bars:
        yval = bar.get_height()
        txt = f"{yval:.2f}" if np.isfinite(yval) else "N/A"
        plt.text(bar.get_x() + bar.get_width() / 2, max(yval, 0) + 0.05, txt, ha="center", va="bottom")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "noise_reduction_mae.png"))
    plt.close()
