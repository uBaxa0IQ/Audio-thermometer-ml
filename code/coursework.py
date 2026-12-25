"""Extended coursework experiments. For the Optuna comparison run main.py."""
import os
import glob
import itertools
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
import noisereduce as nr
from scipy.ndimage import gaussian_filter1d, median_filter

from config import DATA_PATH, TEST_SIZE, RANDOM_STATE, OUTPUT_DIR
from data_processing import process_files
from model_utils import train_and_evaluate
from plots import (
    plot_temperature_distribution,
    plot_accuracy_vs_temperature,
    plot_feature_importance,
    plot_correlation_matrix,
    plot_learning_curves,
    plot_residuals,
    plot_actual_vs_predicted,
    plot_mae_vs_n_estimators,
    plot_mae_vs_max_depth,
    plot_noise_reduction_mae,
    plot_noise_reduction_effect,
    plot_augmentation_mae,
    plot_augmentation_effect,
)


def create_output_directory() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Results will be saved in: {OUTPUT_DIR}")


def load_and_split_data() -> tuple[list, list]:
    all_files = [f for f in glob.glob(DATA_PATH) if f.lower().endswith(".wav")]
    if len(all_files) < 5:
        raise ValueError(f"Too few wav files found ({len(all_files)}). Check DATA_PATH in config.py.")
    return train_test_split(sorted(all_files), test_size=TEST_SIZE, random_state=RANDOM_STATE)


def generate_noise_configs() -> list:
    nr_grid = {
        "n_fft": [1024, 2048],
        "hop_length": [512],
        "win_length": [1024],
        "prop_decrease": [0.3, 0.5, 0.7],
        "n_std_thresh_stationary": [1.5],
        "stationary": [True, False],
    }
    combinations = [dict(zip(nr_grid, vals)) for vals in itertools.product(*nr_grid.values())]
    for cfg in combinations:
        cfg["method"] = "noisereduce"
    gaussian = [{"method": "gaussian", "sigma": s} for s in [1, 2, 3]]
    median = [{"method": "median", "size": s} for s in [3, 5, 7]]
    return [None] + combinations + gaussian + median


def evaluate_noise_configs(train_files: list, test_files: list, configs: list) -> list:
    results = []
    for i, config in enumerate(configs):
        name = "No_NR" if config is None else f"{config.get('method')}_Config_{i + 1}"
        print(f"\nTesting noise config {i + 1}/{len(configs)}: {name}")
        X_train, y_train, _, audio_rows = process_files(train_files, noise_config=config, is_train=False)
        X_test, y_test, *_ = process_files(test_files, noise_config=config, is_train=False)
        if X_train.shape[0] == 0 or X_test.shape[0] == 0:
            metrics = {"MSE": np.inf, "MAE": np.inf, "R²": -np.inf}
        else:
            _, _, metrics, _, _ = train_and_evaluate(X_train, y_train, X_test, y_test, model_name=name, audio_rows=audio_rows)
        results.append({"config_name": name, "config": config, "metrics": metrics})
    return results


def save_best_noise_config(results: list) -> tuple:
    best = min(results, key=lambda x: x["metrics"]["MAE"])
    path = os.path.join(OUTPUT_DIR, "best_noise_config.joblib")
    try:
        joblib.dump(best["config"], path)
        print(f"Best noise config saved to: {path}")
    except Exception as e:
        raise RuntimeError(f"Error saving best noise config: {e}")
    return best["config"], best["config_name"]


def plot_noise_effect(test_file: str, configs: list) -> None:
    _, _, _, audios = process_files([test_file], noise_config=None, is_train=False)
    y, sr, file_name = audios[0]["original"], audios[0]["sr"], audios[0]["file_name"]
    processed = {}
    for cfg in configs:
        if cfg is None:
            continue
        name = f"{cfg.get('method')}_Config"
        if cfg["method"] == "noisereduce":
            y_p = nr.reduce_noise(y=y, sr=sr, **{k: v for k, v in cfg.items() if k != "method"})
        elif cfg["method"] == "gaussian":
            y_p = gaussian_filter1d(y, sigma=cfg["sigma"])
        elif cfg["method"] == "median":
            y_p = median_filter(y, size=cfg["size"])
        else:
            continue
        processed[name] = y_p
    plot_noise_reduction_effect(y, processed, sr, OUTPUT_DIR, file_name, configs)


def evaluate_augmentations(train_files: list, test_files: list, noise_config, noise_name: str) -> list:
    strategies = [None, "speed", "noise", "shift", "pitch", "compress", "reverb", "lowpass", "amplitude"]
    results = []
    for i, strategy in enumerate(strategies):
        name = f"Aug_{strategy}" if strategy else "No_Aug"
        print(f"\nTesting augmentation {i + 1}/{len(strategies)}: {strategy}")
        X_train, y_train, _, audio_rows = process_files(train_files, noise_config=noise_config,
                                              augmentation_strategy=strategy, is_train=True)
        X_test, y_test, *_ = process_files(test_files, noise_config=noise_config, is_train=False)
        if X_train.shape[0] == 0 or X_test.shape[0] == 0:
            metrics = {"MSE": np.inf, "MAE": np.inf, "R²": -np.inf}
        else:
            _, _, metrics, _, _ = train_and_evaluate(
                X_train, y_train, X_test, y_test, model_name=f"{noise_name}_{name}", audio_rows=audio_rows
            )
        results.append({"strategy_name": name, "strategy": strategy, "metrics": metrics})
    return results


def select_final_augmentation(results: list) -> list | None:
    no_aug = next(r for r in results if r["strategy_name"] == "No_Aug")
    selected = [r["strategy"] for r in results if r["strategy"] and r["metrics"]["MAE"] < no_aug["metrics"]["MAE"]]
    return selected if selected else None


def plot_augmentation_effects(test_file: str, noise_config) -> None:
    all_strategies = ["speed", "noise", "shift", "pitch", "compress", "reverb", "lowpass", "amplitude"]
    _, _, _, audios = process_files(
        [test_file], noise_config=noise_config, augmentation_strategy=all_strategies, is_train=True
    )
    y_dict = {}
    for audio in audios:
        for base in all_strategies:
            if base in audio.get("augmentation", "") and base not in y_dict:
                y_dict[base] = audio["augmented"]
    plot_augmentation_effect(audios[0]["processed"], y_dict, audios[0]["sr"], OUTPUT_DIR, audios[0]["file_name"])


def train_final_model(train_files: list, test_files: list, noise_config, aug_strategy) -> tuple:
    X_train, y_train, _, audio_rows = process_files(train_files, noise_config=noise_config,
                                          augmentation_strategy=aug_strategy, is_train=True)
    X_test, y_test, *_ = process_files(test_files, noise_config=noise_config, is_train=False)
    model, y_pred, metrics, hyperparams, y_pred_all = train_and_evaluate(
        X_train, y_train, X_test, y_test, model_name="Final_Model", audio_rows=audio_rows, output_dir=OUTPUT_DIR
    )
    if model:
        path = os.path.join(OUTPUT_DIR, "final_temperature_model.joblib")
        joblib.dump(model, path)
        print(f"Final model saved to: {path}")
    return model, X_train, y_train, X_test, y_test, y_pred, metrics, hyperparams


def generate_final_plots(model, X_train, y_train, y_test, y_pred, metrics, hyperparams, noise_config, aug_strategy, train_files) -> None:
    plot_temperature_distribution(y_train, y_test, OUTPUT_DIR)
    plot_accuracy_vs_temperature(y_test, y_pred, metrics, OUTPUT_DIR)
    plot_feature_importance(model, OUTPUT_DIR)
    plot_correlation_matrix(model, X_train, OUTPUT_DIR)
    plot_learning_curves(model, X_train, y_train, OUTPUT_DIR, train_files, noise_config, aug_strategy)
    plot_residuals(y_test, y_pred, OUTPUT_DIR)
    plot_actual_vs_predicted(y_test, y_pred, metrics, OUTPUT_DIR)
    plot_mae_vs_n_estimators(hyperparams, OUTPUT_DIR)
    plot_mae_vs_max_depth(hyperparams, OUTPUT_DIR)


def main() -> None:
    np.random.seed(RANDOM_STATE)
    create_output_directory()
    train_files, test_files = load_and_split_data()

    fit_files, validation_files = train_test_split(
        train_files, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    all_noise_configs = generate_noise_configs()
    noise_results = evaluate_noise_configs(fit_files, validation_files, all_noise_configs)
    plot_noise_reduction_mae(noise_results, OUTPUT_DIR)
    best_noise_config, best_noise_name = save_best_noise_config(noise_results)
    plot_noise_effect(validation_files[0], all_noise_configs)

    aug_results = evaluate_augmentations(fit_files, validation_files, best_noise_config, best_noise_name)
    plot_augmentation_mae(aug_results, OUTPUT_DIR, best_noise_name)
    final_aug = select_final_augmentation(aug_results)
    aug_name = f"Combined_{'_'.join(final_aug)}" if final_aug else "No_Aug"
    print(f"\nSelected augmentation strategy: {aug_name}")
    plot_augmentation_effects(validation_files[0], best_noise_config)

    model, X_train, y_train, X_test, y_test, y_pred, metrics, hyperparams = train_final_model(
        train_files, test_files, best_noise_config, final_aug
    )
    generate_final_plots(model, X_train, y_train, y_test, y_pred, metrics, hyperparams, best_noise_config, final_aug, train_files)
    print("\n--- Pipeline complete ---")


if __name__ == "__main__":
    main()
