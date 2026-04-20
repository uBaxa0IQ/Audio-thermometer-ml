import os
import numpy as np
import librosa
import noisereduce as nr
from scipy.ndimage import gaussian_filter1d, median_filter

from config import N_MFCC
from audio_utils import (
    change_speed, add_noise, time_shift, pitch_shift,
    dynamic_range_compression, add_reverb, apply_lowpass_filter, amplitude_scaling,
)
from feature_extraction import extract_features


def extract_temperature_from_filename(file_name: str) -> float | None:
    try:
        return float(file_name.split("_")[0])
    except (IndexError, ValueError):
        print(f"Warning: could not extract temperature from '{file_name}'. Skipping.")
        return None


def load_audio(file_path: str) -> tuple:
    try:
        y, sr = librosa.load(file_path, sr=None)
        duration = librosa.get_duration(y=y, sr=sr)
        if len(y) == 0:
            print(f"Warning: empty audio in '{file_path}'. Skipping.")
            return None, None, duration
        return y.astype(np.float32), sr, duration
    except Exception as e:
        print(f"Error loading '{file_path}': {e}. Skipping.")
        return None, None, None


def apply_noise_reduction(y: np.ndarray, sr: int, noise_config: dict | None, file_name: str) -> np.ndarray:
    if noise_config is None:
        return y
    method = noise_config.get("method")
    try:
        if method == "noisereduce":
            params = {k: v for k, v in noise_config.items() if k != "method"}
            return nr.reduce_noise(y=y, sr=sr, **params)
        if method == "gaussian":
            return gaussian_filter1d(y, sigma=noise_config.get("sigma", 2))
        if method == "median":
            return median_filter(y, size=noise_config.get("size", 3))
        print(f"Unknown noise reduction method '{method}'. Using original audio.")
    except Exception as e:
        print(f"Error applying {method} to '{file_name}': {e}. Using original.")
    return y


_AUGMENTATION_MAP = {
    "speed": [
        ("speed_fast", lambda y, sr: change_speed(y, speed_factor=1.2)),
        ("speed_slow", lambda y, sr: change_speed(y, speed_factor=0.8)),
    ],
    "noise":    [("noise",     lambda y, sr: add_noise(y))],
    "shift":    [("shift",     lambda y, sr: time_shift(y, sr))],
    "pitch":    [
        ("pitch_up",   lambda y, sr: pitch_shift(y, sr, n_steps=2)),
        ("pitch_down", lambda y, sr: pitch_shift(y, sr, n_steps=-2)),
    ],
    "compress": [("compress",  lambda y, sr: dynamic_range_compression(y))],
    "reverb":   [("reverb",    lambda y, sr: add_reverb(y, sr))],
    "lowpass":  [("lowpass",   lambda y, sr: apply_lowpass_filter(y, sr))],
    "amplitude":[("amplitude", lambda y, sr: amplitude_scaling(y))],
}


def _apply_augmentation(
    y_processed: np.ndarray, sr: int,
    augmentation_strategy, file_name: str, temp: float | None,
    X_list: list, y_list: list, augmented_audios: list,
) -> None:
    strategies = augmentation_strategy if isinstance(augmentation_strategy, list) else [augmentation_strategy]
    augmentations = []
    for strategy in strategies:
        augmentations.extend(_AUGMENTATION_MAP.get(strategy, []))

    for aug_name, aug_func in augmentations:
        try:
            y_aug = aug_func(y_processed, sr)
            X_list.append(extract_features(y_aug, sr, n_mfcc=N_MFCC))
            if temp is not None:
                y_list.append(temp)
            augmented_audios.append({
                "original": y_processed, "augmented": y_aug,
                "sr": sr, "file_name": file_name, "augmentation": aug_name,
            })
        except Exception as e:
            print(f"Error during augmentation '{aug_name}' for '{file_name}': {e}")


def _process_file(
    file_path: str, noise_config, augmentation_strategy, is_train: bool, extract_temperature: bool,
    X_list: list, y_list: list, durations: list, augmented_audios: list,
) -> None:
    file_name = os.path.basename(file_path)
    temp = None
    if extract_temperature:
        temp = extract_temperature_from_filename(file_name)
        if temp is None:
            return

    y, sr, duration = load_audio(file_path)
    if y is None:
        return

    y_processed = apply_noise_reduction(y, sr, noise_config, file_name)
    X_list.append(extract_features(y_processed, sr, n_mfcc=N_MFCC))
    durations.append(duration)
    if extract_temperature:
        y_list.append(temp)

    augmented_audios.append({"original": y, "processed": y_processed, "sr": sr, "file_name": file_name})

    if is_train and augmentation_strategy:
        _apply_augmentation(y_processed, sr, augmentation_strategy, file_name, temp, X_list, y_list, augmented_audios)


def process_files(
    files: list,
    noise_config=None,
    augmentation_strategy=None,
    is_train: bool = False,
    extract_temperature: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    X_list, y_list, durations, augmented_audios = [], [], [], []
    print(f"Processing {len(files)} files | train={is_train} | noise={noise_config} | aug={augmentation_strategy}")
    for file_path in files:
        _process_file(file_path, noise_config, augmentation_strategy, is_train,
                      extract_temperature, X_list, y_list, durations, augmented_audios)
    return np.array(X_list), np.array(y_list), np.array(durations), augmented_audios
