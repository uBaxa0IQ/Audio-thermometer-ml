"""One row per recording. Only training indices can select augmented rows."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from config import FEATURE_NAMES, N_SPLITS, RANDOM_STATE, SAMPLE_RATE, TEST_SIZE
from feature_extraction import extract_features


def inventory(folder: Path) -> pd.DataFrame:
    rows = []
    seen = {}
    for path in sorted(folder.glob("*.wav"), key=lambda p: p.name):
        temperature = float(path.stem.split("_")[0])
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if not np.isfinite(temperature) or not np.isfinite(audio).all() or not audio.size:
            raise ValueError(f"Invalid target or audio: {path.name}")
        fingerprint = sha256(audio.mean(axis=1).tobytes()).hexdigest()
        if fingerprint in seen:
            raise ValueError(f"Duplicate audio: {path.name} and {seen[fingerprint]}")
        seen[fingerprint] = path.name
        rows.append((path.name, temperature, rate, fingerprint))
    if not rows:
        raise ValueError(f"No WAV files in {folder}")
    return pd.DataFrame(rows, columns=["file", "target", "rate", "audio_sha256"])


def split_manifest(data: pd.DataFrame) -> pd.DataFrame:
    # Native rate is a proxy for recording setup in this collection, never a feature.
    bins = pd.Series(np.digitize(data.target, [30, 60]), index=data.index)
    strata = data.rate.astype(str) + "_" + bins.astype(str)
    train, _ = train_test_split(
        np.arange(len(data)), test_size=TEST_SIZE, stratify=strata, random_state=RANDOM_STATE
    )
    if strata.iloc[train].value_counts().min() < N_SPLITS:
        raise ValueError("Too few recordings per sample-rate/temperature stratum for 5 folds")
    fold = np.full(len(data), -1)
    cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for i, (_, valid) in enumerate(cv.split(train, strata.iloc[train])):
        fold[train[valid]] = i
    return data.assign(split=np.where(fold == -1, "test", "train"), fold=fold)


def load_wave(path):
    wave, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if len(wave) < 4096 or not np.isfinite(wave).all() or not np.any(wave):
        raise ValueError(f"Invalid, silent or too short audio: {path}")
    return wave


def preprocess(wave, mode):
    if mode == "raw":
        return wave
    if mode == "gaussian":
        return gaussian_filter1d(wave, sigma=1.0)
    raise ValueError(f"Unknown preprocessing: {mode}")


def features(wave):
    return extract_features(wave, SAMPLE_RATE, strict=True)


def variants(path, modes, augment):
    wave = load_wave(path)
    result = {}
    for mode in modes:
        processed = preprocess(wave, mode)
        result[mode] = features(processed)
        if augment:
            result[mode + "_shift"] = features(np.roll(processed, round(0.07 * SAMPLE_RATE)))
    return result


@dataclass
class Recordings:
    x: dict[str, pd.DataFrame]
    y: np.ndarray
    fold: np.ndarray

    def training(self, indices, mode, shift):
        x, y = self.x[mode].iloc[indices], self.y[indices]
        if shift:
            x = pd.concat([x, self.x[mode + "_shift"].iloc[indices]], ignore_index=True)
            y = np.tile(y, 2)
        return x, y


def encode(folder, rows, jobs, modes=("raw", "gaussian"), augment=False):
    if augment and (rows.fold < 0).any():
        raise ValueError("Holdout must not be augmented")
    paths = [folder / name for name in rows.file]
    with threadpool_limits(limits=1):
        # Warm up librosa's lazy imports and compiled kernels before starting workers.
        first = variants(paths[0], modes, augment)
        rest = Parallel(n_jobs=jobs, prefer="threads", verbose=5)(
            delayed(variants)(p, modes, augment) for p in paths[1:])
    x = {key: pd.DataFrame([r[key] for r in [first, *rest]], columns=FEATURE_NAMES)
         for key in first}
    return Recordings(x, rows.target.to_numpy(), rows.fold.to_numpy())
