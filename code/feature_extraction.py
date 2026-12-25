import numpy as np
import librosa

from config import N_MFCC


def extract_features(y: np.ndarray, sr: int, n_mfcc: int = N_MFCC, *, strict=False) -> np.ndarray:
    try:
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        delta_mfcc = np.mean(librosa.feature.delta(mfcc), axis=1)

        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        spectral_contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6), axis=1)
        spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=y))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        rms = np.mean(librosa.feature.rms(y=y))

        features = np.hstack([
            mfcc_mean, mfcc_std, delta_mfcc,
            spectral_centroid, spectral_bandwidth, spectral_rolloff, spectral_flatness,
            spectral_contrast, zcr, rms,
        ])

        if not np.all(np.isfinite(features)):
            if strict:
                raise ValueError("Non-finite features")
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        expected = n_mfcc * 3 + 4 + len(spectral_contrast) + 2
        if len(features) != expected:
            if strict:
                raise ValueError("Unexpected feature count")
            if len(features) < expected:
                features = np.pad(features, (0, expected - len(features)))
            else:
                features = features[:expected]

        return features

    except Exception as e:
        if strict:
            raise
        print(f"Error during feature extraction: {e}. Returning zeros.")
        return np.zeros(n_mfcc * 3 + 4 + 7 + 2)
