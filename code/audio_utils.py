import numpy as np
import librosa
from scipy.signal import butter, sosfilt, lfilter


def change_speed(y: np.ndarray, speed_factor: float) -> np.ndarray:
    if speed_factor <= 0:
        speed_factor = 1.0
    return librosa.effects.time_stretch(y, rate=speed_factor)


def add_noise(y: np.ndarray, noise_factor: float = 0.0005) -> np.ndarray:
    return y + noise_factor * np.random.randn(len(y))


def time_shift(y: np.ndarray, sr: int, shift_max_sec: float = 0.1) -> np.ndarray:
    shift = int(np.random.uniform(-shift_max_sec, shift_max_sec) * sr)
    return np.roll(y, shift)


def pitch_shift(y: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    try:
        return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)
    except Exception as e:
        print(f"Error in pitch_shift: {e}. Returning original.")
        return y


def dynamic_range_compression(y: np.ndarray, threshold: float = -20.0, ratio: float = 4.0) -> np.ndarray:
    try:
        db = 20 * np.log10(np.abs(y) + 1e-10)
        gain = np.minimum(0, (db - threshold) * (1 / ratio - 1))
        y_compressed = y * 10 ** (gain / 20)
        peak = np.max(np.abs(y_compressed))
        return y_compressed / peak if peak > 0 else y_compressed
    except Exception as e:
        print(f"Error in dynamic_range_compression: {e}. Returning original.")
        return y


def add_reverb(y: np.ndarray, sr: int, decay: float = 0.5, delay_ms: float = 50) -> np.ndarray:
    delay_samples = int(sr * delay_ms / 1000)
    impulse = np.zeros(delay_samples + 1)
    impulse[0] = 1
    impulse[delay_samples] = decay
    return lfilter(impulse, 1, y)


def apply_lowpass_filter(y: np.ndarray, sr: int, cutoff: float = 4000) -> np.ndarray:
    sos = butter(10, cutoff, "low", fs=sr, output="sos")
    return sosfilt(sos, y)


def amplitude_scaling(y: np.ndarray, scale_range: tuple = (0.5, 1.5)) -> np.ndarray:
    return y * np.random.uniform(scale_range[0], scale_range[1])
