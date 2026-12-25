import sys
import tempfile
import unittest
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from benchmark_data import Recordings, encode, features, inventory, split_manifest
from config import FEATURE_NAMES, SAMPLE_RATE
from inference import load_run, predict_file
from main import run
from reporting import paired_difference
from model_utils import recording_folds
from tuning import MODELS, refit, tune


class ProtocolTest(unittest.TestCase):
    def test_strata_and_reproducibility(self):
        rows = pd.DataFrame(dict(rate=np.repeat([44100, 48000], 225),
                                 target=np.tile([10, 40, 70], 150)))
        manifest = split_manifest(rows)
        pd.testing.assert_frame_equal(manifest, split_manifest(rows))
        self.assertEqual(manifest.fold.value_counts().sort_index().tolist(), [90] + [72]*5)
        for fold, data in manifest.groupby("fold"):
            self.assertEqual(set(data.rate), {44100, 48000})
            self.assertEqual(set(data.target), {10, 40, 70})
            self.assertEqual(set(data.split), {"test" if fold == -1 else "train"})

    def test_duplicate_pcm_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("20_a.wav", "20_b.wav"):
                sf.write(Path(tmp) / name, np.ones(512) / 2, SAMPLE_RATE)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                inventory(Path(tmp))

    def test_shift_only_on_fit_indices(self):
        raw = pd.DataFrame({"id": range(6)})
        x = {"raw": raw, "raw_shift": raw + 10}
        data = Recordings(x, np.arange(6), np.arange(6) % 2)
        fit = np.flatnonzero(data.fold == 1)
        matrix, labels = data.training(fit, "raw", True)
        self.assertEqual(matrix.id.tolist(), [1, 3, 5, 11, 13, 15])
        self.assertEqual(labels.tolist(), [1, 3, 5, 1, 3, 5])
        data.fold[0] = -1
        with self.assertRaises(ValueError):
            tune("CatBoost", data, 1, 1, None)
        with self.assertRaises(ValueError):
            refit("RandomForest", data, {}, 1)
        with self.assertRaises(ValueError):
            encode(None, pd.DataFrame({"fold": [-1]}), 1, augment=True)

    def test_coursework_recording_groups(self):
        rows = []
        for i in range(12):
            rows.extend([dict(file_name=i), dict(file_name=i, augmentation="shift")])
        for fit, valid in recording_folds(rows):
            self.assertFalse({rows[i]["file_name"] for i in fit} &
                             {rows[i]["file_name"] for i in valid})
            self.assertTrue(all("augmentation" not in rows[i] for i in valid))

    def test_paired_difference(self):
        frame = pd.DataFrame({"CatBoost_abs_error": [7, 2, 4], "RandomForest_abs_error": [9, 4, 6]})
        result = paired_difference(frame, seed=52)
        self.assertEqual(result["lower95"], -2)
        self.assertEqual(result["upper95"], -2)

    def test_failed_run_keeps_old_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            out.mkdir()
            old = out / "run.json"
            old.write_text("previous")
            with self.assertRaisesRegex(ValueError, "No WAV"):
                run(Path(tmp), out, trials=2, jobs=1)
            self.assertEqual(old.read_text(), "previous")

    def test_feature_alignment(self):
        y = np.random.default_rng(42).normal(size=16384).astype("float32")
        row = dict(zip(FEATURE_NAMES, features(y), strict=True))
        self.assertEqual(len(row), 52)
        self.assertAlmostEqual(row["rms"], librosa.feature.rms(y=y).mean())
        self.assertAlmostEqual(row["zero_crossing_rate"], librosa.feature.zero_crossing_rate(y).mean())
        contrast = librosa.feature.spectral_contrast(y=y, sr=SAMPLE_RATE).mean(axis=1)
        np.testing.assert_allclose([row[f"spectral_contrast_{i}"] for i in range(1, 8)], contrast)

    def test_end_to_end_and_unlabelled_gui_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = folder / "result"
            rng = np.random.default_rng(7)
            t = np.arange(8192) / SAMPLE_RATE
            for i in range(30):
                wave = 0.4 * np.sin(2*np.pi*(400 + i*11)*t) + rng.normal(0, 0.01, len(t))
                sf.write(folder / f"{31+i%20}_{i}.wav", wave, SAMPLE_RATE)
            run(folder, out, trials=1, jobs=1)
            config = load_run(out)
            scores = pd.read_csv(out / "metrics.csv", index_col="model")
            self.assertEqual(config["selected"], scores.cv_mae.idxmin())
            predictions = pd.read_csv(out / "predictions.csv")
            self.assertEqual(len(predictions), 6)
            path = folder / "unknown.wav"
            (folder / predictions.file.iloc[0]).rename(path)
            for name in MODELS:
                pred, base, values, *_ = predict_file(path, name, config, out)
                self.assertAlmostEqual(pred, predictions[name].iloc[0], places=5)
                self.assertAlmostEqual(base + values.sum(), pred, places=5)
                mae = (predictions[name] - predictions.target).abs().mean()
                self.assertAlmostEqual(scores.loc[name, "mae"], mae)


if __name__ == "__main__":
    unittest.main()
