"""Inference for an arbitrary WAV. No temperature or dataset metadata is needed."""
import json

import joblib
import pandas as pd

from benchmark_data import features, load_wave, preprocess
from config import BENCHMARK_DIR, FEATURE_NAMES, SAMPLE_RATE
from reporting import explain


def load_run(folder=BENCHMARK_DIR):
    config = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if config["features"] != FEATURE_NAMES or config["sample_rate"] != SAMPLE_RATE:
        raise ValueError("Incompatible feature schema. Re-run main.py.")
    return config


def predict_file(path, name, config, folder=BENCHMARK_DIR):
    if name not in ("RandomForest", "CatBoost"):
        raise ValueError("Unknown estimator")
    mode = config["models"][name]["params"]["mode"]
    model = joblib.load(folder / f"{name}.joblib")
    wave = load_wave(path)
    processed = preprocess(wave, mode)
    x = pd.DataFrame([features(processed)], columns=FEATURE_NAMES)
    prediction = model.predict(x)
    base, values = explain(model, x, prediction)
    return float(prediction[0]), base, values.iloc[0].to_numpy(), wave, processed
