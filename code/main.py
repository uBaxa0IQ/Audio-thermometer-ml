"""Run a paired Random Forest / CatBoost comparison from the WAV files."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import optuna

from benchmark_data import encode, inventory, split_manifest
from config import BENCHMARK_DIR, DATASET_DIR, FEATURE_NAMES, RANDOM_STATE, SAMPLE_RATE
from tuning import MODELS, refit, tune


def run(folder, out, trials, jobs):
    if jobs < 1 or trials < 1:
        raise ValueError("jobs and trials must be positive")
    out.mkdir(exist_ok=True, parents=True)
    # Failed searches must not replace the last usable GUI models.
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp)
        compare(folder, staged, trials, jobs)
        for path in sorted(staged.iterdir(), key=lambda p: p.name == "run.json"):
            path.replace(out / path.name)


def compare(folder, out, trials, jobs):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = split_manifest(inventory(folder))
    train = rows[rows.split == "train"]
    test = rows[rows.split == "test"]
    rows.to_csv(out / "split.csv", index=False)
    print(f"Training: {len(train)}, holdout: {len(test)}. Extracting training features...", flush=True)
    data = encode(folder, train, jobs, augment=True)
    results, models = {}, {}
    for name in MODELS:
        print(f"Tuning {name}: {trials} trials...", flush=True)
        results[name] = tune(name, data, trials, jobs, out)
        print(name, results[name], flush=True)
        models[name] = refit(name, data, results[name]["params"], jobs)
        joblib.dump(models[name], out / f"{name}.joblib", compress=3)

    selected = min(results, key=lambda n: results[n]["cv_mae"])
    config = dict(selected=selected, seed=RANDOM_STATE, trials=trials,
                  sample_rate=SAMPLE_RATE, features=FEATURE_NAMES, models=results)
    (out / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Selected {selected} by CV. Evaluating holdout...", flush=True)
    modes = sorted({v["params"]["mode"] for v in results.values()})
    holdout = encode(folder, test, jobs, modes=modes)
    from reporting import report
    report(models, config, holdout, test, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET_DIR / "merge_dataset")
    parser.add_argument("--out", type=Path, default=BENCHMARK_DIR)
    parser.add_argument("--trials", type=int, default=20, help="Optuna trials per model")
    parser.add_argument("--jobs", type=int, default=4, help="Worker/thread limit")
    args = parser.parse_args()
    run(args.data, args.out, args.trials, args.jobs)
