"""Tune two regressors on identical folds of original recordings."""
import json

import numpy as np
import optuna
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import PredefinedSplit

from config import RANDOM_STATE

MODELS = ("RandomForest", "CatBoost")


def suggest(trial, name):
    trial.suggest_categorical("mode", ["raw", "gaussian"])
    trial.suggest_categorical("shift", [False, True])
    if name == "RandomForest":
        trial.suggest_int("n_estimators", 100, 300, step=50)
        trial.suggest_categorical("max_depth", [6, 10, 16, None])
        trial.suggest_int("min_samples_leaf", 1, 5)
        trial.suggest_float("max_features", 0.2, 1.0)
        trial.suggest_categorical("bootstrap", [True, False])
    else:
        trial.suggest_int("depth", 3, 7)
        trial.suggest_float("learning_rate", 0.02, 0.2, log=True)
        trial.suggest_float("l2_leaf_reg", 0.5, 15, log=True)
        trial.suggest_float("random_strength", 0.01, 3, log=True)
        trial.suggest_float("bagging_temperature", 0, 3)


def estimator(name, params, jobs):
    kw = {k: v for k, v in params.items() if k not in ("mode", "shift")}
    if name == "RandomForest":
        return RandomForestRegressor(**kw, n_jobs=jobs, random_state=RANDOM_STATE)
    kw.setdefault("iterations", 600)
    return CatBoostRegressor(**kw, loss_function="RMSE", eval_metric="MAE",
                             bootstrap_type="Bayesian", thread_count=jobs,
                             random_seed=RANDOM_STATE, allow_writing_files=False, verbose=False)


def objective(trial, name, data, jobs):
    suggest(trial, name)
    params = trial.params
    scores, trees = [], []
    for fit, valid in PredefinedSplit(data.fold).split():
        x, y = data.training(fit, params["mode"], params["shift"])
        vx, vy = data.x[params["mode"]].iloc[valid], data.y[valid]
        model = estimator(name, params, jobs)
        if name == "CatBoost":
            model.fit(x, y, eval_set=(vx, vy), early_stopping_rounds=45, use_best_model=True)
            trees.append(model.tree_count_)
        else:
            model.fit(x, y)
        scores.append(float(mean_absolute_error(vy, model.predict(vx))))
    trial.set_user_attr("fold_mae", scores)
    if trees:
        trial.set_user_attr("fold_trees", trees)
    return float(np.mean(scores))


def tune(name, data, trials, jobs, out):
    if (data.fold < 0).any():
        raise ValueError("Unexpected holdout row during tuning")
    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    # Cover all four preprocessing choices before the free search.
    choices = [(mode, shift) for shift in (False, True) for mode in ("raw", "gaussian")]
    for mode, shift in choices[:trials]:
        study.enqueue_trial(dict(mode=mode, shift=shift))

    def progress(study, trial):
        print(f"{name} {trial.number + 1}/{trials} | best CV MAE {study.best_value:.3f}", flush=True)

    study.optimize(lambda t: objective(t, name, data, jobs), n_trials=trials, callbacks=[progress])
    study.trials_dataframe().to_csv(out / f"{name}_trials.csv", index=False)
    best = study.best_trial
    params = dict(best.params)
    if name == "CatBoost":
        params["iterations"] = int(np.median(best.user_attrs["fold_trees"]))
    result = dict(params=params, cv_mae=best.value, best_trial=best.number, **best.user_attrs)
    (out / f"{name}_best.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def refit(name, data, params, jobs):
    if (data.fold < 0).any():
        raise ValueError("Unexpected holdout row during refit")
    x, y = data.training(np.arange(len(data.y)), params["mode"], params["shift"])
    return estimator(name, params, jobs).fit(x, y)
