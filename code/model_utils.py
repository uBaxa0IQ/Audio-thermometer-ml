import time
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from config import RANDOM_STATE, N_JOBS, CV_FOLDS, OUTPUT_DIR


def validate_data(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
) -> tuple[bool, np.ndarray, np.ndarray]:
    if X_train.shape[0] == 0 or y_train.shape[0] == 0 or X_test.shape[0] == 0 or y_test.shape[0] == 0:
        print("ERROR: Training or testing data is empty. Cannot proceed.")
        return False, X_train, X_test

    if not np.all(np.isfinite(X_train)):
        print("WARNING: Non-finite values in X_train. Replacing with 0.")
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    if not np.all(np.isfinite(y_train)):
        print("ERROR: Non-finite values in y_train. Cannot train model.")
        return False, X_train, X_test

    return True, X_train, X_test


def create_pipeline() -> Pipeline:
    return Pipeline([
        ("rf", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=N_JOBS))
    ])


def get_param_grid(model_name: str) -> list | dict:
    if model_name == "Final_Model":
        print("Using extended parameter grid for Final_Model.")
        return [
            {
                "rf__n_estimators": [50, 100, 250, 500],
                "rf__max_depth": [5, 10, 25, None],
                "rf__min_samples_split": [2, 5, 10],
                "rf__min_samples_leaf": [1, 3, 5],
                "rf__max_features": ["sqrt", "log2", 0.5],
                "rf__bootstrap": [True],
                "rf__max_samples": [0.5, 0.75],
            },
            {
                "rf__n_estimators": [50, 100, 250, 500],
                "rf__max_depth": [5, 10, 25, None],
                "rf__min_samples_split": [2, 5, 10],
                "rf__min_samples_leaf": [1, 3, 5],
                "rf__max_features": ["sqrt", "log2", 0.5],
                "rf__bootstrap": [False],
                "rf__max_samples": [None],
            },
        ]

    print("Using default parameter grid.")
    return {
        "rf__n_estimators": [100, 200, 300],
        "rf__max_depth": [5, 10, 20, None],
        "rf__min_samples_split": [2, 5, 10],
        "rf__min_samples_leaf": [1, 3, 5],
        "rf__max_features": ["sqrt", "log2", 0.33],
    }


def recording_folds(audio_rows):
    """Split originals first. Include transformations only on the fitting side."""
    groups = np.array([a["file_name"] for a in audio_rows])
    originals = np.array(["augmentation" not in a for a in audio_rows])
    names = np.unique(groups[originals])
    folds = KFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return [(np.flatnonzero(np.isin(groups, names[fit])),
             np.flatnonzero(originals & np.isin(groups, names[valid])))
            for fit, valid in folds.split(names)]


def run_grid_search(pipeline: Pipeline, X_train: np.ndarray, y_train: np.ndarray, param_grid, cv) -> GridSearchCV | None:
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=cv,
        scoring="neg_mean_absolute_error", n_jobs=N_JOBS,
        return_train_score=True, error_score="raise",
    )
    try:
        grid_search.fit(X_train, y_train)
    except ValueError as e:
        print(f"ERROR during GridSearchCV fit: {e}")
        return None
    except Exception as e:
        print(f"Unexpected ERROR during GridSearchCV fit: {e}")
        return None

    print(f"Best parameters: {grid_search.best_params_}")
    return grid_search


def save_results(grid_search: GridSearchCV, param_grid, output_dir: str, model_name: str) -> pd.DataFrame:
    cv_results = grid_search.cv_results_
    param_columns = list(param_grid.keys()) if isinstance(param_grid, dict) else list(param_grid[0].keys())
    results_dict = {
        "mean_test_score": -cv_results["mean_test_score"],
        "std_test_score": cv_results["std_test_score"],
        "mean_train_score": -cv_results["mean_train_score"],
        "std_train_score": cv_results["std_train_score"],
    }
    for param in param_columns:
        results_dict[param] = cv_results["param_" + param].data

    results_df = pd.DataFrame(results_dict).sort_values(by="mean_test_score")

    if model_name == "Final_Model":
        path = os.path.join(output_dir, f"{model_name}_hyperparameter_results.csv")
        try:
            results_df.to_csv(path, index=False)
            print(f"Hyperparameter results saved to: {path}")
        except Exception as e:
            print(f"Error saving hyperparameter results: {e}")

    return results_df


def calculate_metrics(best_model: Pipeline, X_test: np.ndarray, y_test: np.ndarray) -> tuple:
    try:
        y_pred = best_model.predict(X_test)
        rf = best_model.named_steps["rf"]
        y_pred_all_trees = np.array([tree.predict(X_test) for tree in rf.estimators_])
        if not np.all(np.isfinite(y_pred)):
            print("WARNING: Non-finite values in predictions.")
            return None, None, {"MSE": np.inf, "MAE": np.inf, "R²": -np.inf}
        metrics = {
            "MAE": mean_absolute_error(y_test, y_pred),
            "MSE": mean_squared_error(y_test, y_pred),
            "R²": r2_score(y_test, y_pred),
        }
    except Exception as e:
        print(f"Error during prediction or metric calculation: {e}")
        return None, None, {"MSE": np.inf, "MAE": np.inf, "R²": -np.inf}

    return y_pred, y_pred_all_trees, metrics


def train_and_evaluate(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    *, audio_rows: list,
    model_name: str = "Model",
    output_dir: str = OUTPUT_DIR,
) -> tuple:
    start_time = time.time()
    print(f"\n--- Training: {model_name} ---")
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    valid, X_train, X_test = validate_data(X_train, y_train, X_test, y_test)
    if not valid:
        return None, None, {"MSE": np.inf, "MAE": np.inf, "R²": -np.inf}, None, None

    pipeline = create_pipeline()
    param_grid = get_param_grid(model_name)

    grid_search = run_grid_search(pipeline, X_train, y_train, param_grid, recording_folds(audio_rows))
    if grid_search is None:
        return None, None, {"MSE": np.inf, "MAE": np.inf, "R²": -np.inf}, None, None

    results_df = save_results(grid_search, param_grid, output_dir, model_name)
    best_model = grid_search.best_estimator_
    y_pred, y_pred_all_trees, metrics = calculate_metrics(best_model, X_test, y_test)

    print("Test Set Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    print(f"Training took {time.time() - start_time:.2f}s")

    return best_model, y_pred, metrics, results_df, y_pred_all_trees
