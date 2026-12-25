"""Evaluate the frozen models and explain each test prediction in degrees Celsius."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def metrics(y, prediction):
    return dict(mae=mean_absolute_error(y, prediction),
                rmse=root_mean_squared_error(y, prediction),
                r2=r2_score(y, prediction))


def explain(model, x, prediction):
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    values = np.asarray(explainer.shap_values(x))
    base = float(np.asarray(explainer.expected_value).item())
    np.testing.assert_allclose(base + values.sum(axis=1), prediction, atol=1e-5, rtol=1e-6)
    return base, pd.DataFrame(values, columns=x.columns)


def paired_difference(predictions, seed, samples=10000):
    """Recording-level paired bootstrap with fixed trained models."""
    delta = (predictions.CatBoost_abs_error - predictions.RandomForest_abs_error).to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(samples, len(delta)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(catboost_minus_rf_mae=delta.mean(), lower95=lo, upper95=hi, samples=samples)


def plot_report(summary, predictions, importance, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1.4]})
    colors = ["#206099", "#b94c23"]
    for ax, name, color in zip(axes, summary.index, colors):
        ax.plot([0, 100], [0, 100], "--", color="#6e7c8e", lw=1.2)
        ax.scatter(predictions.target, predictions[name], s=24, alpha=0.78, color=color)
        ax.set(xlabel="Measured (°C)", ylabel="Predicted (°C)", xlim=(0, 100),
               ylim=(0, 100), aspect="equal")
        ax.set_title(f"{name}   /   MAE {summary.loc[name, 'mae']:.2f} °C", loc="left")
    top = importance.loc[importance.mean(axis=1).nlargest(10).index].iloc[::-1]
    top.plot.barh(ax=axes[-1], color=colors, width=0.78, legend=False)
    axes[-1].set_title("Largest mean absolute SHAP values", loc="left")
    axes[-1].set_xlabel("Mean absolute contribution (°C)")
    axes[-1].legend(frameon=False, loc="upper right", bbox_to_anchor=(1, -0.13), ncol=2)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e6eb")
    fig.suptitle(f"Water temperature from audio   /   {len(predictions)} holdout recordings",
                 x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.savefig(out / "comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def report(models, config, holdout, rows, out):
    predictions = rows[["file", "target", "rate"]].reset_index(drop=True).copy()
    summary, importance, by_rate = {}, {}, []
    for name, model in models.items():
        result = config["models"][name]
        x = holdout.x[result["params"]["mode"]]
        pred = model.predict(x)
        predictions[name] = pred
        predictions[name + "_abs_error"] = np.abs(pred - holdout.y)
        summary[name] = dict(cv_mae=result["cv_mae"], cv_std=np.std(result["fold_mae"]),
                             **metrics(holdout.y, pred))
        for rate, group in predictions.groupby("rate"):
            by_rate.append(dict(model=name, rate=rate, n=len(group),
                                **metrics(group.target, group[name])))
        base, local = explain(model, x, pred)
        importance[name] = local.abs().mean()
        local.insert(0, "base", base)
        local.insert(0, "file", predictions.file)
        local.to_csv(out / f"{name}_shap.csv", index=False)

    summary = pd.DataFrame.from_dict(summary, orient="index")
    importance = pd.DataFrame(importance)
    summary.to_csv(out / "metrics.csv", index_label="model")
    predictions.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(by_rate).to_csv(out / "by_rate.csv", index=False)
    importance.to_csv(out / "importance.csv", index_label="feature")
    difference = paired_difference(predictions, config["seed"])
    pd.DataFrame([difference]).to_csv(out / "paired_difference.csv", index=False)
    plot_report(summary, predictions, importance, out)
    print(summary.round(4).to_string())
