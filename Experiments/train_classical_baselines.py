"""Classical ML baselines on matbench_perovskites with learning curves.

Featurization: matminer ElementProperty(Magpie) on composition (132 features).
Models: Random Forest, Gradient Boosting, Ridge, KNN.
Curves saved per model:
    1. learning_curve (sklearn) — performance vs training-set size, train+val
    2. RF / GBR n_estimators sweep — true train-vs-val curve over "iterations"
    3. 5-fold CV final test metrics

Run:
    .venv\\Scripts\\python.exe Experiments\\train_classical_baselines.py
"""
from pathlib import Path
import json
import os
import warnings
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import learning_curve, KFold, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from matminer.featurizers.composition import ElementProperty
from matbench.bench import MatbenchBenchmark

warnings.filterwarnings("ignore")
RNG = 42
OUT = Path(__file__).resolve().parents[1] / "results" / "classical_baselines"


def metric_dict(t, p):
    return {
        "MAE": float(mean_absolute_error(t, p)),
        "RMSE": float(np.sqrt(mean_squared_error(t, p))),
        "R2": float(r2_score(t, p)),
        "SMAPE": float(np.mean(2 * np.abs(t - p) / (np.abs(t) + np.abs(p) + 1e-8)) * 100),
    }


def make_models():
    return {
        "random_forest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RNG),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=RNG),
        "ridge": Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0, random_state=RNG))]),
        "knn": Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=10, n_jobs=-1))]),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print("Loading matbench_perovskites...")
    mb = MatbenchBenchmark(autoload=False, subset=["matbench_perovskites"])
    task = list(mb.tasks)[0]
    task.load()

    df_tr = task.get_train_and_val_data(0, as_type="df")
    df_te = task.get_test_data(0, include_target=True, as_type="df")
    df = pd.concat([df_tr, df_te])
    print(f"Total samples: {len(df)}")

    feat_cache = OUT / "magpie_features.parquet"
    if feat_cache.exists():
        print(f"Loading cached features from {feat_cache}")
        feat_df = pd.read_parquet(feat_cache)
    else:
        print("Featurizing with Magpie ElementProperty (parallel)...")
        ep = ElementProperty.from_preset("magpie")
        ep.set_n_jobs(max(1, (os.cpu_count() or 4) - 1))
        compositions = [s.composition for s in tqdm(df["structure"], desc="comp")]
        feats = ep.featurize_many(compositions, ignore_errors=True, pbar=True)
        feat_df = pd.DataFrame(feats, columns=ep.feature_labels())
        feat_df = feat_df.fillna(feat_df.mean(numeric_only=True))
        feat_df.to_parquet(feat_cache)
        print(f"Cached features to {feat_cache}")
    # Align feature index with matbench mbid so per-fold .loc works
    feat_df.index = df.index

    X = feat_df.values.astype(np.float32)
    y = df["e_form"].values.astype(np.float32)
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"Target range: {y.min():.3f} – {y.max():.3f} eV/cell")

    with open(OUT / "feature_info.json", "w") as f:
        json.dump({"n_features": int(X.shape[1]), "n_samples": int(X.shape[0]),
                   "featurizer": "ElementProperty(magpie)"}, f, indent=2)

    # ------------- 1) sklearn learning_curve -------------
    print("\n=== Learning curves (perf vs train-set size) ===")
    sizes = np.linspace(0.1, 1.0, 8)
    lc_results = {}
    kf = KFold(n_splits=3, shuffle=True, random_state=RNG)
    for name, model in make_models().items():
        print(f"  {name}...")
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, train_sizes=sizes, cv=kf,
            scoring="neg_mean_absolute_error", n_jobs=1, random_state=RNG,
        )
        lc_results[name] = {
            "train_sizes": train_sizes.tolist(),
            "train_mae_mean": (-train_scores.mean(axis=1)).tolist(),
            "train_mae_std":  ( train_scores.std(axis=1)).tolist(),
            "val_mae_mean":   (-val_scores.mean(axis=1)).tolist(),
            "val_mae_std":    ( val_scores.std(axis=1)).tolist(),
        }
        print(f"    final val MAE @ {int(train_sizes[-1])} samples: "
              f"{-val_scores.mean(axis=1)[-1]:.4f}")
    with open(OUT / "learning_curves.json", "w") as f:
        json.dump(lc_results, f, indent=2)

    # ------------- 2) RF / GBR n_estimators sweep -------------
    print("\n=== n_estimators train-vs-val sweep ===")
    n_est_grid = [10, 25, 50, 100, 200, 400, 800]
    sweep_results = {}
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=RNG)
    for name, ctor in [
        ("random_forest",     lambda n: RandomForestRegressor(n_estimators=n, n_jobs=-1, random_state=RNG)),
        ("gradient_boosting", lambda n: GradientBoostingRegressor(n_estimators=n, max_depth=4, random_state=RNG)),
    ]:
        print(f"  {name}...")
        tr_mae, va_mae, tr_r2, va_r2 = [], [], [], []
        for n in n_est_grid:
            m = ctor(n).fit(X_tr, y_tr)
            pt = m.predict(X_tr); pv = m.predict(X_va)
            tr_mae.append(float(mean_absolute_error(y_tr, pt)))
            va_mae.append(float(mean_absolute_error(y_va, pv)))
            tr_r2.append(float(r2_score(y_tr, pt)))
            va_r2.append(float(r2_score(y_va, pv)))
            print(f"    n={n:>4}  train MAE={tr_mae[-1]:.4f}  val MAE={va_mae[-1]:.4f}  val R²={va_r2[-1]:.4f}")
        sweep_results[name] = {"n_estimators": n_est_grid,
                                "train_mae": tr_mae, "val_mae": va_mae,
                                "train_r2": tr_r2, "val_r2": va_r2}
    with open(OUT / "n_estimators_sweep.json", "w") as f:
        json.dump(sweep_results, f, indent=2)

    # ------------- 3) 5-fold CV final metrics -------------
    print("\n=== 5-fold CV final metrics ===")
    models_for_loop = list(make_models().keys())
    fold_metrics = {n: [] for n in models_for_loop}
    fold_preds  = {n: {"pred": [], "true": []} for n in models_for_loop}

    for fold in task.folds:
        df_tr_f = task.get_train_and_val_data(fold, as_type="df")
        df_te_f = task.get_test_data(fold, include_target=True, as_type="df")
        X_tr_f = feat_df.loc[df_tr_f.index].values.astype(np.float32)
        y_tr_f = df_tr_f["e_form"].values.astype(np.float32)
        X_te_f = feat_df.loc[df_te_f.index].values.astype(np.float32)
        y_te_f = df_te_f["e_form"].values.astype(np.float32)

        print(f"  fold {fold + 1}: train={len(X_tr_f)}, test={len(X_te_f)}")
        for name, m in make_models().items():
            m.fit(X_tr_f, y_tr_f)
            pred = m.predict(X_te_f)
            fm = metric_dict(y_te_f, pred)
            fold_metrics[name].append(fm)
            fold_preds[name]["pred"].extend(pred.tolist())
            fold_preds[name]["true"].extend(y_te_f.tolist())
            print(f"    {name:18s}  MAE={fm['MAE']:.4f}  RMSE={fm['RMSE']:.4f}  "
                  f"R²={fm['R2']:.4f}  SMAPE={fm['SMAPE']:.2f}%")

    summary = {}
    for name, fs in fold_metrics.items():
        summary[name] = {
            "folds": fs,
            "mean": {k: float(np.mean([f[k] for f in fs])) for k in fs[0]},
            "std":  {k: float(np.std([f[k] for f in fs])) for k in fs[0]},
        }
    with open(OUT / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(OUT / "cv_predictions.json", "w") as f:
        json.dump(fold_preds, f, indent=2)

    print("\n=== FINAL 5-fold mean ± std ===")
    for name, s in summary.items():
        print(f"  {name:18s}  MAE={s['mean']['MAE']:.4f} ± {s['std']['MAE']:.4f}  "
              f"R²={s['mean']['R2']:.4f}  SMAPE={s['mean']['SMAPE']:.2f}%")
    print(f"\nAll results written to {OUT}")


if __name__ == "__main__":
    main()
