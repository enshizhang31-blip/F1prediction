"""End-to-end solution for Kaggle Playground Series S6E5."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, ParameterSampler, StratifiedKFold, train_test_split


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
TARGET = "PitNextLap"
ID_COL = "id"
RANDOM_STATE = 42
BEST_CATBOOST_PARAMS = {
    "learning_rate": 0.06,
    "depth": 9,
    "l2_leaf_reg": 10,
    "random_strength": 0.4,
    "rsm": 0.95,
    "border_count": 254,
}
ENSEMBLE_SEEDS = [42, 2024, 3407, 777, 10086]
ENSEMBLE_PARAM_CANDIDATES = [
    {
        "name": "best",
        "params": BEST_CATBOOST_PARAMS,
    },
    {
        "name": "lr055_d9_l2_12",
        "params": {
            **BEST_CATBOOST_PARAMS,
            "learning_rate": 0.055,
            "l2_leaf_reg": 12,
        },
    },
    {
        "name": "lr065_d9_l2_10",
        "params": {
            **BEST_CATBOOST_PARAMS,
            "learning_rate": 0.065,
            "l2_leaf_reg": 10,
        },
    },
    {
        "name": "lr050_d10_l2_15",
        "params": {
            **BEST_CATBOOST_PARAMS,
            "learning_rate": 0.05,
            "depth": 10,
            "l2_leaf_reg": 15,
        },
    },
    {
        "name": "lr070_d8_l2_7",
        "params": {
            **BEST_CATBOOST_PARAMS,
            "learning_rate": 0.07,
            "depth": 8,
            "l2_leaf_reg": 7,
        },
    },
]
TARGET_ENCODING_COLUMNS = [
    "Driver",
    "Race",
    "Compound",
    "Race_Year",
    "Race_Compound",
    "Driver_Compound",
    "Compound_Stint",
    "Race_Stint",
    "Year_Compound",
    "Race_Year_Compound",
]


def add_features(frame: pd.DataFrame, feature_set: str = "extended") -> pd.DataFrame:
    """Create domain-informed features without using future information."""
    data = frame.copy()
    progress = data["RaceProgress"].replace(0, np.nan)
    tyre_life = data["TyreLife"].replace(0, np.nan)
    lap_number = data["LapNumber"].replace(0, np.nan)

    data["EstimatedRaceLaps"] = (data["LapNumber"] / progress).round()
    data["LapsRemaining"] = data["EstimatedRaceLaps"] - data["LapNumber"]
    data["TyreAgeRatio"] = data["TyreLife"] / (data["LapNumber"] + 1)
    data["DegradationPerTyreLap"] = data["Cumulative_Degradation"] / tyre_life
    data["AbsPositionChange"] = data["Position_Change"].abs()
    data["LapTimePerTyreLap"] = data["LapTime (s)"] / tyre_life

    # CatBoost can learn these interactions directly, but explicit combinations
    # make the strongest domain relationships easier to capture.
    data["Race_Year"] = data["Race"].astype(str) + "_" + data["Year"].astype(str)
    data["Race_Compound"] = data["Race"].astype(str) + "_" + data["Compound"].astype(str)
    data["Driver_Compound"] = data["Driver"].astype(str) + "_" + data["Compound"].astype(str)

    if feature_set in {"extended", "sequence", "sequence_te"}:
        estimated_laps = data["EstimatedRaceLaps"].replace(0, np.nan)
        data["RaceProgressRemaining"] = 1 - data["RaceProgress"]
        data["LapFractionOfEstimate"] = data["LapNumber"] / estimated_laps
        data["TyreLifeRemainingRatio"] = data["TyreLife"] / estimated_laps
        data["StintLapRatio"] = data["TyreLife"] / lap_number
        data["AbsLapTimeDelta"] = data["LapTime_Delta"].abs()
        data["PositionBeforeChange"] = data["Position"] - data["Position_Change"]
        data["IsPositionGain"] = (data["Position_Change"] < 0).astype(int)
        data["IsPositionLoss"] = (data["Position_Change"] > 0).astype(int)
        data["TyreLifeSquared"] = data["TyreLife"] ** 2
        data["LapNumberSquared"] = data["LapNumber"] ** 2
        data["TyreLifeXStint"] = data["TyreLife"] * data["Stint"]
        data["TyreLifeXRaceProgress"] = data["TyreLife"] * data["RaceProgress"]
        data["DegradationXTyreLife"] = data["Cumulative_Degradation"] * data["TyreLife"]
        data["LapTimeDeltaXTyreLife"] = data["LapTime_Delta"] * data["TyreLife"]
        data["Compound_Stint"] = data["Compound"].astype(str) + "_" + data["Stint"].astype(str)
        data["Race_Stint"] = data["Race"].astype(str) + "_" + data["Stint"].astype(str)
        data["Year_Compound"] = data["Year"].astype(str) + "_" + data["Compound"].astype(str)
        data["Race_Year_Compound"] = (
            data["Race"].astype(str)
            + "_"
            + data["Year"].astype(str)
            + "_"
            + data["Compound"].astype(str)
        )

    if feature_set in {"sequence", "sequence_te"}:
        data = add_sequence_features(data)

    return data.replace([np.inf, -np.inf], np.nan).fillna(0)


def add_sequence_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add previous-lap and rolling features within Driver/Race/Year groups."""
    result = data.copy()
    group_cols = ["Driver", "Race", "Year"]
    sort_cols = group_cols + ["LapNumber", "Stint", "TyreLife"]
    ordered = result.sort_values(sort_cols).copy()
    grouped = ordered.groupby(group_cols, sort=False)
    lag_cols = [
        "LapTime_Delta",
        "LapTime (s)",
        "TyreLife",
        "Position",
        "Position_Change",
        "Cumulative_Degradation",
        "RaceProgress",
    ]

    for column in lag_cols:
        for lag in (1, 2, 3):
            ordered[f"{column}_lag{lag}"] = grouped[column].shift(lag)
        ordered[f"{column}_delta_from_lag1"] = ordered[column] - ordered[f"{column}_lag1"]

    rolling_cols = ["LapTime_Delta", "LapTime (s)", "Position_Change", "Cumulative_Degradation"]
    for column in rolling_cols:
        for window in (3, 5):
            ordered[f"{column}_roll{window}_mean"] = grouped[column].transform(
                lambda values: values.shift(1).rolling(window=window, min_periods=1).mean()
            )
            ordered[f"{column}_roll{window}_std"] = grouped[column].transform(
                lambda values: values.shift(1).rolling(window=window, min_periods=2).std()
            )

    ordered["LapTime_Delta_vs_roll3"] = (
        ordered["LapTime_Delta"] - ordered["LapTime_Delta_roll3_mean"]
    )
    ordered["LapTime_vs_roll3"] = ordered["LapTime (s)"] - ordered["LapTime (s)_roll3_mean"]
    ordered["Degradation_slope3"] = (
        ordered["Cumulative_Degradation"] - ordered["Cumulative_Degradation_lag3"]
    ) / 3
    ordered["Position_trend3"] = ordered["Position"] - ordered["Position_lag3"]
    ordered["TyreLife_since_lag3"] = ordered["TyreLife"] - ordered["TyreLife_lag3"]

    return ordered.sort_index()


def target_encode_frames(
    fit_features: pd.DataFrame,
    fit_target: pd.Series,
    transform_features: pd.DataFrame,
    columns: list[str] | None = None,
    smoothing: float = 30.0,
) -> pd.DataFrame:
    """Target encode transform_features from fit_features without target leakage."""
    columns = columns or TARGET_ENCODING_COLUMNS
    encoded = transform_features.copy()
    global_mean = float(fit_target.mean())
    fit_frame = fit_features.copy()
    fit_frame[TARGET] = fit_target.to_numpy()

    for column in columns:
        if column not in fit_frame.columns or column not in encoded.columns:
            continue
        stats = fit_frame.groupby(column, observed=True)[TARGET].agg(["count", "mean"])
        smooth = (stats["count"] * stats["mean"] + smoothing * global_mean) / (
            stats["count"] + smoothing
        )
        encoded[f"{column}_target_rate"] = encoded[column].map(smooth).fillna(global_mean)
    return encoded


def target_encode_training_frame(
    features: pd.DataFrame,
    target: pd.Series,
    columns: list[str] | None = None,
    smoothing: float = 30.0,
) -> pd.DataFrame:
    """Leave-one-out target encoding for the training side of a fold."""
    columns = columns or TARGET_ENCODING_COLUMNS
    encoded = features.copy()
    global_mean = float(target.mean())
    frame = features.copy()
    frame[TARGET] = target.to_numpy()

    for column in columns:
        if column not in frame.columns:
            continue
        sums = frame.groupby(column, observed=True)[TARGET].transform("sum")
        counts = frame.groupby(column, observed=True)[TARGET].transform("count")
        loo_sum = sums - frame[TARGET]
        loo_count = counts - 1
        encoded[f"{column}_target_rate"] = (
            loo_sum + smoothing * global_mean
        ) / (loo_count + smoothing)
        encoded[f"{column}_target_rate"] = encoded[f"{column}_target_rate"].fillna(global_mean)
    return encoded


def get_catboost_params(iterations: int, random_seed: int, overrides: dict | None = None) -> dict:
    """Build CatBoost parameters from stable defaults plus trial overrides."""
    params = {
        "iterations": iterations,
        "learning_rate": 0.07,
        "depth": 8,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "l2_leaf_reg": 5,
        "random_strength": 0.5,
        "random_seed": random_seed,
        "allow_writing_files": False,
        "thread_count": -1,
        "verbose": 100,
    }
    if overrides:
        params.update(overrides)
    return params


def maybe_start_trackio(project: str, name: str, config: dict, enabled: bool):
    """Start a Trackio run when the optional dependency is available."""
    if not enabled:
        return None
    try:
        cache_dir = ROOT / ".cache" / "huggingface"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_dir))
        import trackio

        trackio.init(project=project, name=name, config=config)
        return trackio
    except Exception as exc:  # pragma: no cover - optional local integration
        print(f"Trackio disabled: {exc}")
        return None


def save_eda(train: pd.DataFrame) -> dict:
    """Save core statistics and plots used by the report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    summary = {
        "train_rows": int(len(train)),
        "train_columns": int(train.shape[1]),
        "positive_count": int(train[TARGET].sum()),
        "positive_rate": float(train[TARGET].mean()),
        "missing_values": int(train.isna().sum().sum()),
        "duplicate_rows": int(train.duplicated().sum()),
    }

    train.describe(include="all").T.to_csv(OUTPUT_DIR / "descriptive_statistics.csv")
    train.groupby("Compound")[TARGET].agg(["count", "mean"]).sort_values(
        "mean", ascending=False
    ).to_csv(OUTPUT_DIR / "target_rate_by_compound.csv")
    train.groupby("Race")[TARGET].agg(["count", "mean"]).sort_values(
        "mean", ascending=False
    ).to_csv(OUTPUT_DIR / "target_rate_by_race.csv")
    train.groupby("Year")[TARGET].agg(["count", "mean"]).sort_values(
        "mean", ascending=False
    ).to_csv(OUTPUT_DIR / "target_rate_by_year.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    target_counts = train[TARGET].value_counts().sort_index()
    axes[0].bar(["No pit", "Pit next lap"], target_counts.values, color=["#4C78A8", "#F58518"])
    axes[0].set_title("Target Distribution")
    axes[0].set_ylabel("Rows")

    compound_rate = train.groupby("Compound")[TARGET].mean().sort_values(ascending=False)
    axes[1].bar(compound_rate.index, compound_rate.values, color="#54A24B")
    axes[1].set_title("Pit-Next-Lap Rate by Compound")
    axes[1].set_ylabel("Positive Rate")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "target_and_compound.png", dpi=180)
    plt.close(fig)

    race_rate = train.groupby("Race")[TARGET].mean().sort_values()
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(race_rate.index, race_rate.values, color="#E45756")
    ax.set_title("Pit-Next-Lap Rate by Race")
    ax.set_xlabel("Positive Rate")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "target_rate_by_race.png", dpi=180)
    plt.close(fig)

    numeric = train.select_dtypes(include=np.number).drop(columns=[ID_COL], errors="ignore")
    corr = numeric.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, cmap="vlag", center=0, ax=ax)
    ax.set_title("Spearman Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=180)
    plt.close(fig)

    with (OUTPUT_DIR / "eda_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def train_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: int,
    iterations: int,
    feature_set: str,
    catboost_overrides: dict | None = None,
    run_name: str = "catboost",
    use_trackio: bool = False,
) -> dict:
    """Train stratified-fold CatBoost models and save predictions."""
    y = train[TARGET].astype(int)
    raw_features = train.drop(columns=[TARGET, ID_COL])
    test_ids = test[ID_COL].copy()
    raw_test = test.drop(columns=[ID_COL])
    features = add_features(raw_features, feature_set=feature_set)
    test_features = add_features(raw_test, feature_set=feature_set)

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(train), dtype=float)
    test_prediction = np.zeros(len(test), dtype=float)
    fold_scores: list[float] = []
    importances: np.ndarray | None = None
    importance_features: list[str] | None = None
    trackio_run = maybe_start_trackio(
        "f1-pit-stop-catboost",
        run_name,
        {
            "folds": folds,
            "iterations": iterations,
            "feature_set": feature_set,
            **(catboost_overrides or {}),
        },
        enabled=use_trackio,
    )

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(features, y), start=1):
        fold_train = features.iloc[train_idx].copy()
        fold_valid = features.iloc[valid_idx].copy()
        fold_test = test_features.copy()
        if feature_set == "sequence_te":
            fold_train = target_encode_training_frame(fold_train, y.iloc[train_idx])
            fold_valid = target_encode_frames(
                features.iloc[train_idx], y.iloc[train_idx], fold_valid
            )
            fold_test = target_encode_frames(
                features.iloc[train_idx], y.iloc[train_idx], fold_test
            )
        categorical = fold_train.select_dtypes(include=["object", "category"]).columns.tolist()
        categorical_indices = [fold_train.columns.get_loc(column) for column in categorical]
        if importances is None:
            importances = np.zeros(fold_train.shape[1], dtype=float)
            importance_features = fold_train.columns.tolist()
        model = CatBoostClassifier(
            **get_catboost_params(iterations, RANDOM_STATE + fold, catboost_overrides)
        )
        model.fit(
            fold_train,
            y.iloc[train_idx],
            cat_features=categorical_indices,
            eval_set=(fold_valid, y.iloc[valid_idx]),
            early_stopping_rounds=120,
            verbose=100,
        )
        oof[valid_idx] = model.predict_proba(fold_valid)[:, 1]
        test_prediction += model.predict_proba(fold_test)[:, 1] / folds
        score = roc_auc_score(y.iloc[valid_idx], oof[valid_idx])
        fold_scores.append(float(score))
        importances += model.get_feature_importance() / folds
        model.save_model(str(OUTPUT_DIR / f"catboost_fold_{fold}.cbm"))
        if trackio_run is not None:
            trackio_run.log({"fold_auc": score, "fold": fold})
        print(f"Fold {fold} ROC-AUC: {score:.6f}")

    overall_score = float(roc_auc_score(y, oof))
    submission = pd.DataFrame({ID_COL: test_ids, TARGET: test_prediction})
    submission.to_csv(OUTPUT_DIR / "submission_catboost.csv", index=False)
    pd.DataFrame({ID_COL: train[ID_COL], TARGET: y, "oof_prediction": oof}).to_csv(
        OUTPUT_DIR / "oof_predictions.csv", index=False
    )

    if importances is None or importance_features is None:
        raise RuntimeError("No folds were trained.")
    importance = pd.DataFrame(
        {"feature": importance_features, "importance": importances}
    ).sort_values("importance", ascending=False)
    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    top = importance.head(20).sort_values("importance")
    ax.barh(top["feature"], top["importance"], color="#72B7B2")
    ax.set_title("Top 20 CatBoost Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=180)
    plt.close(fig)

    results = {
        "fold_scores": fold_scores,
        "mean_fold_auc": float(np.mean(fold_scores)),
        "std_fold_auc": float(np.std(fold_scores)),
        "overall_oof_auc": overall_score,
        "iterations": iterations,
        "folds": folds,
        "feature_set": feature_set,
        "catboost_overrides": catboost_overrides or {},
        "top_features": importance.head(10).to_dict(orient="records"),
    }
    with (OUTPUT_DIR / "model_results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
    if trackio_run is not None:
        trackio_run.log(
            {
                "mean_fold_auc": results["mean_fold_auc"],
                "std_fold_auc": results["std_fold_auc"],
                "overall_oof_auc": overall_score,
            }
        )
        trackio_run.finish()
    print(json.dumps(results, indent=2))
    return results


def prepare_fold_data(
    features: pd.DataFrame,
    test_features: pd.DataFrame | None,
    y: pd.Series,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    feature_set: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[int]]:
    """Prepare fold-local frames, including leak-safe target encoding when requested."""
    fold_train = features.iloc[train_idx].copy()
    fold_valid = features.iloc[valid_idx].copy()
    fold_test = test_features.copy() if test_features is not None else None
    if feature_set == "sequence_te":
        fold_train = target_encode_training_frame(fold_train, y.iloc[train_idx])
        fold_valid = target_encode_frames(features.iloc[train_idx], y.iloc[train_idx], fold_valid)
        if fold_test is not None:
            fold_test = target_encode_frames(features.iloc[train_idx], y.iloc[train_idx], fold_test)
    categorical = fold_train.select_dtypes(include=["object", "category"]).columns.tolist()
    categorical_indices = [fold_train.columns.get_loc(column) for column in categorical]
    return fold_train, fold_valid, fold_test, categorical_indices


def fit_catboost_cv_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame | None,
    folds: int,
    iterations: int,
    feature_set: str,
    catboost_overrides: dict,
    cv_seed: int,
    run_name: str,
    output_dir: Path | None = None,
    verbose: bool = False,
) -> dict:
    """Train one CatBoost CV run and return aligned OOF/test predictions."""
    y = train[TARGET].astype(int)
    features = add_features(train.drop(columns=[TARGET, ID_COL]), feature_set=feature_set)
    test_features = None
    test_ids = None
    if test is not None:
        test_ids = test[ID_COL].copy()
        test_features = add_features(test.drop(columns=[ID_COL]), feature_set=feature_set)

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cv_seed)
    oof = np.zeros(len(train), dtype=float)
    test_prediction = np.zeros(len(test), dtype=float) if test is not None else None
    fold_scores: list[float] = []
    start_time = time.time()

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(features, y), start=1):
        fold_train, fold_valid, fold_test, categorical_indices = prepare_fold_data(
            features, test_features, y, train_idx, valid_idx, feature_set
        )
        params = get_catboost_params(
            iterations,
            random_seed=cv_seed + fold,
            overrides=catboost_overrides,
        )
        params["verbose"] = 100 if verbose else False
        model = CatBoostClassifier(**params)
        model.fit(
            fold_train,
            y.iloc[train_idx],
            cat_features=categorical_indices,
            eval_set=(fold_valid, y.iloc[valid_idx]),
            early_stopping_rounds=120,
            verbose=100 if verbose else False,
        )
        oof[valid_idx] = model.predict_proba(fold_valid)[:, 1]
        if test_prediction is not None and fold_test is not None:
            test_prediction += model.predict_proba(fold_test)[:, 1] / folds
        score = roc_auc_score(y.iloc[valid_idx], oof[valid_idx])
        fold_scores.append(float(score))
        print(f"{run_name} fold {fold} ROC-AUC: {score:.6f}")

    result = {
        "run_name": run_name,
        "fold_scores": fold_scores,
        "mean_fold_auc": float(np.mean(fold_scores)),
        "std_fold_auc": float(np.std(fold_scores)),
        "overall_oof_auc": float(roc_auc_score(y, oof)),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "folds": folds,
        "iterations": iterations,
        "feature_set": feature_set,
        "cv_seed": cv_seed,
        "catboost_overrides": catboost_overrides,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                ID_COL: train[ID_COL],
                TARGET: y,
                "oof_prediction": oof,
            }
        ).to_csv(output_dir / f"{run_name}_oof_predictions.csv", index=False)
        if test_prediction is not None and test_ids is not None:
            pd.DataFrame({ID_COL: test_ids, TARGET: test_prediction}).to_csv(
                output_dir / f"{run_name}_test_predictions.csv", index=False
            )
        with (output_dir / f"{run_name}_results.json").open("w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)

    result["oof_prediction"] = oof
    result["test_prediction"] = test_prediction
    return result


def search_blend_weights(
    y: pd.Series,
    oof_predictions: list[np.ndarray],
    samples: int = 6000,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Search deterministic OOF blend weights with random Dirichlet candidates."""
    matrix = np.column_stack(oof_predictions)
    rng = np.random.default_rng(random_state)
    candidates = [np.ones(matrix.shape[1]) / matrix.shape[1]]
    candidates.extend(np.eye(matrix.shape[1]))
    if matrix.shape[1] > 1:
        candidates.extend(rng.dirichlet(np.ones(matrix.shape[1]), size=samples))

    best_auc = -np.inf
    best_weights = candidates[0]
    for weights in candidates:
        prediction = matrix @ weights
        score = roc_auc_score(y, prediction)
        if score > best_auc:
            best_auc = score
            best_weights = weights

    equal_weights = np.ones(matrix.shape[1]) / matrix.shape[1]
    equal_auc = roc_auc_score(y, matrix @ equal_weights)
    return {
        "best_auc": float(best_auc),
        "best_weights": [float(value) for value in best_weights],
        "equal_auc": float(equal_auc),
        "equal_weights": [float(value) for value in equal_weights],
    }


def write_ensemble_outputs(
    train: pd.DataFrame,
    test: pd.DataFrame,
    run_results: list[dict],
    blend: dict,
    output_dir: Path,
    output_prefix: str,
) -> dict:
    """Persist OOF/test predictions and summary for an ensemble."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y = train[TARGET].astype(int)
    oof_matrix = np.column_stack([item["oof_prediction"] for item in run_results])
    test_matrix = np.column_stack([item["test_prediction"] for item in run_results])
    weights = np.array(blend["best_weights"], dtype=float)
    equal_weights = np.array(blend["equal_weights"], dtype=float)
    weighted_oof = oof_matrix @ weights
    weighted_test = test_matrix @ weights
    equal_oof = oof_matrix @ equal_weights
    equal_test = test_matrix @ equal_weights

    weighted_auc = float(roc_auc_score(y, weighted_oof))
    equal_auc = float(roc_auc_score(y, equal_oof))
    pd.DataFrame(
        {
            ID_COL: train[ID_COL],
            TARGET: y,
            "oof_prediction": weighted_oof,
            "equal_oof_prediction": equal_oof,
        }
    ).to_csv(output_dir / f"{output_prefix}_oof_predictions.csv", index=False)
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: weighted_test}).to_csv(
        output_dir / f"{output_prefix}_submission.csv", index=False
    )
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: equal_test}).to_csv(
        output_dir / f"{output_prefix}_equal_submission.csv", index=False
    )

    summary = {
        "output_prefix": output_prefix,
        "weighted_oof_auc": weighted_auc,
        "equal_oof_auc": equal_auc,
        "best_weights": blend["best_weights"],
        "equal_weights": blend["equal_weights"],
        "members": [
            {
                key: value
                for key, value in item.items()
                if key not in {"oof_prediction", "test_prediction"}
            }
            for item in run_results
        ],
    }
    with (output_dir / f"{output_prefix}_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def rank_average_predictions(predictions: list[np.ndarray]) -> np.ndarray:
    """Average normalized ranks across prediction vectors."""
    ranked = []
    for prediction in predictions:
        series = pd.Series(prediction)
        if len(series) <= 1:
            ranked.append(series.to_numpy(dtype=float))
        else:
            ranked.append(((series.rank(method="average") - 1) / (len(series) - 1)).to_numpy())
    return np.column_stack(ranked).mean(axis=1)


def run_seed_ensemble(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: int,
    iterations: int,
    feature_set: str,
    seeds: list[int],
    blend_samples: int,
) -> dict:
    """Train same CatBoost config with multiple seeds and blend by OOF."""
    output_dir = OUTPUT_DIR / "ensemble"
    run_results = []
    for seed in seeds:
        run_name = f"seed_{seed}"
        result = load_existing_cv_result(
            output_dir=output_dir,
            run_name=run_name,
            expected_seed=seed,
            expected_folds=folds,
            expected_iterations=iterations,
            expected_feature_set=feature_set,
        )
        if result is None:
            print(f"Running seed ensemble member: {run_name}")
            result = fit_catboost_cv_predictions(
                train=train,
                test=test,
                folds=folds,
                iterations=iterations,
                feature_set=feature_set,
                catboost_overrides=BEST_CATBOOST_PARAMS.copy(),
                cv_seed=seed,
                run_name=run_name,
                output_dir=output_dir,
            )
        else:
            print(f"Reusing existing seed ensemble member: {run_name}")
        run_results.append(result)

    blend = search_blend_weights(
        train[TARGET].astype(int),
        [item["oof_prediction"] for item in run_results],
        samples=blend_samples,
    )
    summary = write_ensemble_outputs(
        train,
        test,
        run_results,
        blend,
        output_dir=output_dir,
        output_prefix="seed_ensemble",
    )

    if summary["weighted_oof_auc"] > 0.9507740464192012 + 0.00003:
        shutil.copyfile(output_dir / "seed_ensemble_submission.csv", OUTPUT_DIR / "submission_catboost.csv")
        shutil.copyfile(output_dir / "seed_ensemble_oof_predictions.csv", OUTPUT_DIR / "oof_predictions.csv")
        with (OUTPUT_DIR / "model_results.json").open("w", encoding="utf-8") as file:
            json.dump({"ensemble": summary}, file, ensure_ascii=False, indent=2)
    return summary


def fit_catboost_full_train_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
    iterations: int,
    feature_set: str,
    catboost_overrides: dict,
    seed: int,
    run_name: str,
    output_dir: Path,
    verbose: bool = False,
) -> dict:
    """Train one CatBoost model on all training rows and predict the test set."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y = train[TARGET].astype(int)
    features = add_features(train.drop(columns=[TARGET, ID_COL]), feature_set=feature_set)
    test_features = add_features(test.drop(columns=[ID_COL]), feature_set=feature_set)
    if feature_set == "sequence_te":
        features = target_encode_training_frame(features, y)
        test_features = target_encode_frames(features, y, test_features)

    categorical = features.select_dtypes(include=["object", "category"]).columns.tolist()
    categorical_indices = [features.columns.get_loc(column) for column in categorical]
    params = get_catboost_params(
        iterations,
        random_seed=seed,
        overrides=catboost_overrides,
    )
    params["verbose"] = 100 if verbose else False
    start_time = time.time()
    model = CatBoostClassifier(**params)
    model.fit(
        features,
        y,
        cat_features=categorical_indices,
        verbose=100 if verbose else False,
    )
    test_prediction = model.predict_proba(test_features)[:, 1]
    elapsed_seconds = round(time.time() - start_time, 2)

    pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_prediction}).to_csv(
        output_dir / f"{run_name}_test_predictions.csv", index=False
    )
    result = {
        "run_name": run_name,
        "elapsed_seconds": elapsed_seconds,
        "iterations": iterations,
        "feature_set": feature_set,
        "seed": seed,
        "catboost_overrides": catboost_overrides,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "prediction_min": float(np.min(test_prediction)),
        "prediction_max": float(np.max(test_prediction)),
        "prediction_mean": float(np.mean(test_prediction)),
    }
    with (output_dir / f"{run_name}_results.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    result["test_prediction"] = test_prediction
    return result


def load_existing_full_train_result(
    output_dir: Path,
    run_name: str,
    expected_seed: int,
    expected_iterations: int,
    expected_feature_set: str,
    expected_params: dict,
) -> dict | None:
    """Load a previously saved full-train run when it matches the requested config."""
    result_path = output_dir / f"{run_name}_results.json"
    test_path = output_dir / f"{run_name}_test_predictions.csv"
    if not (result_path.exists() and test_path.exists()):
        return None
    with result_path.open("r", encoding="utf-8") as file:
        result = json.load(file)
    if (
        result.get("seed") != expected_seed
        or result.get("iterations") != expected_iterations
        or result.get("feature_set") != expected_feature_set
        or result.get("catboost_overrides") != expected_params
    ):
        return None
    test_frame = pd.read_csv(test_path)
    result["test_prediction"] = test_frame[TARGET].to_numpy(dtype=float)
    return result


def run_full_train_ensemble(
    train: pd.DataFrame,
    test: pd.DataFrame,
    iterations: int,
    feature_set: str,
    seeds: list[int],
    verbose: bool = False,
) -> dict:
    """Train full-data CatBoost models for submission-only seed ensembling."""
    output_dir = OUTPUT_DIR / "ensemble"
    output_dir.mkdir(parents=True, exist_ok=True)
    catboost_overrides = BEST_CATBOOST_PARAMS.copy()
    run_results = []
    start_time = time.time()

    for seed in seeds:
        run_name = f"full_seed_{seed}"
        result = load_existing_full_train_result(
            output_dir=output_dir,
            run_name=run_name,
            expected_seed=seed,
            expected_iterations=iterations,
            expected_feature_set=feature_set,
            expected_params=catboost_overrides,
        )
        if result is None:
            print(f"Running full-train ensemble member: {run_name}")
            result = fit_catboost_full_train_predictions(
                train=train,
                test=test,
                iterations=iterations,
                feature_set=feature_set,
                catboost_overrides=catboost_overrides,
                seed=seed,
                run_name=run_name,
                output_dir=output_dir,
                verbose=verbose,
            )
        else:
            print(f"Reusing existing full-train ensemble member: {run_name}")
        run_results.append(result)

    test_predictions = [item["test_prediction"] for item in run_results]
    mean_prediction = np.column_stack(test_predictions).mean(axis=1)
    rank_prediction = rank_average_predictions(test_predictions)
    submission_path = output_dir / "full_train_ensemble_submission.csv"
    rank_submission_path = output_dir / "full_train_rank_average_submission.csv"
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: mean_prediction}).to_csv(
        submission_path, index=False
    )
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: rank_prediction}).to_csv(
        rank_submission_path, index=False
    )
    shutil.copyfile(submission_path, OUTPUT_DIR / "submission_catboost.csv")

    summary = {
        "output_prefix": "full_train_ensemble",
        "submission_path": str(submission_path.relative_to(ROOT)),
        "rank_average_submission_path": str(rank_submission_path.relative_to(ROOT)),
        "copied_to": str((OUTPUT_DIR / "submission_catboost.csv").relative_to(ROOT)),
        "seeds": seeds,
        "iterations": iterations,
        "feature_set": feature_set,
        "catboost_overrides": catboost_overrides,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "mean_prediction_min": float(np.min(mean_prediction)),
        "mean_prediction_max": float(np.max(mean_prediction)),
        "mean_prediction_mean": float(np.mean(mean_prediction)),
        "rank_prediction_min": float(np.min(rank_prediction)),
        "rank_prediction_max": float(np.max(rank_prediction)),
        "rank_prediction_mean": float(np.mean(rank_prediction)),
        "members": [
            {
                key: value
                for key, value in item.items()
                if key != "test_prediction"
            }
            for item in run_results
        ],
    }
    with (output_dir / "full_train_ensemble_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def load_existing_cv_result(
    output_dir: Path,
    run_name: str,
    expected_seed: int,
    expected_folds: int,
    expected_iterations: int,
    expected_feature_set: str,
) -> dict | None:
    """Load a previously saved CV run when it matches the requested config."""
    result_path = output_dir / f"{run_name}_results.json"
    oof_path = output_dir / f"{run_name}_oof_predictions.csv"
    test_path = output_dir / f"{run_name}_test_predictions.csv"
    if not (result_path.exists() and oof_path.exists() and test_path.exists()):
        return None
    with result_path.open("r", encoding="utf-8") as file:
        result = json.load(file)
    if (
        result.get("cv_seed") != expected_seed
        or result.get("folds") != expected_folds
        or result.get("iterations") != expected_iterations
        or result.get("feature_set") != expected_feature_set
    ):
        return None
    oof_frame = pd.read_csv(oof_path)
    test_frame = pd.read_csv(test_path)
    result["oof_prediction"] = oof_frame["oof_prediction"].to_numpy(dtype=float)
    result["test_prediction"] = test_frame[TARGET].to_numpy(dtype=float)
    return result


def run_param_ensemble(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: int,
    iterations: int,
    feature_set: str,
    sample_size: int,
    sample_iterations: int,
    top_n: int,
    cv_seed: int,
    blend_samples: int,
) -> dict:
    """Screen nearby CatBoost configs, fully train top configs, and blend them."""
    output_dir = OUTPUT_DIR / "ensemble"
    output_dir.mkdir(parents=True, exist_ok=True)
    screening_train = train
    if sample_size and sample_size < len(train):
        screening_train, _ = train_test_split(
            train,
            train_size=sample_size,
            stratify=train[TARGET].astype(int),
            random_state=RANDOM_STATE,
        )
        screening_train = screening_train.reset_index(drop=True)

    screening_results = []
    for candidate in ENSEMBLE_PARAM_CANDIDATES:
        print(f"Screening param candidate: {candidate['name']}")
        result = evaluate_cv(
            screening_train,
            folds=folds,
            iterations=sample_iterations,
            feature_set=feature_set,
            catboost_overrides=candidate["params"],
            run_name=f"screen_{candidate['name']}",
        )
        result["candidate_name"] = candidate["name"]
        screening_results.append(result)

    screening_frame = pd.DataFrame(
        [
            {
                **{
                    key: value
                    for key, value in item.items()
                    if key not in {"fold_scores", "catboost_overrides"}
                },
                **item["catboost_overrides"],
            }
            for item in screening_results
        ]
    ).sort_values("overall_oof_auc", ascending=False)
    screening_frame.to_csv(output_dir / "param_screening_results.csv", index=False)
    selected_names = set(screening_frame.head(top_n)["candidate_name"].tolist())
    selected = [item for item in ENSEMBLE_PARAM_CANDIDATES if item["name"] in selected_names]

    run_results = []
    for candidate in selected:
        run_name = f"param_{candidate['name']}"
        print(f"Running full param ensemble member: {run_name}")
        result = fit_catboost_cv_predictions(
            train=train,
            test=test,
            folds=folds,
            iterations=iterations,
            feature_set=feature_set,
            catboost_overrides=candidate["params"],
            cv_seed=cv_seed,
            run_name=run_name,
            output_dir=output_dir,
        )
        result["candidate_name"] = candidate["name"]
        run_results.append(result)

    blend = search_blend_weights(
        train[TARGET].astype(int),
        [item["oof_prediction"] for item in run_results],
        samples=blend_samples,
    )
    summary = write_ensemble_outputs(
        train,
        test,
        run_results,
        blend,
        output_dir=output_dir,
        output_prefix="param_ensemble",
    )
    summary["screening_results"] = screening_results
    with (output_dir / "param_ensemble_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def group_validation(
    train: pd.DataFrame,
    group_mode: str,
    folds: int,
    iterations: int,
    feature_set: str,
    catboost_overrides: dict,
) -> dict:
    """Evaluate robustness with Race/Driver GroupKFold or leave-one-Year-out validation."""
    y = train[TARGET].astype(int)
    features = add_features(train.drop(columns=[TARGET, ID_COL]), feature_set=feature_set)
    oof = np.zeros(len(train), dtype=float)
    fold_scores: list[float] = []
    fold_descriptions = []
    start_time = time.time()

    if group_mode in {"race", "driver"}:
        group_col = "Race" if group_mode == "race" else "Driver"
        groups = train[group_col]
        splitter = GroupKFold(n_splits=folds)
        splits = splitter.split(features, y, groups=groups)
        fold_labels = [f"{group_col} GroupKFold fold {idx}" for idx in range(1, folds + 1)]
    elif group_mode == "year":
        years = sorted(train["Year"].unique().tolist())
        splits = []
        fold_labels = []
        for year in years:
            valid_idx = train.index[train["Year"] == year].to_numpy()
            train_idx = train.index[train["Year"] != year].to_numpy()
            if len(valid_idx) and len(train_idx):
                splits.append((train_idx, valid_idx))
                fold_labels.append(f"holdout Year {year}")
    else:
        raise ValueError(f"Unknown group validation mode: {group_mode}")

    for fold, ((train_idx, valid_idx), label) in enumerate(zip(splits, fold_labels), start=1):
        fold_train, fold_valid, _, categorical_indices = prepare_fold_data(
            features, None, y, train_idx, valid_idx, feature_set
        )
        model = CatBoostClassifier(
            **get_catboost_params(
                iterations,
                random_seed=RANDOM_STATE + fold,
                overrides=catboost_overrides,
            )
        )
        model.fit(
            fold_train,
            y.iloc[train_idx],
            cat_features=categorical_indices,
            eval_set=(fold_valid, y.iloc[valid_idx]),
            early_stopping_rounds=120,
            verbose=False,
        )
        oof[valid_idx] = model.predict_proba(fold_valid)[:, 1]
        score = roc_auc_score(y.iloc[valid_idx], oof[valid_idx])
        fold_scores.append(float(score))
        fold_descriptions.append({"fold": fold, "label": label, "auc": float(score)})
        print(f"{label} ROC-AUC: {score:.6f}")

    evaluated_mask = oof > 0
    overall_auc = float(roc_auc_score(y[evaluated_mask], oof[evaluated_mask]))
    result = {
        "group_mode": group_mode,
        "fold_scores": fold_scores,
        "fold_descriptions": fold_descriptions,
        "mean_fold_auc": float(np.mean(fold_scores)),
        "std_fold_auc": float(np.std(fold_scores)),
        "overall_oof_auc": overall_auc,
        "evaluated_rows": int(evaluated_mask.sum()),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "iterations": iterations,
        "feature_set": feature_set,
        "catboost_overrides": catboost_overrides,
    }
    output_dir = OUTPUT_DIR / "robustness"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"group_validation_{group_mode}.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    return result


def evaluate_cv(
    train: pd.DataFrame,
    folds: int,
    iterations: int,
    feature_set: str,
    catboost_overrides: dict | None = None,
    run_name: str = "trial",
    use_trackio: bool = False,
) -> dict:
    """Evaluate one parameter set with stratified CV without saving models."""
    y = train[TARGET].astype(int)
    features = add_features(train.drop(columns=[TARGET, ID_COL]), feature_set=feature_set)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(train), dtype=float)
    fold_scores: list[float] = []
    start_time = time.time()
    trackio_run = maybe_start_trackio(
        "f1-pit-stop-catboost",
        run_name,
        {
            "folds": folds,
            "iterations": iterations,
            "feature_set": feature_set,
            **(catboost_overrides or {}),
        },
        enabled=use_trackio,
    )

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(features, y), start=1):
        fold_train = features.iloc[train_idx].copy()
        fold_valid = features.iloc[valid_idx].copy()
        if feature_set == "sequence_te":
            fold_train = target_encode_training_frame(fold_train, y.iloc[train_idx])
            fold_valid = target_encode_frames(
                features.iloc[train_idx], y.iloc[train_idx], fold_valid
            )
        categorical = fold_train.select_dtypes(include=["object", "category"]).columns.tolist()
        categorical_indices = [fold_train.columns.get_loc(column) for column in categorical]
        params = get_catboost_params(iterations, RANDOM_STATE + fold, catboost_overrides)
        params["verbose"] = False
        model = CatBoostClassifier(**params)
        model.fit(
            fold_train,
            y.iloc[train_idx],
            cat_features=categorical_indices,
            eval_set=(fold_valid, y.iloc[valid_idx]),
            early_stopping_rounds=120,
            verbose=False,
        )
        oof[valid_idx] = model.predict_proba(fold_valid)[:, 1]
        score = roc_auc_score(y.iloc[valid_idx], oof[valid_idx])
        fold_scores.append(float(score))
        print(f"{run_name} fold {fold} ROC-AUC: {score:.6f}")
        if trackio_run is not None:
            trackio_run.log({"fold_auc": score, "fold": fold})

    result = {
        "run_name": run_name,
        "fold_scores": fold_scores,
        "mean_fold_auc": float(np.mean(fold_scores)),
        "std_fold_auc": float(np.std(fold_scores)),
        "overall_oof_auc": float(roc_auc_score(y, oof)),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "folds": folds,
        "iterations": iterations,
        "feature_set": feature_set,
        "catboost_overrides": catboost_overrides or {},
    }
    if trackio_run is not None:
        trackio_run.log(
            {
                "mean_fold_auc": result["mean_fold_auc"],
                "std_fold_auc": result["std_fold_auc"],
                "overall_oof_auc": result["overall_oof_auc"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
        )
        trackio_run.finish()
    return result


def tune_model(
    train: pd.DataFrame,
    folds: int,
    iterations: int,
    trials: int,
    sample_size: int | None,
    feature_set: str,
    use_trackio: bool,
) -> dict:
    """Run a compact CatBoost hyperparameter search and persist all scores."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tuning_train = train
    if sample_size and sample_size < len(train):
        tuning_train, _ = train_test_split(
            train,
            train_size=sample_size,
            stratify=train[TARGET].astype(int),
            random_state=RANDOM_STATE,
        )
        tuning_train = tuning_train.reset_index(drop=True)

    baseline = BEST_CATBOOST_PARAMS.copy()
    curated = [
        baseline,
        {
            "learning_rate": 0.055,
            "depth": 8,
            "l2_leaf_reg": 7,
            "random_strength": 0.3,
            "rsm": 0.95,
            "border_count": 254,
        },
        {
            "learning_rate": 0.08,
            "depth": 8,
            "l2_leaf_reg": 7,
            "random_strength": 0.2,
            "bootstrap_type": "Bayesian",
            "bagging_temperature": 0.25,
            "border_count": 254,
        },
        {
            "learning_rate": 0.06,
            "depth": 9,
            "l2_leaf_reg": 10,
            "random_strength": 0.4,
            "rsm": 0.95,
            "border_count": 254,
        },
        {
            "learning_rate": 0.045,
            "depth": 9,
            "l2_leaf_reg": 7,
            "random_strength": 0.3,
            "rsm": 0.95,
            "border_count": 254,
        },
        {
            "learning_rate": 0.065,
            "depth": 8,
            "l2_leaf_reg": 3,
            "random_strength": 0.8,
            "rsm": 0.95,
            "border_count": 254,
        },
    ]
    search_space = {
        "learning_rate": [0.035, 0.045, 0.055, 0.07, 0.085, 0.1],
        "depth": [6, 7, 8, 9, 10],
        "l2_leaf_reg": [2, 3, 5, 7, 10, 15],
        "random_strength": [0.1, 0.3, 0.5, 0.8, 1.2],
        "rsm": [0.75, 0.85, 0.95, 1.0],
        "border_count": [128, 254],
        "min_data_in_leaf": [1, 5, 15, 30],
        "bootstrap_type": ["Bayesian"],
        "bagging_temperature": [0.0, 0.25, 0.5, 1.0],
    }
    sampled = list(
        ParameterSampler(
            search_space,
            n_iter=max(trials - len(curated), 0),
            random_state=RANDOM_STATE,
        )
    )
    candidates = (curated + sampled)[:trials]
    results = []
    for idx, params in enumerate(candidates, start=1):
        run_name = f"tune_{idx:02d}"
        print(f"Running {run_name}: {params}")
        result = evaluate_cv(
            tuning_train,
            folds=folds,
            iterations=iterations,
            feature_set=feature_set,
            catboost_overrides=params,
            run_name=run_name,
            use_trackio=use_trackio,
        )
        results.append(result)
        flat = {
            **{k: v for k, v in result.items() if k not in {"fold_scores", "catboost_overrides"}},
            **result["catboost_overrides"],
        }
        pd.DataFrame([{**r, **r["catboost_overrides"]} for r in results]).drop(
            columns=["catboost_overrides"], errors="ignore"
        ).sort_values("overall_oof_auc", ascending=False).to_csv(
            OUTPUT_DIR / "tuning_results.csv", index=False
        )
        best_so_far = max(results, key=lambda item: item["overall_oof_auc"])
        with (OUTPUT_DIR / "tuning_results.json").open("w", encoding="utf-8") as file:
            json.dump(
                {"best": best_so_far, "results": results},
                file,
                ensure_ascii=False,
                indent=2,
            )
        print(json.dumps(flat, indent=2))

    best = max(results, key=lambda item: item["overall_oof_auc"])
    with (OUTPUT_DIR / "tuning_results.json").open("w", encoding="utf-8") as file:
        json.dump({"best": best, "results": results}, file, ensure_ascii=False, indent=2)
    return best


def compare_feature_sets(
    train: pd.DataFrame,
    feature_sets: list[str],
    folds: int,
    iterations: int,
    sample_size: int | None,
    catboost_overrides: dict,
    use_trackio: bool,
) -> pd.DataFrame:
    """Compare feature families on the same stratified sample."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    compare_train = train
    if sample_size and sample_size < len(train):
        compare_train, _ = train_test_split(
            train,
            train_size=sample_size,
            stratify=train[TARGET].astype(int),
            random_state=RANDOM_STATE,
        )
        compare_train = compare_train.reset_index(drop=True)

    results = []
    for feature_set in feature_sets:
        print(f"Comparing feature set: {feature_set}")
        result = evaluate_cv(
            compare_train,
            folds=folds,
            iterations=iterations,
            feature_set=feature_set,
            catboost_overrides=catboost_overrides,
            run_name=f"features_{feature_set}",
            use_trackio=use_trackio,
        )
        results.append(result)
        pd.DataFrame(
            [
                {
                    **{
                        key: value
                        for key, value in item.items()
                        if key not in {"fold_scores", "catboost_overrides"}
                    },
                    **item["catboost_overrides"],
                }
                for item in results
            ]
        ).sort_values("overall_oof_auc", ascending=False).to_csv(
            OUTPUT_DIR / "feature_set_results.csv", index=False
        )

    return pd.DataFrame(results).sort_values("overall_oof_auc", ascending=False)


def load_best_tuning_params() -> dict:
    """Load the best CatBoost override dictionary from the latest tuning run."""
    path = OUTPUT_DIR / "tuning_results.json"
    if not path.exists():
        return BEST_CATBOOST_PARAMS.copy()
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return data["best"]["catboost_overrides"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--eda-only", action="store_true")
    parser.add_argument(
        "--feature-set",
        choices=["base", "extended", "sequence", "sequence_te"],
        default="extended",
    )
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--tune-sample", type=int, default=120000)
    parser.add_argument("--use-trackio", action="store_true")
    parser.add_argument("--best-from-tuning", action="store_true")
    parser.add_argument("--use-best-params", action="store_true")
    parser.add_argument("--catboost-params-json", type=str, default=None)
    parser.add_argument("--compare-feature-sets", action="store_true")
    parser.add_argument(
        "--feature-sets",
        type=str,
        default="extended,sequence,sequence_te",
        help="Comma-separated feature sets for --compare-feature-sets.",
    )
    parser.add_argument("--seed-ensemble", action="store_true")
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(seed) for seed in ENSEMBLE_SEEDS),
        help="Comma-separated CV/model seeds for --seed-ensemble.",
    )
    parser.add_argument("--param-ensemble", action="store_true")
    parser.add_argument("--param-top-n", type=int, default=2)
    parser.add_argument("--param-screen-sample", type=int, default=120000)
    parser.add_argument("--param-screen-iterations", type=int, default=450)
    parser.add_argument("--param-cv-seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--blend-samples", type=int, default=6000)
    parser.add_argument("--full-train-ensemble", action="store_true")
    parser.add_argument(
        "--verbose-train",
        action="store_true",
        help="Print CatBoost progress for long ensemble runs.",
    )
    parser.add_argument(
        "--group-validation",
        choices=["race", "driver", "year"],
        default=None,
        help="Run robustness validation instead of producing a submission.",
    )
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    summary = save_eda(train)
    print(json.dumps(summary, indent=2))
    if args.eda_only:
        return
    if args.tune:
        best = tune_model(
            train,
            folds=args.folds,
            iterations=args.iterations,
            trials=args.trials,
            sample_size=args.tune_sample,
            feature_set=args.feature_set,
            use_trackio=args.use_trackio,
        )
        print("Best tuning result:")
        print(json.dumps(best, ensure_ascii=False, indent=2))
        return
    catboost_overrides = None
    if args.use_best_params:
        catboost_overrides = BEST_CATBOOST_PARAMS.copy()
    if args.best_from_tuning:
        catboost_overrides = load_best_tuning_params()
    if args.catboost_params_json:
        catboost_overrides = json.loads(args.catboost_params_json)
    if args.compare_feature_sets:
        results = compare_feature_sets(
            train,
            feature_sets=[item.strip() for item in args.feature_sets.split(",") if item.strip()],
            folds=args.folds,
            iterations=args.iterations,
            sample_size=args.tune_sample,
            catboost_overrides=catboost_overrides or BEST_CATBOOST_PARAMS.copy(),
            use_trackio=args.use_trackio,
        )
        print(results.to_string(index=False))
        return
    if args.seed_ensemble:
        summary = run_seed_ensemble(
            train=train,
            test=test,
            folds=args.folds,
            iterations=args.iterations,
            feature_set=args.feature_set,
            seeds=parse_int_list(args.seeds),
            blend_samples=args.blend_samples,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if args.full_train_ensemble:
        summary = run_full_train_ensemble(
            train=train,
            test=test,
            iterations=args.iterations,
            feature_set=args.feature_set,
            seeds=parse_int_list(args.seeds),
            verbose=args.verbose_train,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if args.param_ensemble:
        summary = run_param_ensemble(
            train=train,
            test=test,
            folds=args.folds,
            iterations=args.iterations,
            feature_set=args.feature_set,
            sample_size=args.param_screen_sample,
            sample_iterations=args.param_screen_iterations,
            top_n=args.param_top_n,
            cv_seed=args.param_cv_seed,
            blend_samples=args.blend_samples,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if args.group_validation:
        result = group_validation(
            train=train,
            group_mode=args.group_validation,
            folds=args.folds,
            iterations=args.iterations,
            feature_set=args.feature_set,
            catboost_overrides=catboost_overrides or BEST_CATBOOST_PARAMS.copy(),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    train_model(
        train,
        test,
        folds=args.folds,
        iterations=args.iterations,
        feature_set=args.feature_set,
        catboost_overrides=catboost_overrides,
        run_name="final_catboost",
        use_trackio=args.use_trackio,
    )


if __name__ == "__main__":
    main()
