"""End-to-end solution for Kaggle Playground Series S6E5."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
import zipfile
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, ParameterSampler, StratifiedKFold, train_test_split
except ImportError:  # Allows --help and --download-data before installing requirements.
    np = None
    pd = None
    HistGradientBoostingClassifier = None
    LogisticRegression = None
    roc_auc_score = None
    GroupKFold = None
    ParameterSampler = None
    StratifiedKFold = None
    train_test_split = None

if pd is not None:
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("KAGGLE_CONFIG_DIR", str(ROOT / ".kaggle"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
TARGET = "PitNextLap"
ID_COL = "id"
RANDOM_STATE = 42
COMPETITION = "playground-series-s6e5"
TRACKIO_PROJECT = "f1-pit-stop-leaderboard-v2"
CURRENT_ENSEMBLE_OOF_AUC = 0.951856
PROMOTION_MARGIN = 0.0003
MODEL_GATE_MARGIN = 0.0015
LOW_AUC_ALERT = CURRENT_ENSEMBLE_OOF_AUC - 0.001
FOLD_STD_ALERT = 0.003
PREDICTION_STD_ALERT = 1e-4
TARGET_RATE_DRIFT_ALERT = 0.35
AGGRESSIVE_PROMOTION_THRESHOLD = CURRENT_ENSEMBLE_OOF_AUC + PROMOTION_MARGIN
AGGRESSIVE_V4_OUTPUT_PREFIX = "aggressive_v4"
AGGRESSIVE_V4_PROMOTION_THRESHOLD = AGGRESSIVE_PROMOTION_THRESHOLD
AGGRESSIVE_V5_OUTPUT_PREFIX = "aggressive_v5"
AGGRESSIVE_V5_BASELINE_OOF_AUC = 0.9525041640622397
AGGRESSIVE_V5_PROMOTION_MARGIN = 0.0002
AGGRESSIVE_V5_PROMOTION_THRESHOLD = AGGRESSIVE_V5_BASELINE_OOF_AUC + AGGRESSIVE_V5_PROMOTION_MARGIN
AGGRESSIVE_DIVERSITY_MEMBER_FLOOR = CURRENT_ENSEMBLE_OOF_AUC - MODEL_GATE_MARGIN
AGGRESSIVE_CORRELATION_PRUNE_THRESHOLD = 0.9997
ADV_SAMPLE_WEIGHT_CLIP = (0.25, 4.0)
ALL_FEATURE_SETS = {
    "base",
    "extended",
    "sequence",
    "sequence_te",
    "leaderboard_v2",
    "extended_stats",
    "stint_history_v3",
    "extended_v5_compact",
}
EXPECTED_TRAIN_COLUMNS = [
    ID_COL,
    "Driver",
    "Race",
    "Year",
    "PitStop",
    "LapNumber",
    "Stint",
    "Compound",
    "TyreLife",
    "LapTime (s)",
    "LapTime_Delta",
    "Cumulative_Degradation",
    "RaceProgress",
    "Position",
    "Position_Change",
    TARGET,
]
EXPECTED_TEST_COLUMNS = [column for column in EXPECTED_TRAIN_COLUMNS if column != TARGET]
BEST_CATBOOST_PARAMS = {
    "learning_rate": 0.06,
    "depth": 9,
    "l2_leaf_reg": 10,
    "random_strength": 0.4,
    "rsm": 0.95,
    "border_count": 254,
}
ENSEMBLE_SEEDS = [42, 2024, 3407, 777, 10086]
LEADERBOARD_SEEDS = [42, 2024, 3407, 777, 10086, 17, 29, 73]
MODEL_ALIASES = {"cat": "catboost", "cb": "catboost", "lgb": "lgbm", "lightgbm": "lgbm"}
CATBOOST_SEARCH_CANDIDATES = [
    BEST_CATBOOST_PARAMS,
    {**BEST_CATBOOST_PARAMS, "learning_rate": 0.05, "depth": 10, "l2_leaf_reg": 15},
    {**BEST_CATBOOST_PARAMS, "learning_rate": 0.055, "l2_leaf_reg": 12},
    {**BEST_CATBOOST_PARAMS, "learning_rate": 0.065, "depth": 8, "l2_leaf_reg": 7},
    {
        **BEST_CATBOOST_PARAMS,
        "learning_rate": 0.08,
        "depth": 8,
        "l2_leaf_reg": 7,
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.25,
    },
]
LGBM_SEARCH_CANDIDATES = [
    {
        "learning_rate": 0.035,
        "num_leaves": 96,
        "max_depth": -1,
        "min_child_samples": 80,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.1,
        "reg_lambda": 8.0,
    },
    {
        "learning_rate": 0.025,
        "num_leaves": 128,
        "max_depth": -1,
        "min_child_samples": 120,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.3,
        "reg_lambda": 12.0,
    },
    {
        "learning_rate": 0.045,
        "num_leaves": 64,
        "max_depth": 8,
        "min_child_samples": 60,
        "subsample": 0.95,
        "colsample_bytree": 0.95,
        "reg_alpha": 0.0,
        "reg_lambda": 6.0,
    },
]
XGB_SEARCH_CANDIDATES = [
    {
        "learning_rate": 0.035,
        "max_depth": 6,
        "min_child_weight": 8,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.05,
        "reg_lambda": 8.0,
    },
    {
        "learning_rate": 0.025,
        "max_depth": 7,
        "min_child_weight": 12,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 10.0,
    },
    {
        "learning_rate": 0.045,
        "max_depth": 5,
        "min_child_weight": 6,
        "subsample": 0.95,
        "colsample_bytree": 0.95,
        "reg_alpha": 0.0,
        "reg_lambda": 6.0,
    },
]
CATBOOST_V5_ANCHOR_PARAMS = {
    "learning_rate": 0.08,
    "depth": 8,
    "l2_leaf_reg": 7,
    "random_strength": 0.4,
    "border_count": 254,
    "bootstrap_type": "Bayesian",
    "bagging_temperature": 0.25,
}
CATBOOST_V5_SEARCH_SPACE = {
    "learning_rate": [0.055, 0.065, 0.075, 0.085],
    "depth": [7, 8, 9],
    "l2_leaf_reg": [5, 7, 9, 11],
    "random_strength": [0.2, 0.4, 0.7],
    "border_count": [128, 254],
    "bootstrap_type": ["Bayesian"],
    "bagging_temperature": [0.15, 0.25, 0.4],
}
CATBOOST_V5_CURATED_CANDIDATES = [
    CATBOOST_V5_ANCHOR_PARAMS,
    {**CATBOOST_V5_ANCHOR_PARAMS, "learning_rate": 0.075, "l2_leaf_reg": 9},
    {**CATBOOST_V5_ANCHOR_PARAMS, "learning_rate": 0.065, "depth": 9, "l2_leaf_reg": 11},
    {**CATBOOST_V5_ANCHOR_PARAMS, "learning_rate": 0.085, "depth": 7, "random_strength": 0.2},
    {**CATBOOST_V5_ANCHOR_PARAMS, "bagging_temperature": 0.4, "random_strength": 0.7},
]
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


def require_module(module_name: str, package_name: str | None = None):
    """Import an optional dependency with an actionable install hint."""
    try:
        return __import__(module_name)
    except ImportError as exc:
        install_name = package_name or module_name
        raise RuntimeError(
            f"Missing optional dependency '{install_name}'. "
            f"Install it with: python -m pip install {install_name}"
        ) from exc


def require_core_dependencies() -> None:
    if any(
        item is None
        for item in (np, pd, roc_auc_score, GroupKFold, ParameterSampler, StratifiedKFold, train_test_split)
    ):
        raise RuntimeError(
            "Missing core scientific dependencies. Install them with: "
            "python -m pip install -r requirements.txt"
        )


def get_catboost_classifier():
    module = require_module("catboost", "catboost")
    return module.CatBoostClassifier


def get_lightgbm_classifier():
    module = require_module("lightgbm", "lightgbm")
    return module.LGBMClassifier


def get_xgboost_classifier():
    module = require_module("xgboost", "xgboost")
    return module.XGBClassifier


def get_plotting_modules():
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:
        raise RuntimeError(
            "Missing plotting dependencies. Install them with: "
            "python -m pip install matplotlib seaborn"
        ) from exc
    return plt, sns


def normalize_model_list(text: str) -> list[str]:
    models = []
    for raw in text.split(","):
        item = raw.strip().lower()
        if not item:
            continue
        item = MODEL_ALIASES.get(item, item)
        if item not in {"catboost", "lgbm", "xgb"}:
            raise ValueError(f"Unsupported model '{raw}'. Use catboost,lgbm,xgb.")
        if item not in models:
            models.append(item)
    if not models:
        raise ValueError("At least one model must be selected.")
    return models


def parse_feature_set_list(text: str) -> list[str]:
    feature_sets = []
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        if item not in ALL_FEATURE_SETS:
            raise ValueError(f"Unsupported feature set '{item}'. Use one of: {sorted(ALL_FEATURE_SETS)}.")
        if item not in feature_sets:
            feature_sets.append(item)
    if not feature_sets:
        raise ValueError("At least one feature set is required.")
    return feature_sets


def truncate_text(text: str, limit: int = 1200) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "... [truncated]"


def apply_gpu_params(model_type: str, params: dict, use_gpu: bool, gpu_devices: str) -> dict:
    """Return model params with explicit GPU settings when requested."""
    updated = dict(params)
    if not use_gpu:
        return updated
    if model_type == "catboost":
        # CatBoost GPU classification does not support rsm outside pairwise modes.
        updated.pop("rsm", None)
        updated.update({"task_type": "GPU", "devices": gpu_devices})
    elif model_type == "lgbm":
        updated.update({"device_type": "gpu"})
    elif model_type == "xgb":
        updated.update({"tree_method": "hist", "device": "cuda"})
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    return updated


def run_nvidia_smi_check(timeout: int = 15) -> dict:
    """Return a compact nvidia-smi status report."""
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": truncate_text(result.stdout),
            "stderr": truncate_text(result.stderr),
        }
    except FileNotFoundError as exc:
        return {"ok": False, "returncode": None, "stdout": "", "stderr": str(exc)}
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": None,
            "stdout": truncate_text(exc.stdout if isinstance(exc.stdout, str) else ""),
            "stderr": f"nvidia-smi timed out after {timeout}s",
        }


def run_gpu_library_smoke(model_type: str, gpu_devices: str) -> dict:
    """Fit a tiny model on GPU to catch missing CUDA/OpenCL support before long runs."""
    x = np.array(
        [
            [0.0, 1.0],
            [1.0, 0.0],
            [0.2, 0.8],
            [0.8, 0.2],
            [0.4, 0.6],
            [0.6, 0.4],
        ],
        dtype=float,
    )
    y = np.array([0, 1, 0, 1, 0, 1], dtype=int)
    try:
        if model_type == "catboost":
            model = get_catboost_classifier()(
                iterations=2,
                learning_rate=0.1,
                depth=2,
                loss_function="Logloss",
                eval_metric="AUC",
                random_seed=RANDOM_STATE,
                allow_writing_files=False,
                verbose=False,
                task_type="GPU",
                devices=gpu_devices,
            )
            model.fit(x, y, verbose=False)
        elif model_type == "lgbm":
            model = get_lightgbm_classifier()(
                n_estimators=2,
                learning_rate=0.1,
                objective="binary",
                metric="auc",
                random_state=RANDOM_STATE,
                verbosity=-1,
                device_type="gpu",
            )
            model.fit(x, y)
        elif model_type == "xgb":
            model = get_xgboost_classifier()(
                n_estimators=2,
                learning_rate=0.1,
                max_depth=2,
                objective="binary:logistic",
                eval_metric="auc",
                random_state=RANDOM_STATE,
                tree_method="hist",
                device="cuda",
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(x, y, verbose=False)
            warning_text = "\n".join(str(item.message) for item in caught)
            fallback_markers = ("No visible GPU", "not compiled with CUDA", "device is changed to CPU")
            if any(marker.lower() in warning_text.lower() for marker in fallback_markers):
                raise RuntimeError(warning_text)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        return {"ok": True, "error": ""}
    except Exception as exc:
        return {"ok": False, "error": truncate_text(str(exc))}


def check_gpu_readiness(models: list[str], gpu_devices: str, require_gpu: bool) -> dict:
    """Check GPU visibility and selected library GPU backends."""
    nvidia = run_nvidia_smi_check()
    library_checks = {}
    if nvidia["ok"]:
        for model_type in models:
            library_checks[model_type] = run_gpu_library_smoke(model_type, gpu_devices)
    else:
        for model_type in models:
            library_checks[model_type] = {
                "ok": False,
                "error": "skipped because nvidia-smi failed",
            }
    ok = nvidia["ok"] and all(item["ok"] for item in library_checks.values())
    report = {
        "status": "ok" if ok else "failed",
        "require_gpu": require_gpu,
        "gpu_devices": gpu_devices,
        "nvidia_smi": nvidia,
        "library_checks": library_checks,
    }
    if require_gpu and not ok:
        report["message"] = "GPU preflight failed and --require-gpu is set; not starting training."
    return report


def categorical_columns(frame: pd.DataFrame) -> list[str]:
    """Return string/object/category columns without warning-prone select_dtypes."""
    return [
        column
        for column, dtype in frame.dtypes.items()
        if pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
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

    if feature_set in {
        "extended",
        "sequence",
        "sequence_te",
        "leaderboard_v2",
        "extended_stats",
        "stint_history_v3",
        "extended_v5_compact",
    }:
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

    if feature_set == "extended_v5_compact":
        stint = data["Stint"].replace(0, np.nan)
        estimated_laps = data["EstimatedRaceLaps"].replace(0, np.nan)
        data["TyreLifePerStint"] = data["TyreLife"] / stint
        data["PitStopPerStintPlusOne"] = data["PitStop"] / (data["Stint"] + 1).replace(0, np.nan)
        data["LapSinceTyreStart"] = data["LapNumber"] - data["TyreLife"]
        data["EstimatedStintStartLap"] = data["LapNumber"] - data["TyreLife"] + 1
        data["StintLapPctOfRace"] = data["TyreLife"] / estimated_laps
        data["RemainingToTyreLifeRatio"] = data["LapsRemaining"] / (data["TyreLife"] + 1)
        data["PositionChangePerTyreLap"] = data["Position_Change"] / tyre_life
        data["LapTimeDeltaPerTyreLapCompact"] = data["LapTime_Delta"] / (data["TyreLife"] + 1)
        data["DegradationPerRaceProgress"] = data["Cumulative_Degradation"] / progress
        data["RaceYearCompound_Stint"] = data["Race_Year_Compound"] + "_" + data["Stint"].astype(str)

    if feature_set in {"sequence", "sequence_te"}:
        data = add_sequence_features(data)
    if feature_set == "leaderboard_v2":
        data = add_leaderboard_sequence_features(data)
    if feature_set == "stint_history_v3":
        data = add_stint_history_v3_features(data)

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

    return ordered.sort_index().copy()


def add_leaderboard_sequence_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add leak-safe history features for the stronger leaderboard_v2 feature set."""
    ordered = data.sort_values(["Driver", "Race", "Year", "Stint", "LapNumber", "TyreLife"]).copy()
    grouped = ordered.groupby(["Driver", "Race", "Year", "Stint"], sort=False)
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
        shifted = grouped[column].shift(1)
        ordered[f"{column}_prev"] = shifted
        ordered[f"{column}_delta_prev"] = ordered[column] - shifted
        for lag in (2, 3, 5):
            ordered[f"{column}_lag{lag}"] = grouped[column].shift(lag)

    rolling_cols = ["LapTime_Delta", "LapTime (s)", "Position_Change", "Cumulative_Degradation"]
    for column in rolling_cols:
        shifted = grouped[column].shift(1)
        for window in (3, 5, 8):
            rolling = shifted.groupby(
                [ordered["Driver"], ordered["Race"], ordered["Year"], ordered["Stint"]],
                sort=False,
            ).rolling(window=window, min_periods=1)
            ordered[f"{column}_roll{window}_mean"] = rolling.mean().reset_index(level=[0, 1, 2, 3], drop=True)
            ordered[f"{column}_roll{window}_min"] = rolling.min().reset_index(level=[0, 1, 2, 3], drop=True)
            ordered[f"{column}_roll{window}_max"] = rolling.max().reset_index(level=[0, 1, 2, 3], drop=True)
            ordered[f"{column}_roll{window}_std"] = rolling.std().reset_index(level=[0, 1, 2, 3], drop=True)

    ordered["LapTime_Delta_vs_roll5"] = ordered["LapTime_Delta"] - ordered["LapTime_Delta_roll5_mean"]
    ordered["LapTime_vs_roll5"] = ordered["LapTime (s)"] - ordered["LapTime (s)_roll5_mean"]
    ordered["Degradation_slope5"] = (
        ordered["Cumulative_Degradation"] - ordered["Cumulative_Degradation_lag5"]
    ) / 5
    ordered["Position_trend5"] = ordered["Position"] - ordered["Position_lag5"]
    ordered["TyreLife_since_lag5"] = ordered["TyreLife"] - ordered["TyreLife_lag5"]
    return ordered.sort_index().copy()


def add_stint_history_v3_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add a richer shift-only stint history feature family for aggressive_v4."""
    ordered = data.sort_values(["Driver", "Race", "Year", "Stint", "LapNumber", "TyreLife"]).copy()
    group_cols = ["Driver", "Race", "Year", "Stint"]
    grouped = ordered.groupby(group_cols, sort=False)
    ordered["LapIndexInStint"] = grouped.cumcount() + 1
    ordered["TyreLifeDeltaLap"] = ordered["TyreLife"] - ordered["LapIndexInStint"]
    ordered["RaceLapWithinDriverPct"] = (
        ordered.groupby(["Driver", "Race", "Year"], sort=False).cumcount()
        / ordered.groupby(["Driver", "Race", "Year"], sort=False)["LapNumber"].transform("count").clip(lower=1)
    )

    history_cols = [
        "LapTime_Delta",
        "LapTime (s)",
        "Cumulative_Degradation",
        "Position",
        "Position_Change",
        "TyreLife",
        "RaceProgress",
    ]
    for column in history_cols:
        shifted = grouped[column].shift(1)
        ordered[f"{column}_stint_prev"] = shifted
        ordered[f"{column}_stint_delta_prev"] = ordered[column] - shifted
        for lag in (2, 4, 8, 12):
            lagged = grouped[column].shift(lag)
            ordered[f"{column}_stint_lag{lag}"] = lagged
            ordered[f"{column}_stint_delta_lag{lag}"] = ordered[column] - lagged

    rolling_cols = ["LapTime_Delta", "LapTime (s)", "Cumulative_Degradation", "Position_Change"]
    for column in rolling_cols:
        shifted = grouped[column].shift(1)
        for window in (2, 4, 8, 12):
            rolling = shifted.groupby(
                [ordered["Driver"], ordered["Race"], ordered["Year"], ordered["Stint"]],
                sort=False,
            ).rolling(window=window, min_periods=1)
            index_drop = list(range(len(group_cols)))
            mean_name = f"{column}_stint_roll{window}_mean"
            ordered[mean_name] = rolling.mean().reset_index(level=index_drop, drop=True)
            ordered[f"{column}_stint_roll{window}_std"] = rolling.std().reset_index(level=index_drop, drop=True)
            ordered[f"{column}_stint_vs_roll{window}"] = ordered[column] - ordered[mean_name]

    ordered["DegradationPerStintLap"] = ordered["Cumulative_Degradation"] / ordered["LapIndexInStint"].replace(0, np.nan)
    ordered["LapTimeDeltaPerStintLap"] = ordered["LapTime_Delta"] / ordered["LapIndexInStint"].replace(0, np.nan)
    ordered["PositionChangePerStintLap"] = ordered["Position_Change"] / ordered["LapIndexInStint"].replace(0, np.nan)
    return ordered.sort_index().copy()


def add_combined_stat_features(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Add train+test feature-only statistics without using the target."""
    frames = [train_features.copy()]
    has_test = test_features is not None
    if has_test:
        frames.append(test_features.copy())
    combined = pd.concat(frames, axis=0, ignore_index=True)

    count_columns = [
        "Driver",
        "Race",
        "Compound",
        "Year",
        "Race_Year",
        "Race_Compound",
        "Driver_Compound",
        "Compound_Stint",
        "Race_Stint",
        "Race_Year_Compound",
    ]
    for column in count_columns:
        if column in combined.columns:
            counts = combined[column].value_counts(dropna=False)
            combined[f"{column}_freq"] = combined[column].map(counts).astype(float)

    group_specs = [
        (["Race", "Year"], "LapNumber"),
        (["Race", "Year"], "TyreLife"),
        (["Race", "Year", "Compound"], "TyreLife"),
        (["Driver", "Race", "Year"], "LapNumber"),
        (["Driver", "Race", "Year", "Stint"], "TyreLife"),
    ]
    for group_cols, value_col in group_specs:
        if value_col not in combined.columns or not all(col in combined.columns for col in group_cols):
            continue
        key = "_".join(group_cols + [value_col])
        grouped = combined.groupby(group_cols, observed=True)[value_col]
        combined[f"{key}_rank_pct"] = grouped.rank(method="average", pct=True)
        combined[f"{key}_mean"] = grouped.transform("mean")
        combined[f"{key}_std"] = grouped.transform("std")
        combined[f"{key}_zscore"] = (
            combined[value_col] - combined[f"{key}_mean"]
        ) / combined[f"{key}_std"].replace(0, np.nan)

    combined = combined.replace([np.inf, -np.inf], np.nan).fillna(0)
    train_out = combined.iloc[: len(train_features)].reset_index(drop=True)
    test_out = None
    if has_test and test_features is not None:
        test_out = combined.iloc[len(train_features) :].reset_index(drop=True)
    return train_out, test_out


def add_v5_compact_stat_features(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Add compact target-free train+test statistics for aggressive_v5."""
    frames = [train_features.copy()]
    has_test = test_features is not None
    if has_test:
        frames.append(test_features.copy())
    combined = pd.concat(frames, axis=0, ignore_index=True)

    count_columns = [
        "Race_Year_Compound",
        "RaceYearCompound_Stint",
        "Driver_Compound",
        "Compound_Stint",
    ]
    for column in count_columns:
        if column in combined.columns:
            counts = combined[column].value_counts(dropna=False)
            combined[f"{column}_v5_freq"] = combined[column].map(counts).astype(float)

    group_specs = [
        (["Race", "Year", "Compound"], "LapTime (s)"),
        (["Race", "Year", "Compound"], "LapTime_Delta"),
        (["Race", "Year", "Compound"], "Position"),
        (["Race", "Year", "Compound"], "TyreLife"),
        (["Race", "Year"], "LapNumber"),
        (["Compound"], "DegradationPerTyreLap"),
        (["Compound"], "LapTimeDeltaPerTyreLapCompact"),
        (["Driver", "Race", "Year"], "Position"),
        (["Driver", "Race", "Year"], "LapTime (s)"),
    ]
    for group_cols, value_col in group_specs:
        if value_col not in combined.columns or not all(col in combined.columns for col in group_cols):
            continue
        key = "_".join(group_cols + [value_col]).replace(" ", "_").replace("(", "").replace(")", "")
        grouped = combined.groupby(group_cols, observed=True)[value_col]
        mean_col = f"{key}_v5_mean"
        std_col = f"{key}_v5_std"
        combined[mean_col] = grouped.transform("mean")
        combined[std_col] = grouped.transform("std")
        combined[f"{key}_v5_zscore"] = (
            combined[value_col] - combined[mean_col]
        ) / combined[std_col].replace(0, np.nan)
        combined[f"{key}_v5_rank_pct"] = grouped.rank(method="average", pct=True)

    if "DegradationPerTyreLap" in combined.columns and "Compound_DegradationPerTyreLap_v5_mean" in combined.columns:
        combined["CompoundDegradationResidual_v5"] = (
            combined["DegradationPerTyreLap"] - combined["Compound_DegradationPerTyreLap_v5_mean"]
        )
    if "LapTime (s)" in combined.columns and "Race_Year_Compound_LapTime_s_v5_mean" in combined.columns:
        combined["RaceYearCompoundLapTimeResidual_v5"] = (
            combined["LapTime (s)"] - combined["Race_Year_Compound_LapTime_s_v5_mean"]
        )
    if "Position" in combined.columns and "Race_Year_Compound_Position_v5_mean" in combined.columns:
        combined["RaceYearCompoundPositionResidual_v5"] = (
            combined["Position"] - combined["Race_Year_Compound_Position_v5_mean"]
        )

    combined = combined.replace([np.inf, -np.inf], np.nan).fillna(0)
    train_out = combined.iloc[: len(train_features)].reset_index(drop=True)
    test_out = None
    if has_test and test_features is not None:
        test_out = combined.iloc[len(train_features) :].reset_index(drop=True)
    return train_out, test_out


def build_feature_frames(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame | None,
    feature_set: str,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Build train/test feature frames with optional transductive, target-free stats."""
    train_features = add_features(train_frame.drop(columns=[TARGET, ID_COL]), feature_set=feature_set)
    test_features = None
    if test_frame is not None:
        test_features = add_features(test_frame.drop(columns=[ID_COL]), feature_set=feature_set)
    if feature_set in {"leaderboard_v2", "extended_stats", "stint_history_v3"}:
        train_features, test_features = add_combined_stat_features(train_features, test_features)
    if feature_set == "extended_v5_compact":
        train_features, test_features = add_v5_compact_stat_features(train_features, test_features)
    return train_features, test_features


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


def maybe_start_trackio(
    project: str,
    name: str,
    config: dict,
    enabled: bool,
    space_id: str | None = None,
):
    """Start a Trackio run when the optional dependency is available."""
    if not enabled:
        return None
    try:
        cache_dir = ROOT / ".cache" / "huggingface"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_dir))
        import trackio

        init_kwargs = {"project": project, "name": name, "config": config}
        if space_id:
            init_kwargs["space_id"] = space_id
        trackio.init(**init_kwargs)
        return trackio
    except Exception as exc:  # pragma: no cover - optional local integration
        print(f"Trackio disabled: {exc}")
        return None


def trackio_alert(trackio_run, title: str, text: str, level: str = "warn") -> None:
    """Send a Trackio alert when available; keep training alive if alerts fail."""
    if trackio_run is None:
        return
    try:
        alert_level = getattr(trackio_run.AlertLevel, level.upper())
        trackio_run.alert(title=title, text=text, level=alert_level)
    except Exception as exc:  # pragma: no cover - optional local integration
        print(f"Trackio alert skipped: {exc}")


def configure_kaggle_credentials() -> None:
    """Support both project-local and legacy Kaggle credential locations."""
    project_config = Path(os.environ["KAGGLE_CONFIG_DIR"])
    project_config.mkdir(parents=True, exist_ok=True)
    credential_candidates = [
        project_config / "kaggle.json",
        Path.home() / ".kaggle" / "kaggle.json",
    ]
    for path in credential_candidates:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as file:
                token = json.load(file)
        except Exception:
            continue
        username = token.get("username")
        key = token.get("key")
        if username and key:
            os.environ.setdefault("KAGGLE_USERNAME", username)
            os.environ.setdefault("KAGGLE_KEY", key)
            return


def download_data(force: bool = False) -> dict:
    """Download Kaggle competition data into data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    Path(os.environ["KAGGLE_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    configure_kaggle_credentials()
    expected = [DATA_DIR / "train.csv", DATA_DIR / "test.csv"]
    if not force and all(path.exists() for path in expected):
        return {"status": "exists", "data_dir": str(DATA_DIR), "files": [path.name for path in expected]}

    cmd = ["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(DATA_DIR)]
    try:
        subprocess.run(cmd, check=True, cwd=ROOT)
    except FileNotFoundError:
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()
            api.competition_download_files(COMPETITION, path=str(DATA_DIR), quiet=False)
        except BaseException as exc:
            raise RuntimeError(
                "Kaggle download failed. Install kaggle and configure ~/.kaggle/kaggle.json, "
                "then rerun: python solution.py --download-data"
            ) from exc
    except subprocess.CalledProcessError:
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()
            api.competition_download_files(COMPETITION, path=str(DATA_DIR), quiet=False)
        except BaseException as exc:
            raise RuntimeError(
                "Kaggle download failed. Configure credentials via one of: "
                f"{Path(os.environ['KAGGLE_CONFIG_DIR']) / 'kaggle.json'}, "
                "KAGGLE_API_TOKEN, or `kaggle auth login`, then rerun "
                "python solution.py --download-data"
            ) from exc

    for zip_path in DATA_DIR.glob("*.zip"):
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(DATA_DIR)

    missing = [str(path) for path in expected if not path.exists()]
    if missing:
        raise RuntimeError(f"Download completed but required files are missing: {missing}")
    return {"status": "downloaded", "data_dir": str(DATA_DIR), "files": sorted(path.name for path in DATA_DIR.iterdir())}


def check_data(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Validate input data and persist a compact drift/schema report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    issues = []

    def schema_report(frame: pd.DataFrame, expected: list[str], split: str) -> dict:
        actual = frame.columns.tolist()
        missing = [column for column in expected if column not in frame.columns]
        extra = [column for column in actual if column not in expected]
        if missing or extra:
            issues.append(
                {
                    "type": "schema",
                    "split": split,
                    "missing_columns": missing,
                    "extra_columns": extra,
                    "columns": actual,
                }
            )
        return {
            "expected_columns": expected,
            "actual_columns": actual,
            "order_matches": actual == expected,
        }

    train_schema = schema_report(train, EXPECTED_TRAIN_COLUMNS, "train")
    test_schema = schema_report(test, EXPECTED_TEST_COLUMNS, "test")
    if train[TARGET].isna().any():
        issues.append({"type": "target_missing", "count": int(train[TARGET].isna().sum())})
    if not set(train[TARGET].dropna().unique()).issubset({0, 1}):
        issues.append({"type": "target_values", "values": sorted(train[TARGET].dropna().unique().tolist())})

    categorical_report = {}
    for column in ["Driver", "Race", "Compound", "Year"]:
        train_values = set(train[column].dropna().astype(str))
        test_values = set(test[column].dropna().astype(str))
        categorical_report[column] = {
            "train_unique": len(train_values),
            "test_unique": len(test_values),
            "test_only": sorted(test_values - train_values)[:50],
            "train_only_count": len(train_values - test_values),
            "test_only_count": len(test_values - train_values),
        }

    numeric_drift = {}
    numeric_cols = [
        column
        for column in EXPECTED_TEST_COLUMNS
        if column != ID_COL and pd.api.types.is_numeric_dtype(train[column])
    ]
    for column in numeric_cols:
        train_mean = float(train[column].mean())
        test_mean = float(test[column].mean())
        train_std = float(train[column].std()) or 0.0
        numeric_drift[column] = {
            "train_mean": train_mean,
            "test_mean": test_mean,
            "standardized_mean_delta": float((test_mean - train_mean) / (train_std or 1.0)),
        }

    report = {
        "status": "ok" if not issues else "issues",
        "issues": issues,
        "schema": {"train": train_schema, "test": test_schema},
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_missing_values": int(train.isna().sum().sum()),
        "test_missing_values": int(test.isna().sum().sum()),
        "train_duplicate_rows": int(train.duplicated().sum()),
        "test_duplicate_rows": int(test.duplicated().sum()),
        "positive_count": int(train[TARGET].sum()),
        "positive_rate": float(train[TARGET].mean()),
        "categorical_coverage": categorical_report,
        "numeric_drift": numeric_drift,
    }
    with (OUTPUT_DIR / "data_check.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    if issues:
        raise RuntimeError(f"Data check failed with {len(issues)} issue(s). See outputs/data_check.json")
    return report


def save_eda(train: pd.DataFrame) -> dict:
    """Save core statistics and plots used by the report."""
    plt, sns = get_plotting_modules()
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
    features, test_features = build_feature_frames(train, test, feature_set)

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
        categorical = categorical_columns(fold_train)
        categorical_indices = [fold_train.columns.get_loc(column) for column in categorical]
        if importances is None:
            importances = np.zeros(fold_train.shape[1], dtype=float)
            importance_features = fold_train.columns.tolist()
        model = get_catboost_classifier()(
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
    plt, _ = get_plotting_modules()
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
    categorical = categorical_columns(fold_train)
    categorical_indices = [fold_train.columns.get_loc(column) for column in categorical]
    return fold_train, fold_valid, fold_test, categorical_indices


def encode_categoricals_as_codes(
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
    test_frame: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Encode object/category columns consistently for non-CatBoost models."""
    train_encoded = train_frame.copy()
    valid_encoded = valid_frame.copy()
    test_encoded = test_frame.copy() if test_frame is not None else None
    categorical = categorical_columns(train_encoded)
    for column in categorical:
        parts = [train_encoded[column], valid_encoded[column]]
        if test_encoded is not None:
            parts.append(test_encoded[column])
        categories = pd.Index(pd.concat(parts, ignore_index=True).astype(str).fillna("__missing__").unique())
        mapping = {value: idx for idx, value in enumerate(categories)}
        train_encoded[column] = train_encoded[column].astype(str).fillna("__missing__").map(mapping).fillna(-1).astype("int32")
        valid_encoded[column] = valid_encoded[column].astype(str).fillna("__missing__").map(mapping).fillna(-1).astype("int32")
        if test_encoded is not None:
            test_encoded[column] = test_encoded[column].astype(str).fillna("__missing__").map(mapping).fillna(-1).astype("int32")
    return train_encoded, valid_encoded, test_encoded


def prepare_model_fold_data(
    features: pd.DataFrame,
    test_features: pd.DataFrame | None,
    y: pd.Series,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    feature_set: str,
    model_type: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[int]]:
    """Prepare model-specific fold data with target encoding only where intended."""
    fold_train, fold_valid, fold_test, categorical_indices = prepare_fold_data(
        features, test_features, y, train_idx, valid_idx, feature_set
    )
    if model_type == "catboost":
        return fold_train, fold_valid, fold_test, categorical_indices

    if feature_set in {"leaderboard_v2", "extended_stats", "stint_history_v3", "extended_v5_compact"}:
        fold_train = target_encode_training_frame(fold_train, y.iloc[train_idx])
        fold_valid = target_encode_frames(features.iloc[train_idx], y.iloc[train_idx], fold_valid)
        if fold_test is not None:
            fold_test = target_encode_frames(features.iloc[train_idx], y.iloc[train_idx], fold_test)

    fold_train, fold_valid, fold_test = encode_categoricals_as_codes(
        fold_train, fold_valid, fold_test
    )
    fold_train = fold_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    fold_valid = fold_valid.replace([np.inf, -np.inf], np.nan).fillna(0)
    if fold_test is not None:
        fold_test = fold_test.replace([np.inf, -np.inf], np.nan).fillna(0)
    return fold_train, fold_valid, fold_test, []


def prepare_full_model_data(
    features: pd.DataFrame,
    test_features: pd.DataFrame,
    y: pd.Series,
    feature_set: str,
    model_type: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Prepare full-train data for one model type."""
    if model_type == "catboost":
        train_full = features.copy()
        test_full = test_features.copy()
        if feature_set == "sequence_te":
            train_full = target_encode_training_frame(train_full, y)
            test_full = target_encode_frames(features, y, test_full)
        categorical = categorical_columns(train_full)
        categorical_indices = [train_full.columns.get_loc(column) for column in categorical]
        return train_full, test_full, categorical_indices

    train_full = features.copy()
    test_full = test_features.copy()
    if feature_set in {"leaderboard_v2", "extended_stats", "stint_history_v3", "extended_v5_compact"}:
        train_full = target_encode_training_frame(train_full, y)
        test_full = target_encode_frames(features, y, test_full)
    train_full, test_full, _ = encode_categoricals_as_codes(train_full, test_full, None)
    return (
        train_full.replace([np.inf, -np.inf], np.nan).fillna(0),
        test_full.replace([np.inf, -np.inf], np.nan).fillna(0),
        [],
    )


def get_model_params(
    model_type: str,
    iterations: int,
    random_seed: int,
    overrides: dict | None = None,
) -> dict:
    """Build model params for supported leaderboard_v2 model families."""
    if model_type == "catboost":
        return get_catboost_params(iterations, random_seed, overrides or BEST_CATBOOST_PARAMS.copy())
    if model_type == "lgbm":
        params = {
            "n_estimators": iterations,
            "objective": "binary",
            "metric": "auc",
            "random_state": random_seed,
            "n_jobs": -1,
            "verbosity": -1,
            "learning_rate": 0.035,
            "num_leaves": 96,
            "min_child_samples": 80,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.1,
            "reg_lambda": 8.0,
        }
        if overrides:
            params.update(overrides)
        return params
    if model_type == "xgb":
        params = {
            "n_estimators": iterations,
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "random_state": random_seed,
            "n_jobs": -1,
            "learning_rate": 0.035,
            "max_depth": 6,
            "min_child_weight": 8,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.05,
            "reg_lambda": 8.0,
        }
        if overrides:
            params.update(overrides)
        return params
    raise ValueError(f"Unsupported model type: {model_type}")


def make_model(model_type: str, params: dict):
    if model_type == "catboost":
        return get_catboost_classifier()(**params)
    if model_type == "lgbm":
        return get_lightgbm_classifier()(**params)
    if model_type == "xgb":
        return get_xgboost_classifier()(**params)
    raise ValueError(f"Unsupported model type: {model_type}")


def fit_supported_model(
    model,
    model_type: str,
    train_x: pd.DataFrame,
    train_y: pd.Series,
    valid_x: pd.DataFrame | None = None,
    valid_y: pd.Series | None = None,
    categorical_indices: list[int] | None = None,
    sample_weight: np.ndarray | None = None,
    verbose: bool = False,
):
    """Fit one supported model with conservative early stopping where available."""
    if model_type == "catboost":
        fit_kwargs = {"cat_features": categorical_indices or [], "verbose": 100 if verbose else False}
        if valid_x is not None and valid_y is not None:
            fit_kwargs["eval_set"] = (valid_x, valid_y)
            fit_kwargs["early_stopping_rounds"] = 120
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        model.fit(train_x, train_y, **fit_kwargs)
        return model
    if model_type == "lgbm":
        fit_kwargs = {}
        if valid_x is not None and valid_y is not None:
            try:
                import lightgbm as lgb

                fit_kwargs["eval_set"] = [(valid_x, valid_y)]
                fit_kwargs["eval_metric"] = "auc"
                fit_kwargs["callbacks"] = [lgb.early_stopping(120, verbose=verbose)]
            except Exception:
                pass
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        model.fit(train_x, train_y, **fit_kwargs)
        return model
    if model_type == "xgb":
        fit_kwargs = {"verbose": verbose}
        if valid_x is not None and valid_y is not None:
            fit_kwargs["eval_set"] = [(valid_x, valid_y)]
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        try:
            model.fit(train_x, train_y, **fit_kwargs)
        except TypeError:
            fit_kwargs.pop("verbose", None)
            model.fit(train_x, train_y, **fit_kwargs)
        return model
    raise ValueError(f"Unsupported model type: {model_type}")


def get_best_iteration(model) -> int | None:
    for attr in ("best_iteration_", "best_iteration"):
        value = getattr(model, attr, None)
        if value is not None:
            try:
                return int(value)
            except TypeError:
                pass
    if hasattr(model, "get_best_iteration"):
        value = model.get_best_iteration()
        return int(value) if value is not None else None
    return None


def validate_prediction_vector(prediction: np.ndarray, run_name: str, trackio_run=None) -> None:
    if not np.isfinite(prediction).all():
        trackio_alert(trackio_run, "Invalid predictions", f"{run_name} produced NaN/Inf predictions", "error")
        raise RuntimeError(f"{run_name} produced NaN/Inf predictions")
    if float(np.std(prediction)) < 1e-8:
        trackio_alert(trackio_run, "Constant predictions", f"{run_name} predictions have near-zero variance", "warn")


def resolve_project_path(path_text: str | None) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def safe_column_name(text: str) -> str:
    return "".join(char if char.isalnum() or char == "_" else "_" for char in text)


def prediction_sanity_issues(result: dict, target_rate: float) -> list[str]:
    issues = []
    auc = result.get("overall_oof_auc")
    if auc is not None and auc < LOW_AUC_ALERT:
        issues.append(f"low_auc:{auc:.6f}")
    fold_std = result.get("std_fold_auc")
    if fold_std is not None and fold_std > FOLD_STD_ALERT:
        issues.append(f"high_fold_std:{fold_std:.6f}")
    for prefix in ("oof", "test"):
        std_key = "oof_prediction_std" if prefix == "oof" else "prediction_std"
        mean_key = "oof_prediction_mean" if prefix == "oof" else "prediction_mean"
        std_value = result.get(std_key)
        mean_value = result.get(mean_key)
        if std_value is not None and std_value < PREDICTION_STD_ALERT:
            issues.append(f"{prefix}_near_constant:{std_value:.6g}")
        if mean_value is not None and abs(mean_value - target_rate) > TARGET_RATE_DRIFT_ALERT:
            issues.append(f"{prefix}_mean_drift:{mean_value:.6f}")
    return issues


def split_member_results(
    run_results: list[dict],
    target_rate: float,
    allow_diversity_low_auc: bool = False,
    diversity_auc_floor: float = AGGRESSIVE_DIVERSITY_MEMBER_FLOOR,
) -> tuple[list[dict], list[dict]]:
    kept = []
    excluded = []
    for result in run_results:
        reasons = prediction_sanity_issues(result, target_rate)
        if allow_diversity_low_auc and result.get("model_type") in {"lgbm", "xgb"}:
            auc = result.get("overall_oof_auc")
            if auc is not None and auc >= diversity_auc_floor:
                reasons = [reason for reason in reasons if not reason.startswith("low_auc:")]
        if reasons:
            excluded.append(
                {
                    "run_name": result.get("run_name"),
                    "model_type": result.get("model_type"),
                    "candidate_name": result.get("candidate_name"),
                    "overall_oof_auc": result.get("overall_oof_auc"),
                    "reasons": reasons,
                }
            )
        else:
            kept.append(result)
    if not kept and run_results:
        best = max(run_results, key=lambda item: item.get("overall_oof_auc", -np.inf))
        kept = [best]
        excluded = [
            item for item in excluded if item.get("run_name") != best.get("run_name")
        ]
    return kept, excluded


def correlation_prune_members(
    run_results: list[dict],
    threshold: float = AGGRESSIVE_CORRELATION_PRUNE_THRESHOLD,
) -> tuple[list[dict], list[dict]]:
    """Drop nearly duplicate same-candidate members while preserving cross-model diversity."""
    if len(run_results) <= 1:
        return run_results, []
    ordered = sorted(run_results, key=lambda item: item.get("overall_oof_auc", -np.inf), reverse=True)
    kept: list[dict] = []
    pruned: list[dict] = []
    for result in ordered:
        prediction = np.asarray(result["oof_prediction"], dtype=float)
        duplicate = None
        for existing in kept:
            same_candidate = result.get("candidate_name") == existing.get("candidate_name")
            same_model = result.get("model_type") == existing.get("model_type")
            if not (same_candidate and same_model):
                continue
            corr = float(np.corrcoef(prediction, np.asarray(existing["oof_prediction"], dtype=float))[0, 1])
            if np.isfinite(corr) and corr >= threshold:
                duplicate = {
                    "run_name": result.get("run_name"),
                    "model_type": result.get("model_type"),
                    "candidate_name": result.get("candidate_name"),
                    "overall_oof_auc": result.get("overall_oof_auc"),
                    "correlated_with": existing.get("run_name"),
                    "correlation": corr,
                    "threshold": threshold,
                }
                break
        if duplicate is None:
            kept.append(result)
        else:
            pruned.append(duplicate)
    if not kept and ordered:
        kept = [ordered[0]]
        pruned = []
    return kept, pruned


def compute_adversarial_sample_weight(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_set: str,
    max_rows: int = 160000,
) -> tuple[np.ndarray, dict]:
    """Train a target-free train-vs-test classifier and convert test-likeness to sample weights."""
    if HistGradientBoostingClassifier is None:
        raise RuntimeError("scikit-learn HistGradientBoostingClassifier is required for adversarial weighting.")
    features, test_features = build_feature_frames(train, test, feature_set)
    train_encoded, test_encoded, _ = encode_categoricals_as_codes(features, test_features, None)
    combined = pd.concat([train_encoded, test_encoded], ignore_index=True)
    labels = np.concatenate([np.zeros(len(train_encoded), dtype=int), np.ones(len(test_encoded), dtype=int)])
    indices = np.arange(len(combined))
    if max_rows and max_rows < len(indices):
        sample_idx, _ = train_test_split(
            indices,
            train_size=max_rows,
            stratify=labels,
            random_state=RANDOM_STATE,
        )
    else:
        sample_idx = indices
    fit_idx, valid_idx = train_test_split(
        sample_idx,
        test_size=0.25,
        stratify=labels[sample_idx],
        random_state=RANDOM_STATE,
    )
    model = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        random_state=RANDOM_STATE,
    )
    model.fit(combined.iloc[fit_idx], labels[fit_idx])
    valid_prob = model.predict_proba(combined.iloc[valid_idx])[:, 1]
    adversarial_auc = float(roc_auc_score(labels[valid_idx], valid_prob))
    train_prob = model.predict_proba(train_encoded)[:, 1]
    odds = train_prob / np.clip(1.0 - train_prob, 1e-6, None)
    weights = np.clip(odds, ADV_SAMPLE_WEIGHT_CLIP[0], ADV_SAMPLE_WEIGHT_CLIP[1])
    weights = weights / np.mean(weights)
    meta = {
        "feature_set": feature_set,
        "adversarial_auc": adversarial_auc,
        "weight_mean": float(np.mean(weights)),
        "weight_std": float(np.std(weights)),
        "weight_min": float(np.min(weights)),
        "weight_max": float(np.max(weights)),
        "sample_rows": int(len(sample_idx)),
    }
    return weights.astype(float), meta


def load_pseudo_label_rows(
    test: pd.DataFrame,
    pseudo_source: Path,
    low: float,
    high: float,
) -> tuple[pd.DataFrame, dict]:
    if not pseudo_source.exists():
        raise RuntimeError(f"Pseudo-label source not found: {pseudo_source}")
    source = pd.read_csv(pseudo_source)
    if ID_COL not in source.columns or TARGET not in source.columns:
        raise RuntimeError(f"Pseudo-label source must contain {ID_COL} and {TARGET}: {pseudo_source}")
    merged = test.merge(source[[ID_COL, TARGET]].rename(columns={TARGET: "pseudo_prediction"}), on=ID_COL, how="left")
    if merged["pseudo_prediction"].isna().any():
        raise RuntimeError("Pseudo-label source does not cover every test id.")
    mask = (merged["pseudo_prediction"] <= low) | (merged["pseudo_prediction"] >= high)
    selected = merged.loc[mask].copy()
    pseudo_rows = selected[test.columns].copy()
    pseudo_rows[TARGET] = (selected["pseudo_prediction"] >= 0.5).astype(int).to_numpy()
    meta = {
        "source": str(pseudo_source.relative_to(ROOT) if pseudo_source.is_relative_to(ROOT) else pseudo_source),
        "low": low,
        "high": high,
        "selected_rows": int(len(pseudo_rows)),
        "selected_rate": float(len(pseudo_rows) / max(len(test), 1)),
        "positive_rows": int(pseudo_rows[TARGET].sum()),
        "positive_rate": float(pseudo_rows[TARGET].mean()) if len(pseudo_rows) else 0.0,
    }
    if pseudo_rows.empty:
        raise RuntimeError("Pseudo-label thresholds selected zero test rows; relax --pseudo-low/--pseudo-high.")
    return pseudo_rows, meta


def get_aggressive_search_candidates(
    models: list[str],
    feature_sets: list[str],
    screen_trials: int,
    use_gpu: bool,
    gpu_devices: str,
    experiment_plan: str = "aggressive_v4",
) -> list[dict]:
    """Build aggressive candidates with GPU-safe CatBoost params and optional adversarial weighting."""
    if experiment_plan == "aggressive_v5":
        return get_aggressive_v5_search_candidates(models, feature_sets, screen_trials, use_gpu, gpu_devices)

    combos = max(len(models) * len(feature_sets), 1)
    per_combo = max(1, int(np.ceil(screen_trials / combos)))
    candidates = []
    for feature_set in feature_sets:
        for model_type in models:
            base_candidates = get_search_candidates([model_type], per_combo)
            for candidate in base_candidates:
                params = dict(candidate["params"])
                if model_type == "catboost":
                    params.pop("rsm", None)
                params = apply_gpu_params(model_type, params, use_gpu, gpu_devices)
                name = f"{feature_set}_{candidate['candidate_name']}"
                candidates.append(
                    {
                        "model_type": model_type,
                        "feature_set": feature_set,
                        "candidate_name": name,
                        "params": params,
                        "weighting": "none",
                    }
                )
                if model_type == "catboost" and candidate["candidate_name"].endswith("_01"):
                    candidates.append(
                        {
                            "model_type": model_type,
                            "feature_set": feature_set,
                            "candidate_name": f"{name}_adv",
                            "params": params,
                            "weighting": "adversarial",
                        }
                    )
    return candidates[: max(screen_trials, len(models))]


def get_aggressive_v5_search_candidates(
    models: list[str],
    feature_sets: list[str],
    screen_trials: int,
    use_gpu: bool,
    gpu_devices: str,
) -> list[dict]:
    """Build aggressive_v5 candidates around the proven CatBoost/LGBM/XGB neighborhood."""
    combos = max(len(models) * len(feature_sets), 1)
    per_combo = max(1, int(np.ceil(screen_trials / combos)))
    base_candidates = []
    adversarial_candidates = []
    for feature_idx, feature_set in enumerate(feature_sets):
        for model_idx, model_type in enumerate(models):
            if model_type == "catboost":
                sampled = list(
                    ParameterSampler(
                        CATBOOST_V5_SEARCH_SPACE,
                        n_iter=max(per_combo - len(CATBOOST_V5_CURATED_CANDIDATES), 0),
                        random_state=RANDOM_STATE + 500 + feature_idx * 17 + model_idx,
                    )
                )
                model_candidates = (CATBOOST_V5_CURATED_CANDIDATES + sampled)[:per_combo]
                for idx, params in enumerate(model_candidates, start=1):
                    clean_params = dict(params)
                    clean_params.pop("rsm", None)
                    clean_params = apply_gpu_params(model_type, clean_params, use_gpu, gpu_devices)
                    name = f"{feature_set}_catboost_v5_{idx:02d}"
                    item = {
                        "model_type": model_type,
                        "feature_set": feature_set,
                        "candidate_name": name,
                        "params": clean_params,
                        "weighting": "none",
                    }
                    base_candidates.append(item)
                    if idx == 1:
                        adversarial_candidates.append({**item, "candidate_name": f"{name}_adv", "weighting": "adversarial"})
                continue

            model_candidates = get_search_candidates([model_type], per_combo)
            for idx, candidate in enumerate(model_candidates[:per_combo], start=1):
                params = apply_gpu_params(model_type, candidate["params"], use_gpu, gpu_devices)
                base_candidates.append(
                    {
                        "model_type": model_type,
                        "feature_set": feature_set,
                        "candidate_name": f"{feature_set}_{model_type}_v5_{idx:02d}",
                        "params": params,
                        "weighting": "none",
                    }
                )

    minimum_coverage = len(models) * len(feature_sets)
    limit = max(screen_trials, minimum_coverage)
    return (base_candidates + adversarial_candidates)[:limit]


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
    features, test_features = build_feature_frames(train, test, feature_set)
    test_ids = None
    if test is not None:
        test_ids = test[ID_COL].copy()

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
        model = get_catboost_classifier()(**params)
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


def get_search_candidates(models: list[str], screen_trials: int) -> list[dict]:
    """Return model/config candidates for the leaderboard_v2 screen phase."""
    search_spaces = {
        "catboost": {
            "learning_rate": [0.035, 0.045, 0.055, 0.06, 0.07, 0.085],
            "depth": [7, 8, 9, 10],
            "l2_leaf_reg": [3, 5, 7, 10, 15],
            "random_strength": [0.2, 0.4, 0.6, 0.9],
            "rsm": [0.85, 0.95, 1.0],
            "border_count": [128, 254],
        },
        "lgbm": {
            "learning_rate": [0.02, 0.025, 0.035, 0.045, 0.06],
            "num_leaves": [48, 64, 96, 128, 160],
            "max_depth": [-1, 7, 8, 10],
            "min_child_samples": [40, 60, 80, 120, 180],
            "subsample": [0.8, 0.85, 0.9, 0.95],
            "colsample_bytree": [0.8, 0.85, 0.9, 0.95],
            "reg_alpha": [0.0, 0.05, 0.1, 0.3],
            "reg_lambda": [4.0, 6.0, 8.0, 12.0, 16.0],
        },
        "xgb": {
            "learning_rate": [0.02, 0.025, 0.035, 0.045, 0.06],
            "max_depth": [4, 5, 6, 7],
            "min_child_weight": [4, 6, 8, 12, 16],
            "subsample": [0.8, 0.85, 0.9, 0.95],
            "colsample_bytree": [0.8, 0.85, 0.9, 0.95],
            "reg_alpha": [0.0, 0.05, 0.1, 0.3],
            "reg_lambda": [4.0, 6.0, 8.0, 12.0, 16.0],
        },
    }
    curated = {
        "catboost": CATBOOST_SEARCH_CANDIDATES,
        "lgbm": LGBM_SEARCH_CANDIDATES,
        "xgb": XGB_SEARCH_CANDIDATES,
    }
    per_model = max(1, int(np.ceil(screen_trials / max(len(models), 1))))
    candidates = []
    for model_type in models:
        model_candidates = list(curated[model_type])
        sampled = list(
            ParameterSampler(
                search_spaces[model_type],
                n_iter=max(per_model - len(model_candidates), 0),
                random_state=RANDOM_STATE + len(candidates),
            )
        )
        for idx, params in enumerate((model_candidates + sampled)[:per_model], start=1):
            candidates.append(
                {
                    "model_type": model_type,
                    "candidate_name": f"{model_type}_{idx:02d}",
                    "params": params,
                }
            )
    return candidates[: max(screen_trials, len(models))]


def load_existing_model_result(
    output_dir: Path,
    run_name: str,
    expected: dict,
    require_test: bool,
) -> dict | None:
    result_path = output_dir / f"{run_name}_results.json"
    oof_path = output_dir / f"{run_name}_oof_predictions.csv"
    test_path = output_dir / f"{run_name}_test_predictions.csv"
    if not (result_path.exists() and oof_path.exists()):
        return None
    if require_test and not test_path.exists():
        return None
    with result_path.open("r", encoding="utf-8") as file:
        result = json.load(file)
    for key, expected_value in expected.items():
        if result.get(key) != expected_value:
            return None
    oof_frame = pd.read_csv(oof_path)
    result["oof_prediction"] = oof_frame["oof_prediction"].to_numpy(dtype=float)
    if test_path.exists():
        test_frame = pd.read_csv(test_path)
        result["test_prediction"] = test_frame[TARGET].to_numpy(dtype=float)
    else:
        result["test_prediction"] = None
    return result


def fit_model_cv_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame | None,
    folds: int,
    iterations: int,
    feature_set: str,
    model_type: str,
    model_params: dict,
    cv_seed: int,
    run_name: str,
    output_dir: Path,
    use_trackio: bool = False,
    trackio_space_id: str | None = None,
    verbose: bool = False,
    sample_weight: np.ndarray | None = None,
    sample_weight_name: str = "none",
    extra_train: pd.DataFrame | None = None,
    extra_sample_weight: float = 1.0,
) -> dict:
    """Train a supported model with stratified CV and aligned OOF/test predictions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    extra_rows = 0 if extra_train is None else len(extra_train)
    expected = {
        "run_name": run_name,
        "model_type": model_type,
        "folds": folds,
        "iterations": iterations,
        "feature_set": feature_set,
        "cv_seed": cv_seed,
        "model_params": model_params,
        "sample_weight_name": sample_weight_name,
        "extra_rows": extra_rows,
        "extra_sample_weight": float(extra_sample_weight) if extra_rows else None,
    }
    cached = load_existing_model_result(output_dir, run_name, expected, require_test=test is not None)
    if cached is not None:
        print(f"Reusing existing run: {run_name}")
        return cached

    y = train[TARGET].astype(int)
    train_for_features = train
    if extra_train is not None and len(extra_train) > 0:
        train_for_features = pd.concat([train, extra_train], ignore_index=True)
    y_all = train_for_features[TARGET].astype(int)
    features, test_features = build_feature_frames(train_for_features, test, feature_set)
    eval_len = len(train)
    extra_indices = np.arange(eval_len, len(train_for_features))
    if sample_weight is not None:
        if len(sample_weight) != eval_len:
            raise ValueError("sample_weight must match the original training row count.")
        sample_weight_all = np.concatenate(
            [np.asarray(sample_weight, dtype=float), np.full(len(extra_indices), extra_sample_weight, dtype=float)]
        )
    elif len(extra_indices) > 0:
        sample_weight_all = np.concatenate(
            [np.ones(eval_len, dtype=float), np.full(len(extra_indices), extra_sample_weight, dtype=float)]
        )
    else:
        sample_weight_all = None
    test_ids = test[ID_COL].copy() if test is not None else None
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cv_seed)
    oof = np.zeros(len(train), dtype=float)
    test_prediction = np.zeros(len(test), dtype=float) if test is not None else None
    fold_scores = []
    best_iterations = []
    start_time = time.time()
    trackio_run = maybe_start_trackio(
        TRACKIO_PROJECT,
        run_name,
        {
            "model_type": model_type,
            "folds": folds,
            "iterations": iterations,
            "feature_set": feature_set,
            "cv_seed": cv_seed,
            **model_params,
            "sample_weight_name": sample_weight_name,
            "extra_rows": extra_rows,
            "extra_sample_weight": float(extra_sample_weight) if extra_rows else None,
        },
        enabled=use_trackio,
        space_id=trackio_space_id,
    )

    try:
        for fold, (train_idx, valid_idx) in enumerate(splitter.split(features.iloc[:eval_len], y), start=1):
            train_idx_aug = train_idx
            if len(extra_indices) > 0:
                train_idx_aug = np.concatenate([train_idx, extra_indices])
            fold_train, fold_valid, fold_test, categorical_indices = prepare_model_fold_data(
                features, test_features, y_all, train_idx_aug, valid_idx, feature_set, model_type
            )
            fold_sample_weight = sample_weight_all[train_idx_aug] if sample_weight_all is not None else None
            params = get_model_params(
                model_type,
                iterations=iterations,
                random_seed=cv_seed + fold,
                overrides=model_params,
            )
            if model_type == "catboost":
                params["verbose"] = 100 if verbose else False
            model = make_model(model_type, params)
            fit_supported_model(
                model,
                model_type,
                fold_train,
                y_all.iloc[train_idx_aug],
                fold_valid,
                y.iloc[valid_idx],
                categorical_indices,
                sample_weight=fold_sample_weight,
                verbose=verbose,
            )
            fold_pred = model.predict_proba(fold_valid)[:, 1]
            validate_prediction_vector(fold_pred, f"{run_name}_fold_{fold}", trackio_run)
            oof[valid_idx] = fold_pred
            if test_prediction is not None and fold_test is not None:
                test_prediction += model.predict_proba(fold_test)[:, 1] / folds
            score = float(roc_auc_score(y.iloc[valid_idx], fold_pred))
            fold_scores.append(score)
            best_iterations.append(get_best_iteration(model))
            print(f"{run_name} fold {fold} ROC-AUC: {score:.6f}")
            if trackio_run is not None:
                trackio_run.log(
                    {
                        "fold_auc": score,
                        "fold": fold,
                        "best_iteration": best_iterations[-1] or iterations,
                    }
                )
    except Exception as exc:
        trackio_alert(trackio_run, "Training failed", f"{run_name}: {exc}", "error")
        if trackio_run is not None:
            trackio_run.finish()
        raise

    validate_prediction_vector(oof, run_name, trackio_run)
    if test_prediction is not None:
        validate_prediction_vector(test_prediction, f"{run_name}_test", trackio_run)
    result = {
        **expected,
        "fold_scores": fold_scores,
        "mean_fold_auc": float(np.mean(fold_scores)),
        "std_fold_auc": float(np.std(fold_scores)),
        "overall_oof_auc": float(roc_auc_score(y, oof)),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "best_iterations": best_iterations,
        "oof_prediction_mean": float(np.mean(oof)),
        "oof_prediction_std": float(np.std(oof)),
        "prediction_mean": float(np.mean(test_prediction)) if test_prediction is not None else None,
        "prediction_std": float(np.std(test_prediction)) if test_prediction is not None else None,
    }
    pd.DataFrame({ID_COL: train[ID_COL], TARGET: y, "oof_prediction": oof}).to_csv(
        output_dir / f"{run_name}_oof_predictions.csv", index=False
    )
    if test_prediction is not None and test_ids is not None:
        pd.DataFrame({ID_COL: test_ids, TARGET: test_prediction}).to_csv(
            output_dir / f"{run_name}_test_predictions.csv", index=False
        )
    with (output_dir / f"{run_name}_results.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    if result["overall_oof_auc"] < LOW_AUC_ALERT:
        trackio_alert(
            trackio_run,
            "Low OOF AUC",
            f"{run_name} AUC {result['overall_oof_auc']:.6f} below alert threshold {LOW_AUC_ALERT:.6f}",
            "warn",
        )
    if result["std_fold_auc"] > FOLD_STD_ALERT:
        trackio_alert(
            trackio_run,
            "High fold variance",
            f"{run_name} fold std {result['std_fold_auc']:.6f}",
            "warn",
        )
    if trackio_run is not None:
        trackio_run.log(
            {
                "mean_fold_auc": result["mean_fold_auc"],
                "std_fold_auc": result["std_fold_auc"],
                "overall_oof_auc": result["overall_oof_auc"],
                "elapsed_seconds": result["elapsed_seconds"],
                "prediction_mean": result["prediction_mean"] or 0.0,
                "prediction_std": result["prediction_std"] or 0.0,
            }
        )
        trackio_run.finish()
    result["oof_prediction"] = oof
    result["test_prediction"] = test_prediction
    return result


def run_leaderboard_experiment(
    train: pd.DataFrame,
    test: pd.DataFrame,
    models: list[str],
    folds: int,
    iterations: int,
    screen_trials: int,
    screen_sample: int | None,
    top_configs: int,
    seeds: list[int],
    blend_samples: int,
    use_trackio: bool,
    trackio_space_id: str | None,
    verbose: bool = False,
    use_gpu: bool = False,
    gpu_devices: str = "0",
    skip_screen: bool = False,
) -> dict:
    """Run the leaderboard_v2 screen, full CV training, and OOF blending workflow."""
    output_dir = OUTPUT_DIR / "leaderboard_v2"
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = get_search_candidates(models, len(models) if skip_screen else screen_trials)
    candidates = [
        {
            **candidate,
            "params": apply_gpu_params(candidate["model_type"], candidate["params"], use_gpu, gpu_devices),
        }
        for candidate in candidates
    ]
    gate = CURRENT_ENSEMBLE_OOF_AUC - MODEL_GATE_MARGIN

    if skip_screen:
        selected = [
            {
                "candidate_name": candidate["candidate_name"],
                "model_type": candidate["model_type"],
                "model_params": candidate["params"],
                "overall_oof_auc": None,
                "mean_fold_auc": None,
                "std_fold_auc": None,
                "elapsed_seconds": None,
            }
            for candidate in candidates[: max(1, top_configs)]
        ]
        screening_frame = pd.DataFrame(
            [
                {
                    "candidate_name": item["candidate_name"],
                    "model_type": item["model_type"],
                    "overall_oof_auc": item["overall_oof_auc"],
                    "mean_fold_auc": item["mean_fold_auc"],
                    "std_fold_auc": item["std_fold_auc"],
                    "elapsed_seconds": item["elapsed_seconds"],
                    "model_params": json.dumps(item["model_params"], sort_keys=True),
                    "skipped_screen": True,
                }
                for item in selected
            ]
        )
        screening_frame.to_csv(output_dir / "screening_results.csv", index=False)
    else:
        screening_train = train
        if screen_sample and screen_sample < len(train):
            screening_train, _ = train_test_split(
                train,
                train_size=screen_sample,
                stratify=train[TARGET].astype(int),
                random_state=RANDOM_STATE,
            )
            screening_train = screening_train.reset_index(drop=True)

        screening_results = []
        for idx, candidate in enumerate(candidates, start=1):
            run_name = f"screen_{idx:02d}_{candidate['candidate_name']}"
            result = fit_model_cv_predictions(
                train=screening_train,
                test=None,
                folds=folds,
                iterations=iterations,
                feature_set="leaderboard_v2",
                model_type=candidate["model_type"],
                model_params=candidate["params"],
                cv_seed=RANDOM_STATE,
                run_name=run_name,
                output_dir=output_dir / "screen",
                use_trackio=use_trackio,
                trackio_space_id=trackio_space_id,
                verbose=verbose,
            )
            result["candidate_name"] = candidate["candidate_name"]
            screening_results.append(result)

        screening_frame = pd.DataFrame(
            [
                {
                    "candidate_name": item["candidate_name"],
                    "model_type": item["model_type"],
                    "overall_oof_auc": item["overall_oof_auc"],
                    "mean_fold_auc": item["mean_fold_auc"],
                    "std_fold_auc": item["std_fold_auc"],
                    "elapsed_seconds": item["elapsed_seconds"],
                    "model_params": json.dumps(item["model_params"], sort_keys=True),
                    "skipped_screen": False,
                }
                for item in screening_results
            ]
        ).sort_values("overall_oof_auc", ascending=False)
        screening_frame.to_csv(output_dir / "screening_results.csv", index=False)

        selected_rows = screening_frame[screening_frame["overall_oof_auc"] >= gate].head(top_configs)
        if selected_rows.empty:
            selected_rows = screening_frame.head(1)
        selected_names = set(selected_rows["candidate_name"].tolist())
        selected = [item for item in screening_results if item["candidate_name"] in selected_names]

    run_results = []
    for item in selected:
        for seed in seeds:
            run_name = f"fullcv_{item['candidate_name']}_seed_{seed}"
            result = fit_model_cv_predictions(
                train=train,
                test=test,
                folds=folds,
                iterations=iterations,
                feature_set="leaderboard_v2",
                model_type=item["model_type"],
                model_params=item["model_params"],
                cv_seed=seed,
                run_name=run_name,
                output_dir=output_dir / "fullcv",
                use_trackio=use_trackio,
                trackio_space_id=trackio_space_id,
                verbose=verbose,
            )
            result["candidate_name"] = item["candidate_name"]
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
        output_prefix="leaderboard_v2",
    )
    summary["screening_gate_auc"] = gate
    summary["screening_results_path"] = str((output_dir / "screening_results.csv").relative_to(ROOT))
    summary["skipped_screen"] = skip_screen
    summary["use_gpu"] = use_gpu
    summary["gpu_devices"] = gpu_devices if use_gpu else None
    summary["selected_candidates"] = [
        {
            "candidate_name": item["candidate_name"],
            "model_type": item["model_type"],
            "screen_oof_auc": item.get("overall_oof_auc"),
            "model_params": item["model_params"],
        }
        for item in selected
    ]
    summary["promotion_threshold"] = CURRENT_ENSEMBLE_OOF_AUC + PROMOTION_MARGIN
    if summary["weighted_oof_auc"] >= summary["promotion_threshold"]:
        shutil.copyfile(output_dir / "leaderboard_v2_submission.csv", OUTPUT_DIR / "submission_catboost.csv")
        shutil.copyfile(output_dir / "leaderboard_v2_oof_predictions.csv", OUTPUT_DIR / "oof_predictions.csv")
        with (OUTPUT_DIR / "model_results.json").open("w", encoding="utf-8") as file:
            json.dump({"leaderboard_v2": summary}, file, ensure_ascii=False, indent=2)
    with (output_dir / "leaderboard_v2_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def submission_path_for_blend(output_dir: Path, output_prefix: str, blend_name: str) -> Path:
    suffixes = {
        "weighted": "",
        "equal": "_equal",
        "rank": "_rank",
        "greedy": "_greedy",
        "stack": "_stack",
        "logit_coordinate": "_logit_coordinate",
    }
    suffix = suffixes.get(blend_name, "")
    return output_dir / f"{output_prefix}{suffix}_submission.csv"


def ensure_aggressive_markdown(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """# F1 Pit Stop Aggressive Improvement Plan

## Baseline

- Competition: Kaggle Playground Series S6E5
- Metric: ROC-AUC
- Current proven local baseline: `extended + CatBoost tuned params + 5 seed blend`
- Baseline OOF AUC: `0.951856`
- Promotion threshold: `0.952156`
- Current aggressive_v4 greedy OOF AUC: `0.952504164`
- aggressive_v5 promotion threshold: `0.952704164`
- Latest GPU leaderboard_v2 weighted OOF AUC: `0.9502186077`

## Aggressive Methods

- GPU-safe CatBoost parameter search without `rsm`.
- `extended_stats` and `stint_history_v3` feature families.
- Target-free adversarial sample weighting for train/test shift.
- Conservative model-family gates for LGBM/XGB before blending.
- Weighted, equal, rank, greedy forward, and CV logistic stacker blends.
- aggressive_v5 adds compact target-free stats, correlation pruning, and logit-coordinate blend.
- Optional high-confidence pseudo-label training with separate outputs only.

## Run Log

| Time | Run | Mode | Models | Feature Sets | Best Blend | Best OOF | Promoted | Output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Candidate Submissions

| Time | File | Local OOF | Public LB | Notes |
| --- | --- | --- | --- | --- |

## Public LB Log

| Submission Time | File | Public Score | Private Score | Decision |
| --- | --- | --- | --- | --- |

## Risk Notes

- Pseudo-label outputs are intentionally excluded from automatic default-submission promotion.
- Public leaderboard feedback can overfit; local OOF and fold variance remain the primary gate.
- LGBM/XGB members are excluded unless their OOF and prediction distribution pass sanity checks.
""",
        encoding="utf-8",
    )


def append_aggressive_markdown(path: Path, summary: dict) -> None:
    ensure_aggressive_markdown(path)
    timestamp = summary.get("run_timestamp") or datetime.now().isoformat(timespec="seconds")
    feature_sets = ",".join(summary.get("feature_sets", []))
    models = ",".join(summary.get("models", []))
    mode = "pseudo" if summary.get("pseudo_label") else "standard"
    best_oof = summary.get("best_blend_oof_auc")
    best_oof_text = f"{best_oof:.9f}" if isinstance(best_oof, (int, float)) else ""
    output_path = summary.get("best_submission_path") or ""
    promoted = "yes" if summary.get("promoted_to_default") else "no"
    output_prefix = summary.get("output_prefix", AGGRESSIVE_V4_OUTPUT_PREFIX)
    row = (
        f"| {timestamp} | `{output_prefix}` | {mode} | "
        f"{models} | {feature_sets} | {summary.get('best_blend_name')} | {best_oof_text} | "
        f"{promoted} | `{output_path}` |\n"
    )
    candidates = []
    for name in ("weighted", "equal", "rank", "greedy", "stack", "logit_coordinate"):
        score = summary.get(f"{name}_oof_auc")
        if score is None and name != "weighted":
            continue
        file_name = submission_path_for_blend(
            ROOT / "outputs" / output_prefix,
            output_prefix,
            name,
        )
        candidates.append(
            f"| {timestamp} | `{file_name.relative_to(ROOT)}` | "
            f"{score:.9f} |  | {name} blend |\n"
            if isinstance(score, (int, float))
            else ""
        )
    content = path.read_text(encoding="utf-8")

    def insert_after_table_header(markdown: str, heading: str, rows: list[str]) -> str:
        if not rows:
            return markdown
        lines = markdown.splitlines(keepends=True)
        heading_idx = None
        for idx, line in enumerate(lines):
            if line.strip() == heading:
                heading_idx = idx
                break
        if heading_idx is None:
            return markdown + "\n" + "".join(rows)
        insert_idx = heading_idx + 1
        while insert_idx < len(lines):
            if lines[insert_idx].lstrip().startswith("| ---"):
                insert_idx += 1
                break
            insert_idx += 1
        lines[insert_idx:insert_idx] = rows
        return "".join(lines)

    content = insert_after_table_header(content, "## Run Log", [row])
    content = insert_after_table_header(content, "## Candidate Submissions", [item for item in candidates if item])
    path.write_text(content, encoding="utf-8")

    with path.open("a", encoding="utf-8") as file:
        file.write("\n### Latest Run Details\n\n")
        file.write("```json\n")
        file.write(
            json.dumps(
                {
                    "command": summary.get("command"),
                    "data": summary.get("data"),
                    "gpu": summary.get("gpu"),
                    "pseudo": summary.get("pseudo"),
                    "screening_results_path": summary.get("screening_results_path"),
                    "selected_candidates": summary.get("selected_candidates"),
                    "excluded_members": summary.get("excluded_members"),
                    "correlation_pruned_members": summary.get("correlation_pruned_members"),
                    "best_blend_name": summary.get("best_blend_name"),
                    "best_blend_oof_auc": summary.get("best_blend_oof_auc"),
                    "logit_coordinate_oof_auc": summary.get("logit_coordinate_oof_auc"),
                    "promoted_to_default": summary.get("promoted_to_default"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        file.write("\n```\n\n")


def run_aggressive_experiment(
    train: pd.DataFrame,
    test: pd.DataFrame,
    models: list[str],
    feature_sets: list[str],
    folds: int,
    iterations: int,
    screen_trials: int,
    screen_sample: int | None,
    top_configs: int,
    seeds: list[int],
    blend_samples: int,
    use_trackio: bool,
    trackio_space_id: str | None,
    verbose: bool = False,
    use_gpu: bool = False,
    gpu_devices: str = "0",
    pseudo_label: bool = False,
    pseudo_source: Path | None = None,
    pseudo_low: float = 0.015,
    pseudo_high: float = 0.985,
    pseudo_weight: float = 0.2,
    write_progress_md: Path | None = None,
    gpu_report: dict | None = None,
    experiment_plan: str = "aggressive_v4",
    output_prefix: str = AGGRESSIVE_V4_OUTPUT_PREFIX,
    promotion_threshold: float = AGGRESSIVE_V4_PROMOTION_THRESHOLD,
) -> dict:
    """Run a controlled-aggressive workflow with gates and progress logging."""
    output_dir = OUTPUT_DIR / output_prefix
    output_dir.mkdir(parents=True, exist_ok=True)
    target_rate = float(train[TARGET].mean())
    pseudo_rows = None
    pseudo_meta = None
    if pseudo_label:
        if pseudo_source is None:
            raise RuntimeError("--pseudo-label requires --pseudo-source.")
        pseudo_rows, pseudo_meta = load_pseudo_label_rows(test, pseudo_source, pseudo_low, pseudo_high)

    candidates = get_aggressive_search_candidates(
        models,
        feature_sets,
        screen_trials,
        use_gpu,
        gpu_devices,
        experiment_plan=experiment_plan,
    )
    screening_train = train
    if screen_sample and screen_sample < len(train):
        screening_train, _ = train_test_split(
            train,
            train_size=screen_sample,
            stratify=train[TARGET].astype(int),
            random_state=RANDOM_STATE,
        )
        screening_train = screening_train.reset_index(drop=True)

    adversarial_weight_cache: dict[tuple[str, int], tuple[np.ndarray, dict]] = {}

    def get_weights(frame: pd.DataFrame, feature_set: str, weighting: str) -> tuple[np.ndarray | None, str, dict | None]:
        if weighting != "adversarial":
            return None, "none", None
        key = (feature_set, len(frame))
        if key not in adversarial_weight_cache:
            adversarial_weight_cache[key] = compute_adversarial_sample_weight(frame, test, feature_set)
        weights, meta = adversarial_weight_cache[key]
        return weights, "adversarial", meta

    screening_results = []
    screening_excluded = []
    for idx, candidate in enumerate(candidates, start=1):
        run_name = f"screen_{idx:02d}_{candidate['candidate_name']}"
        weights, weight_name, adv_meta = get_weights(
            screening_train,
            candidate["feature_set"],
            candidate["weighting"],
        )
        result = fit_model_cv_predictions(
            train=screening_train,
            test=None,
            folds=folds,
            iterations=iterations,
            feature_set=candidate["feature_set"],
            model_type=candidate["model_type"],
            model_params=candidate["params"],
            cv_seed=RANDOM_STATE,
            run_name=run_name,
            output_dir=output_dir / "screen",
            use_trackio=use_trackio,
            trackio_space_id=trackio_space_id,
            verbose=verbose,
            sample_weight=weights,
            sample_weight_name=weight_name,
            extra_train=pseudo_rows,
            extra_sample_weight=pseudo_weight,
        )
        result.update(
            {
                "candidate_name": candidate["candidate_name"],
                "feature_set": candidate["feature_set"],
                "weighting": candidate["weighting"],
                "model_params": candidate["params"],
                "adversarial": adv_meta,
            }
        )
        screening_results.append(result)

    catboost_scores = [
        item["overall_oof_auc"]
        for item in screening_results
        if item["model_type"] == "catboost" and item.get("overall_oof_auc") is not None
    ]
    catboost_best = max(catboost_scores) if catboost_scores else None
    selected = []
    viable = []
    ranked_screening = sorted(screening_results, key=lambda row: row["overall_oof_auc"], reverse=True)
    for item in ranked_screening:
        reasons = prediction_sanity_issues(item, target_rate)
        if experiment_plan == "aggressive_v5" and item["model_type"] in {"lgbm", "xgb"}:
            if item["overall_oof_auc"] >= AGGRESSIVE_DIVERSITY_MEMBER_FLOOR:
                reasons = [reason for reason in reasons if not reason.startswith("low_auc:")]
        elif (
            item["model_type"] in {"lgbm", "xgb"}
            and catboost_best is not None
            and item["overall_oof_auc"] < catboost_best - 0.0007
        ):
            reasons.append(f"below_catboost_gate:{catboost_best - 0.0007:.6f}")
        if reasons:
            screening_excluded.append(
                {
                    "candidate_name": item["candidate_name"],
                    "model_type": item["model_type"],
                    "feature_set": item["feature_set"],
                    "overall_oof_auc": item["overall_oof_auc"],
                    "reasons": reasons,
                }
            )
            continue
        viable.append(item)

    if experiment_plan == "aggressive_v5":
        selected_keys = set()

        def add_selected(item: dict | None) -> None:
            if item is None or len(selected) >= top_configs:
                return
            key = item["candidate_name"]
            if key in selected_keys:
                return
            selected.append(item)
            selected_keys.add(key)

        add_selected(next((item for item in viable if item["model_type"] == "catboost"), None))
        for model_type in ("lgbm", "xgb"):
            add_selected(next((item for item in viable if item["model_type"] == model_type), None))
        for item in viable:
            add_selected(item)
            if len(selected) >= top_configs:
                break
    else:
        selected = viable[:top_configs]
    if not selected and screening_results:
        fallback = max(
            [item for item in screening_results if item["model_type"] == "catboost"] or screening_results,
            key=lambda row: row["overall_oof_auc"],
        )
        selected = [fallback]

    screening_frame = pd.DataFrame(
        [
            {
                "candidate_name": item["candidate_name"],
                "model_type": item["model_type"],
                "feature_set": item["feature_set"],
                "weighting": item["weighting"],
                "overall_oof_auc": item["overall_oof_auc"],
                "mean_fold_auc": item["mean_fold_auc"],
                "std_fold_auc": item["std_fold_auc"],
                "oof_prediction_mean": item.get("oof_prediction_mean"),
                "oof_prediction_std": item.get("oof_prediction_std"),
                "elapsed_seconds": item["elapsed_seconds"],
                "model_params": json.dumps(item["model_params"], sort_keys=True),
                "adversarial": json.dumps(item.get("adversarial"), sort_keys=True),
            }
            for item in screening_results
        ]
    ).sort_values("overall_oof_auc", ascending=False)
    screening_frame.to_csv(output_dir / "screening_results.csv", index=False)

    run_results = []
    full_weight_cache: dict[tuple[str, int], tuple[np.ndarray, dict]] = {}

    def get_full_weights(feature_set: str, weighting: str) -> tuple[np.ndarray | None, str, dict | None]:
        if weighting != "adversarial":
            return None, "pseudo" if pseudo_label else "none", None
        key = (feature_set, len(train))
        if key not in full_weight_cache:
            full_weight_cache[key] = compute_adversarial_sample_weight(train, test, feature_set)
        weights, meta = full_weight_cache[key]
        return weights, "adversarial+pseudo" if pseudo_label else "adversarial", meta

    for item in selected:
        for seed in seeds:
            run_name = f"fullcv_{item['candidate_name']}_seed_{seed}"
            weights, weight_name, adv_meta = get_full_weights(item["feature_set"], item["weighting"])
            result = fit_model_cv_predictions(
                train=train,
                test=test,
                folds=folds,
                iterations=iterations,
                feature_set=item["feature_set"],
                model_type=item["model_type"],
                model_params=item["model_params"],
                cv_seed=seed,
                run_name=run_name,
                output_dir=output_dir / "fullcv",
                use_trackio=use_trackio,
                trackio_space_id=trackio_space_id,
                verbose=verbose,
                sample_weight=weights,
                sample_weight_name=weight_name,
                extra_train=pseudo_rows,
                extra_sample_weight=pseudo_weight,
            )
            result.update(
                {
                    "candidate_name": item["candidate_name"],
                    "feature_set": item["feature_set"],
                    "weighting": item["weighting"],
                    "adversarial": adv_meta,
                    "pseudo_label": pseudo_label,
                    "pseudo_weight": pseudo_weight if pseudo_label else None,
                }
            )
            run_results.append(result)

    kept_results, excluded_members = split_member_results(
        run_results,
        target_rate,
        allow_diversity_low_auc=experiment_plan == "aggressive_v5",
    )
    correlation_pruned_members = []
    if experiment_plan == "aggressive_v5":
        kept_results, correlation_pruned_members = correlation_prune_members(kept_results)
    blend = search_blend_weights(
        train[TARGET].astype(int),
        [item["oof_prediction"] for item in kept_results],
        samples=blend_samples,
    )
    summary = write_ensemble_outputs(
        train,
        test,
        kept_results,
        blend,
        output_dir=output_dir,
        output_prefix=output_prefix,
        enable_logit_coordinate=experiment_plan == "aggressive_v5",
    )
    best_submission = submission_path_for_blend(
        output_dir,
        output_prefix,
        summary["best_blend_name"],
    )
    summary.update(
        {
            "run_timestamp": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
            "models": models,
            "feature_sets": feature_sets,
            "folds": folds,
            "iterations": iterations,
            "screen_trials": screen_trials,
            "screen_sample": screen_sample,
            "top_configs": top_configs,
            "seeds": seeds,
            "blend_samples": blend_samples,
            "experiment_plan": experiment_plan,
            "use_gpu": use_gpu,
            "gpu_devices": gpu_devices if use_gpu else None,
            "gpu": gpu_report,
            "data": {
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "target_rate": target_rate,
            },
            "pseudo_label": pseudo_label,
            "pseudo": pseudo_meta,
            "screening_results_path": str((output_dir / "screening_results.csv").relative_to(ROOT)),
            "screening_excluded": screening_excluded,
            "selected_candidates": [
                {
                    "candidate_name": item["candidate_name"],
                    "model_type": item["model_type"],
                    "feature_set": item["feature_set"],
                    "weighting": item["weighting"],
                    "screen_oof_auc": item["overall_oof_auc"],
                    "model_params": item["model_params"],
                }
                for item in selected
            ],
            "excluded_members": excluded_members,
            "correlation_pruned_members": correlation_pruned_members,
            "kept_member_count": len(kept_results),
            "raw_member_count": len(run_results),
            "promotion_threshold": promotion_threshold,
            "best_submission_path": str(best_submission.relative_to(ROOT)),
            "promoted_to_default": False,
            "promotion_blocked_reason": None,
        }
    )
    if pseudo_label:
        summary["promotion_blocked_reason"] = "pseudo_label_run"
    elif summary["best_blend_oof_auc"] >= promotion_threshold:
        shutil.copyfile(best_submission, OUTPUT_DIR / "submission_catboost.csv")
        shutil.copyfile(output_dir / f"{output_prefix}_oof_predictions.csv", OUTPUT_DIR / "oof_predictions.csv")
        with (OUTPUT_DIR / "model_results.json").open("w", encoding="utf-8") as file:
            json.dump({output_prefix: summary}, file, ensure_ascii=False, indent=2)
        summary["promoted_to_default"] = True
    else:
        summary["promotion_blocked_reason"] = "below_oof_threshold"

    with (output_dir / f"{output_prefix}_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    if write_progress_md is not None:
        append_aggressive_markdown(write_progress_md, summary)
    return summary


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


def greedy_forward_blend(
    y: pd.Series,
    oof_predictions: list[np.ndarray],
    random_state: int = RANDOM_STATE,
) -> dict:
    """Build a conservative deterministic greedy blend over OOF predictions."""
    matrix = np.column_stack(oof_predictions)
    scores = [roc_auc_score(y, matrix[:, idx]) for idx in range(matrix.shape[1])]
    best_idx = int(np.argmax(scores))
    weights = np.zeros(matrix.shape[1], dtype=float)
    weights[best_idx] = 1.0
    current_pred = matrix @ weights
    current_auc = float(roc_auc_score(y, current_pred))
    selected = [best_idx]
    alpha_grid = np.linspace(0.05, 0.5, 10)

    improved = True
    while improved and len(selected) < matrix.shape[1]:
        improved = False
        best_candidate_auc = current_auc
        best_candidate_weights = weights
        best_candidate_idx = None
        for idx in range(matrix.shape[1]):
            if idx in selected:
                continue
            for alpha in alpha_grid:
                trial_weights = weights * (1.0 - alpha)
                trial_weights[idx] += alpha
                trial_auc = float(roc_auc_score(y, matrix @ trial_weights))
                if trial_auc > best_candidate_auc + 1e-7:
                    best_candidate_auc = trial_auc
                    best_candidate_weights = trial_weights
                    best_candidate_idx = idx
        if best_candidate_idx is not None:
            weights = best_candidate_weights
            current_auc = best_candidate_auc
            selected.append(best_candidate_idx)
            improved = True

    return {
        "greedy_auc": float(current_auc),
        "greedy_weights": [float(value) for value in weights],
        "greedy_selected_indices": selected,
    }


def fit_stack_blend(
    y: pd.Series,
    oof_predictions: list[np.ndarray],
    test_predictions: list[np.ndarray],
    random_state: int = RANDOM_STATE,
) -> dict:
    """Fit a CV logistic stacker on member OOF predictions and return OOF/test predictions."""
    if LogisticRegression is None or len(oof_predictions) < 2:
        return {}
    matrix = np.column_stack(oof_predictions)
    test_matrix = np.column_stack(test_predictions)
    stack_oof = np.zeros(len(y), dtype=float)
    test_stack = np.zeros(test_matrix.shape[0], dtype=float)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    coefs = []
    for train_idx, valid_idx in splitter.split(matrix, y):
        model = LogisticRegression(C=0.2, max_iter=1000, solver="lbfgs")
        model.fit(matrix[train_idx], y.iloc[train_idx])
        stack_oof[valid_idx] = model.predict_proba(matrix[valid_idx])[:, 1]
        test_stack += model.predict_proba(test_matrix)[:, 1] / splitter.n_splits
        coefs.append(model.coef_[0].tolist())
    return {
        "stack_oof_auc": float(roc_auc_score(y, stack_oof)),
        "stack_oof_prediction": stack_oof,
        "stack_test_prediction": test_stack,
        "stack_coefficients": coefs,
    }


def logit_transform(prediction: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(prediction, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def sigmoid_transform(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -50, 50)))


def logit_coordinate_blend(
    y: pd.Series,
    oof_predictions: list[np.ndarray],
    test_predictions: list[np.ndarray],
) -> dict:
    """Greedily blend nonnegative member weights in logit space."""
    if len(oof_predictions) < 2:
        return {}
    oof_logits = np.column_stack([logit_transform(prediction) for prediction in oof_predictions])
    test_logits = np.column_stack([logit_transform(prediction) for prediction in test_predictions])
    single_scores = [
        float(roc_auc_score(y, sigmoid_transform(oof_logits[:, idx])))
        for idx in range(oof_logits.shape[1])
    ]
    best_idx = int(np.argmax(single_scores))
    weights = np.zeros(oof_logits.shape[1], dtype=float)
    weights[best_idx] = 1.0
    current_oof = sigmoid_transform(oof_logits @ weights)
    current_auc = float(roc_auc_score(y, current_oof))
    selected = [best_idx]
    alpha_grid = np.array([0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4], dtype=float)

    improved = True
    while improved and len(selected) < oof_logits.shape[1]:
        improved = False
        best_candidate_auc = current_auc
        best_candidate_weights = weights
        best_candidate_idx = None
        for idx in range(oof_logits.shape[1]):
            if idx in selected:
                continue
            for alpha in alpha_grid:
                trial_weights = weights * (1.0 - alpha)
                trial_weights[idx] += alpha
                trial_oof = sigmoid_transform(oof_logits @ trial_weights)
                trial_auc = float(roc_auc_score(y, trial_oof))
                if trial_auc > best_candidate_auc + 1e-7:
                    best_candidate_auc = trial_auc
                    best_candidate_weights = trial_weights
                    best_candidate_idx = idx
        if best_candidate_idx is not None:
            weights = best_candidate_weights
            current_auc = best_candidate_auc
            selected.append(best_candidate_idx)
            improved = True

    return {
        "logit_coordinate_oof_auc": float(current_auc),
        "logit_coordinate_oof_prediction": sigmoid_transform(oof_logits @ weights),
        "logit_coordinate_test_prediction": sigmoid_transform(test_logits @ weights),
        "logit_coordinate_weights": [float(value) for value in weights],
        "logit_coordinate_selected_indices": selected,
    }


def write_ensemble_outputs(
    train: pd.DataFrame,
    test: pd.DataFrame,
    run_results: list[dict],
    blend: dict,
    output_dir: Path,
    output_prefix: str,
    enable_logit_coordinate: bool = False,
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
    rank_oof = rank_average_predictions([item["oof_prediction"] for item in run_results])
    rank_test = rank_average_predictions([item["test_prediction"] for item in run_results])
    greedy = greedy_forward_blend(y, [item["oof_prediction"] for item in run_results])
    greedy_weights = np.array(greedy["greedy_weights"], dtype=float)
    greedy_oof = oof_matrix @ greedy_weights
    greedy_test = test_matrix @ greedy_weights
    stack = fit_stack_blend(
        y,
        [item["oof_prediction"] for item in run_results],
        [item["test_prediction"] for item in run_results],
    )
    logit_coordinate = (
        logit_coordinate_blend(
            y,
            [item["oof_prediction"] for item in run_results],
            [item["test_prediction"] for item in run_results],
        )
        if enable_logit_coordinate
        else {}
    )

    weighted_auc = float(roc_auc_score(y, weighted_oof))
    equal_auc = float(roc_auc_score(y, equal_oof))
    rank_auc = float(roc_auc_score(y, rank_oof))
    greedy_auc = float(roc_auc_score(y, greedy_oof))
    blend_scores = {
        "weighted": weighted_auc,
        "equal": equal_auc,
        "rank": rank_auc,
        "greedy": greedy_auc,
    }
    if stack:
        blend_scores["stack"] = stack["stack_oof_auc"]
    if logit_coordinate:
        blend_scores["logit_coordinate"] = logit_coordinate["logit_coordinate_oof_auc"]
    best_blend_name = max(blend_scores, key=blend_scores.get)

    oof_frame = pd.DataFrame(
        {
            ID_COL: train[ID_COL],
            TARGET: y,
            "oof_prediction": weighted_oof,
            "equal_oof_prediction": equal_oof,
            "rank_oof_prediction": rank_oof,
            "greedy_oof_prediction": greedy_oof,
        }
    )
    if stack:
        oof_frame["stack_oof_prediction"] = stack["stack_oof_prediction"]
    if logit_coordinate:
        oof_frame["logit_coordinate_oof_prediction"] = logit_coordinate["logit_coordinate_oof_prediction"]
    test_member_frame = pd.DataFrame({ID_COL: test[ID_COL]})
    for item in run_results:
        column = safe_column_name(item["run_name"])
        oof_frame[f"member_{column}"] = item["oof_prediction"]
        test_member_frame[f"member_{column}"] = item["test_prediction"]
    oof_frame.to_csv(output_dir / f"{output_prefix}_oof_predictions.csv", index=False)
    test_member_frame.to_csv(output_dir / f"{output_prefix}_member_test_predictions.csv", index=False)
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: weighted_test}).to_csv(
        output_dir / f"{output_prefix}_submission.csv", index=False
    )
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: equal_test}).to_csv(
        output_dir / f"{output_prefix}_equal_submission.csv", index=False
    )
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: rank_test}).to_csv(
        output_dir / f"{output_prefix}_rank_submission.csv", index=False
    )
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: greedy_test}).to_csv(
        output_dir / f"{output_prefix}_greedy_submission.csv", index=False
    )
    if stack:
        pd.DataFrame({ID_COL: test[ID_COL], TARGET: stack["stack_test_prediction"]}).to_csv(
            output_dir / f"{output_prefix}_stack_submission.csv", index=False
        )
    if logit_coordinate:
        pd.DataFrame({ID_COL: test[ID_COL], TARGET: logit_coordinate["logit_coordinate_test_prediction"]}).to_csv(
            output_dir / f"{output_prefix}_logit_coordinate_submission.csv", index=False
        )

    summary = {
        "output_prefix": output_prefix,
        "weighted_oof_auc": weighted_auc,
        "equal_oof_auc": equal_auc,
        "rank_oof_auc": rank_auc,
        "greedy_oof_auc": greedy_auc,
        "stack_oof_auc": stack.get("stack_oof_auc") if stack else None,
        "logit_coordinate_oof_auc": (
            logit_coordinate.get("logit_coordinate_oof_auc") if logit_coordinate else None
        ),
        "best_blend_name": best_blend_name,
        "best_blend_oof_auc": blend_scores[best_blend_name],
        "best_weights": blend["best_weights"],
        "equal_weights": blend["equal_weights"],
        "greedy_weights": greedy["greedy_weights"],
        "greedy_selected_indices": greedy["greedy_selected_indices"],
        "stack_coefficients": stack.get("stack_coefficients") if stack else None,
        "logit_coordinate_weights": (
            logit_coordinate.get("logit_coordinate_weights") if logit_coordinate else None
        ),
        "logit_coordinate_selected_indices": (
            logit_coordinate.get("logit_coordinate_selected_indices") if logit_coordinate else None
        ),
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

    if summary["weighted_oof_auc"] >= CURRENT_ENSEMBLE_OOF_AUC + PROMOTION_MARGIN:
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
    use_trackio: bool = False,
    trackio_space_id: str | None = None,
) -> dict:
    """Train one CatBoost model on all training rows and predict the test set."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y = train[TARGET].astype(int)
    features, test_features = build_feature_frames(train, test, feature_set)
    if feature_set == "sequence_te":
        features = target_encode_training_frame(features, y)
        test_features = target_encode_frames(features, y, test_features)

    categorical = categorical_columns(features)
    categorical_indices = [features.columns.get_loc(column) for column in categorical]
    params = get_catboost_params(
        iterations,
        random_seed=seed,
        overrides=catboost_overrides,
    )
    params["verbose"] = 100 if verbose else False
    start_time = time.time()
    trackio_run = maybe_start_trackio(
        TRACKIO_PROJECT,
        run_name,
        {
            "model_type": "catboost_full_train",
            "iterations": iterations,
            "feature_set": feature_set,
            "seed": seed,
            **catboost_overrides,
        },
        enabled=use_trackio,
        space_id=trackio_space_id,
    )
    model = get_catboost_classifier()(**params)
    try:
        model.fit(
            features,
            y,
            cat_features=categorical_indices,
            verbose=100 if verbose else False,
        )
    except Exception as exc:
        trackio_alert(trackio_run, "Full train failed", f"{run_name}: {exc}", "error")
        if trackio_run is not None:
            trackio_run.finish()
        raise
    test_prediction = model.predict_proba(test_features)[:, 1]
    validate_prediction_vector(test_prediction, run_name, trackio_run)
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
    if trackio_run is not None:
        trackio_run.log(
            {
                "elapsed_seconds": elapsed_seconds,
                "prediction_min": result["prediction_min"],
                "prediction_max": result["prediction_max"],
                "prediction_mean": result["prediction_mean"],
                "best_iteration": get_best_iteration(model) or iterations,
            }
        )
        trackio_run.finish()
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
    use_trackio: bool = False,
    trackio_space_id: str | None = None,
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
                use_trackio=use_trackio,
                trackio_space_id=trackio_space_id,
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
    features, _ = build_feature_frames(train, None, feature_set)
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
        model = get_catboost_classifier()(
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
    features, _ = build_feature_frames(train, None, feature_set)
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
        categorical = categorical_columns(fold_train)
        if feature_set == "sequence_te":
            fold_train = target_encode_training_frame(fold_train, y.iloc[train_idx])
            fold_valid = target_encode_frames(
                features.iloc[train_idx], y.iloc[train_idx], fold_valid
            )
            categorical = categorical_columns(fold_train)
        categorical_indices = [fold_train.columns.get_loc(column) for column in categorical]
        params = get_catboost_params(iterations, RANDOM_STATE + fold, catboost_overrides)
        params["verbose"] = False
        model = get_catboost_classifier()(**params)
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
        choices=sorted(ALL_FEATURE_SETS),
        default="extended",
    )
    parser.add_argument("--download-data", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--data-check", action="store_true")
    parser.add_argument(
        "--gpu-check",
        action="store_true",
        help="Run nvidia-smi and tiny library GPU smoke tests, then exit.",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail before training unless GPU preflight passes; no CPU fallback.",
    )
    parser.add_argument(
        "--gpu-devices",
        type=str,
        default="0",
        help="GPU device string for CatBoost when --require-gpu is set.",
    )
    parser.add_argument(
        "--experiment-plan",
        choices=["leaderboard_v2", "aggressive_v4", "aggressive_v5"],
        default=None,
        help="Run a predefined leaderboard improvement workflow.",
    )
    parser.add_argument("--models", type=str, default="catboost,lgbm,xgb")
    parser.add_argument("--screen-trials", type=int, default=40)
    parser.add_argument("--screen-sample", type=int, default=None)
    parser.add_argument("--top-configs", type=int, default=6)
    parser.add_argument(
        "--skip-screen",
        action="store_true",
        help="Skip leaderboard_v2 screening and use each selected model family's first curated config.",
    )
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--tune-sample", type=int, default=120000)
    parser.add_argument("--use-trackio", action="store_true")
    parser.add_argument("--trackio-space-id", type=str, default=None)
    parser.add_argument("--best-from-tuning", action="store_true")
    parser.add_argument("--use-best-params", action="store_true")
    parser.add_argument("--catboost-params-json", type=str, default=None)
    parser.add_argument("--compare-feature-sets", action="store_true")
    parser.add_argument(
        "--feature-sets",
        type=str,
        default="extended,sequence,sequence_te",
        help="Comma-separated feature sets for --compare-feature-sets or aggressive plans.",
    )
    parser.add_argument("--seed-ensemble", action="store_true")
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help=(
            "Comma-separated CV/model seeds. Defaults to "
            f"{','.join(str(seed) for seed in ENSEMBLE_SEEDS)}; small leaderboard_v2 smoke runs use "
            f"{RANDOM_STATE} unless this is set."
        ),
    )
    parser.add_argument("--param-ensemble", action="store_true")
    parser.add_argument("--param-top-n", type=int, default=2)
    parser.add_argument("--param-screen-sample", type=int, default=120000)
    parser.add_argument("--param-screen-iterations", type=int, default=450)
    parser.add_argument("--param-cv-seed", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--blend-samples",
        type=int,
        default=None,
        help="Dirichlet blend candidates. Defaults to 6000; small leaderboard_v2 smoke runs use 200.",
    )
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
    parser.add_argument("--pseudo-label", action="store_true")
    parser.add_argument("--pseudo-source", type=str, default=None)
    parser.add_argument("--pseudo-low", type=float, default=0.015)
    parser.add_argument("--pseudo-high", type=float, default=0.985)
    parser.add_argument("--pseudo-weight", type=float, default=0.2)
    parser.add_argument("--write-progress-md", type=str, default=None)
    args = parser.parse_args()

    if args.download_data:
        try:
            result = download_data(force=args.force_download)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        return

    require_core_dependencies()
    selected_models = normalize_model_list(args.models)
    if args.gpu_check:
        report = check_gpu_readiness(selected_models, args.gpu_devices, require_gpu=args.require_gpu)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.require_gpu and report["status"] != "ok":
            raise SystemExit(1)
        return
    gpu_report = None
    gpu_experiment_plans = {"leaderboard_v2", "aggressive_v4", "aggressive_v5"}
    if args.require_gpu and args.experiment_plan not in gpu_experiment_plans and not args.data_check:
        print(
            "Error: --require-gpu is currently supported for --gpu-check and "
            "--experiment-plan leaderboard_v2/aggressive_v4/aggressive_v5.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if args.require_gpu and args.experiment_plan in gpu_experiment_plans:
        gpu_report = check_gpu_readiness(selected_models, args.gpu_devices, require_gpu=True)
        print(json.dumps(gpu_report, ensure_ascii=False, indent=2))
        if gpu_report["status"] != "ok":
            raise SystemExit(1)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    if args.data_check:
        report = check_data(train, test)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    default_seeds = parse_int_list(args.seeds) if args.seeds else ENSEMBLE_SEEDS
    default_blend_samples = args.blend_samples if args.blend_samples is not None else 6000
    summary = save_eda(train)
    print(json.dumps(summary, indent=2))
    if args.eda_only:
        return
    if args.experiment_plan == "leaderboard_v2":
        smoke_like_plan = (
            args.seeds is None
            and args.blend_samples is None
            and args.screen_sample is not None
            and args.screen_sample <= 10000
            and args.iterations <= 50
            and args.folds <= 2
        )
        experiment_seeds = [RANDOM_STATE] if smoke_like_plan else (
            default_seeds
        )
        experiment_blend_samples = 200 if smoke_like_plan else (
            default_blend_samples
        )
        result = run_leaderboard_experiment(
            train=train,
            test=test,
            models=selected_models,
            folds=args.folds,
            iterations=args.iterations,
            screen_trials=args.screen_trials,
            screen_sample=args.screen_sample,
            top_configs=args.top_configs,
            seeds=experiment_seeds,
            blend_samples=experiment_blend_samples,
            use_trackio=args.use_trackio,
            trackio_space_id=args.trackio_space_id,
            verbose=args.verbose_train,
            use_gpu=args.require_gpu,
            gpu_devices=args.gpu_devices,
            skip_screen=args.skip_screen,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.experiment_plan in {"aggressive_v4", "aggressive_v5"}:
        if args.feature_sets == "extended,sequence,sequence_te":
            default_feature_sets = (
                "extended,extended_v5_compact"
                if args.experiment_plan == "aggressive_v5"
                else "extended,extended_stats,stint_history_v3"
            )
        else:
            default_feature_sets = args.feature_sets
        feature_sets = parse_feature_set_list(default_feature_sets)
        output_prefix = (
            AGGRESSIVE_V5_OUTPUT_PREFIX
            if args.experiment_plan == "aggressive_v5"
            else AGGRESSIVE_V4_OUTPUT_PREFIX
        )
        promotion_threshold = (
            AGGRESSIVE_V5_PROMOTION_THRESHOLD
            if args.experiment_plan == "aggressive_v5"
            else AGGRESSIVE_V4_PROMOTION_THRESHOLD
        )
        result = run_aggressive_experiment(
            train=train,
            test=test,
            models=selected_models,
            feature_sets=feature_sets,
            folds=args.folds,
            iterations=args.iterations,
            screen_trials=args.screen_trials,
            screen_sample=args.screen_sample,
            top_configs=args.top_configs,
            seeds=default_seeds,
            blend_samples=default_blend_samples,
            use_trackio=args.use_trackio,
            trackio_space_id=args.trackio_space_id,
            verbose=args.verbose_train,
            use_gpu=args.require_gpu,
            gpu_devices=args.gpu_devices,
            pseudo_label=args.pseudo_label,
            pseudo_source=resolve_project_path(args.pseudo_source),
            pseudo_low=args.pseudo_low,
            pseudo_high=args.pseudo_high,
            pseudo_weight=args.pseudo_weight,
            write_progress_md=resolve_project_path(args.write_progress_md),
            gpu_report=gpu_report,
            experiment_plan=args.experiment_plan,
            output_prefix=output_prefix,
            promotion_threshold=promotion_threshold,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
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
            seeds=default_seeds,
            blend_samples=default_blend_samples,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if args.full_train_ensemble:
        summary = run_full_train_ensemble(
            train=train,
            test=test,
            iterations=args.iterations,
            feature_set=args.feature_set,
            seeds=default_seeds,
            verbose=args.verbose_train,
            use_trackio=args.use_trackio,
            trackio_space_id=args.trackio_space_id,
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
            blend_samples=default_blend_samples,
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
