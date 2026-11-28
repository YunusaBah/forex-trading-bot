"""Local classifier with purged chronological holdout and rolling walk-forward validation."""
from __future__ import annotations
from dataclasses import dataclass
import joblib
import os
import tempfile
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from .features import FEATURE_COLUMNS, build_features

@dataclass
class ModelResult:
    model: RandomForestClassifier
    metrics: dict
    feature_columns: list[str]

def make_dataset(frame: pd.DataFrame, horizon: int = 3, threshold: float = 0.0005):
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    features = build_features(frame)
    future_return = frame["close"].shift(-horizon) / frame["close"] - 1
    labels = pd.Series(np.select(
        [future_return > threshold, future_return < -threshold], [1, -1], default=0
    ), index=frame.index, dtype="float64")
    # Final horizon rows have no observed target; never label them HOLD.
    labels = labels.where(future_return.notna())
    data = features.replace([np.inf, -np.inf], np.nan).copy()
    data["target"] = labels
    data = data.dropna(subset=FEATURE_COLUMNS + ["target"])
    return data[FEATURE_COLUMNS], data["target"].astype(int)

def _new_model(random_state: int = 17):
    return RandomForestClassifier(
        n_estimators=150, max_depth=5, min_samples_leaf=8,
        class_weight="balanced_subsample", random_state=random_state, n_jobs=1,
    )

def train_chronological(frame: pd.DataFrame, test_fraction: float = 0.2,
                         random_state: int = 17, horizon: int = 3) -> ModelResult:
    if not 0.1 <= test_fraction <= 0.4:
        raise ValueError("test_fraction must be between 0.1 and 0.4")
    x, y = make_dataset(frame, horizon=horizon)
    if len(x) < 100:
        raise ValueError("At least 100 labelled rows are required for model training")
    split = int(len(x) * (1 - test_fraction))
    train_end = split - horizon
    if train_end < 50 or len(x) - split < 20:
        raise ValueError("Insufficient chronological train/test rows")
    if y.iloc[:train_end].nunique() < 2:
        raise ValueError("Training window contains fewer than two target classes")
    model = _new_model(random_state)
    model.fit(x.iloc[:train_end], y.iloc[:train_end])
    pred = model.predict(x.iloc[split:])
    metrics = {
        "train_rows": int(train_end), "test_rows": int(len(x) - split),
        "accuracy": float(accuracy_score(y.iloc[split:], pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y.iloc[split:], pred)),
        "test_start_index": (int(x.index[split]) if isinstance(x.index[split], (int, np.integer)) else str(x.index[split])),
        "label_horizon_bars": int(horizon), "embargo_bars": int(horizon),
        "classes": [int(c) for c in model.classes_],
    }
    return ModelResult(model, metrics, FEATURE_COLUMNS.copy())

def walk_forward_validate(frame: pd.DataFrame, horizon: int = 3,
                          train_window: int = 500, test_window: int = 200,
                          threshold: float = 0.0005, random_state: int = 17,
                          max_folds: int = 10) -> dict:
    """Rolling, strictly past-only folds. Purge horizon rows before each test fold."""
    if horizon < 1 or train_window < 100 or test_window < 20:
        raise ValueError("Use horizon >= 1, train_window >= 100 and test_window >= 20")
    if isinstance(max_folds, bool) or not isinstance(max_folds, int) or not 1 <= max_folds <= 20:
        raise ValueError("max_folds must be an integer between 1 and 20")
    x, y = make_dataset(frame, horizon=horizon, threshold=threshold)
    predictions = pd.DataFrame(index=x.index, columns=["prediction", "p_sell", "p_hold", "p_buy"])
    folds, fold_no, start = [], 0, train_window + horizon
    while start < len(x) and len(folds) < max_folds:
        train_end = start - horizon
        train_start = max(0, train_end - train_window)
        test_end = min(start + test_window, len(x))
        if train_end - train_start < 100:
            start = test_end
            continue
        x_train, y_train = x.iloc[train_start:train_end], y.iloc[train_start:train_end]
        x_test, y_test = x.iloc[start:test_end], y.iloc[start:test_end]
        if y_train.nunique() < 2:
            start = test_end
            continue
        model = _new_model(random_state + fold_no)
        model.fit(x_train, y_train)
        probs = model.predict_proba(x_test)
        for cls, col in {-1: "p_sell", 0: "p_hold", 1: "p_buy"}.items():
            if cls in model.classes_:
                predictions.loc[x_test.index, col] = probs[:, list(model.classes_).index(cls)]
        pred = model.predict(x_test)
        predictions.loc[x_test.index, "prediction"] = pred
        folds.append({
            "fold": fold_no + 1, "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)), "test_start": str(x_test.index[0]),
            "test_end": str(x_test.index[-1]),
            "accuracy": float(accuracy_score(y_test, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        })
        fold_no += 1
        start = test_end
    scored = predictions["prediction"].notna()
    if not scored.any():
        raise ValueError("Not enough history to produce a walk-forward fold")
    y_scored = y.loc[scored]
    p_scored = predictions.loc[scored, "prediction"].astype(int)
    return {
        "metrics": {
            "folds": len(folds), "oos_rows": int(scored.sum()),
            "accuracy": float(accuracy_score(y_scored, p_scored)),
            "balanced_accuracy": float(balanced_accuracy_score(y_scored, p_scored)),
            "horizon_bars": int(horizon), "purge_bars": int(horizon),
            "train_window": int(train_window), "test_window": int(test_window),
            "max_folds": int(max_folds),
        },
        "folds": folds,
        "predictions": [
            {"index": str(ix), "prediction": int(row["prediction"]),
             "p_sell": _num(row["p_sell"]), "p_hold": _num(row["p_hold"]),
             "p_buy": _num(row["p_buy"])}
            for ix, row in predictions.loc[scored].iterrows()
        ],
        "warning": "Historical out-of-sample diagnostics only; not a calibrated probability of profit.",
    }

def _num(value):
    return None if pd.isna(value) else float(value)

def save_model(result: ModelResult, path: str):
    """Atomically persist a model bundle to avoid partial files on restart."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix=".fais-model-", suffix=".tmp", dir=directory)
    os.close(fd)
    try:
        joblib.dump({"model": result.model, "features": result.feature_columns,
                     "metrics": result.metrics}, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)

def load_model(path: str):
    return joblib.load(path)
