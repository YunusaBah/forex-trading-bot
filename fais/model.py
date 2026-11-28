"""Local sklearn classifier with chronological holdout and a horizon embargo."""
from __future__ import annotations
from dataclasses import dataclass
import joblib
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
    features = build_features(frame)
    future_return = frame["close"].shift(-horizon)/frame["close"] - 1
    labels = pd.Series(np.select([future_return > threshold, future_return < -threshold],
                                 [1,-1], default=0), index=frame.index)
    data = features.copy()
    data["target"] = labels
    data = data.replace([np.inf,-np.inf],np.nan).dropna()
    return data[FEATURE_COLUMNS], data["target"].astype(int)

def train_chronological(frame: pd.DataFrame, test_fraction: float = 0.2,
                         random_state: int = 17, horizon: int = 3) -> ModelResult:
    x, y = make_dataset(frame, horizon=horizon)
    if len(x) < 100:
        raise ValueError("At least 100 labelled rows are required for model training")
    split = int(len(x)*(1-test_fraction))
    train_end = split-horizon  # embargo: training labels must not overlap test period
    if train_end < 50 or len(x)-split < 20:
        raise ValueError("Insufficient chronological train/test rows")
    model = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=8,
        class_weight="balanced_subsample", random_state=random_state, n_jobs=-1)
    model.fit(x.iloc[:train_end], y.iloc[:train_end])
    pred = model.predict(x.iloc[split:])
    metrics = {"train_rows":train_end,"test_rows":len(x)-split,
        "accuracy":float(accuracy_score(y.iloc[split:],pred)),
        "balanced_accuracy":float(balanced_accuracy_score(y.iloc[split:],pred)),
        "test_start_index":int(x.index[split]),"label_horizon_bars":horizon,
        "embargo_bars":horizon}
    return ModelResult(model,metrics,FEATURE_COLUMNS.copy())

def save_model(result: ModelResult, path: str):
    joblib.dump({"model":result.model,"features":result.feature_columns,"metrics":result.metrics},path)

def load_model(path: str):
    return joblib.load(path)
