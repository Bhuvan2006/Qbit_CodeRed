"""Classical baselines."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def logistic(seed=0):
    return LogisticRegression(class_weight="balanced", max_iter=2000, C=0.1, random_state=seed)


def random_forest(seed=0):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                  class_weight="balanced_subsample", random_state=seed)


def xgboost(y_train, seed=0):
    spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    return XGBClassifier(n_estimators=600, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0,
                         scale_pos_weight=np.sqrt(spw), eval_metric="aucpr",
                         tree_method="hist", n_jobs=-1, random_state=seed)


def isolation_forest(seed=0):
    return IsolationForest(n_estimators=300, contamination="auto", random_state=seed, n_jobs=-1)
