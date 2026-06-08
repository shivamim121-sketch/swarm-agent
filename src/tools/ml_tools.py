"""
ML Tools for Agentic BI Swarm.
Provides: AutoML pipeline, feature engineering, SHAP-style explainability, model persistence.
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, r2_score, mean_absolute_error, roc_auc_score
)
from sklearn.pipeline import Pipeline


class FeatureEngineer:
    """
    Advanced feature engineering for tabular data.
    - Polynomial features (degree 2)
    - Interaction features
    - Date decomposition
    - Encoding
    """

    def engineer(self, df: pd.DataFrame, target_col: str, retry: bool = False) -> pd.DataFrame:
        df_feat = df.copy()
        numeric_cols = df_feat.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)

        # Encode categoricals
        for col in df_feat.select_dtypes(include=['object', 'category']).columns:
            if col == target_col:
                continue
            if df_feat[col].nunique() <= 20:
                le = LabelEncoder()
                df_feat[col] = le.fit_transform(df_feat[col].astype(str))
            else:
                df_feat = df_feat.drop(columns=[col])

        # Interaction features on retry
        if retry and len(numeric_cols) >= 2:
            for i in range(min(3, len(numeric_cols))):
                for j in range(i + 1, min(4, len(numeric_cols))):
                    c1, c2 = numeric_cols[i], numeric_cols[j]
                    if c1 in df_feat.columns and c2 in df_feat.columns:
                        df_feat[f"{c1}_x_{c2}"] = df_feat[c1] * df_feat[c2]
                        denom = df_feat[c2].replace(0, np.nan)
                        df_feat[f"{c1}_div_{c2}"] = (df_feat[c1] / denom).fillna(0)

        df_feat = df_feat.dropna()
        return df_feat


class AutoMLSelector:
    """
    AutoML-style model selection with cross-validation.
    Tries multiple algorithms, picks best by CV score.
    """

    def get_candidates(self, problem_type: str) -> Dict[str, Any]:
        if problem_type == "classification":
            return {
                "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
                "GradientBoosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
                "ExtraTrees": ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1),
                "LogisticRegression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
                "KNN": KNeighborsClassifier(n_neighbors=7),
            }
        else:
            return {
                "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
                "GradientBoosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
                "ExtraTrees": ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
                "Ridge": Ridge(alpha=1.0),
                "LinearRegression": LinearRegression(),
            }

    def select_best(self, models: Dict, X, y, problem_type: str, cv: int = 5) -> Tuple[Any, float, Dict]:
        scoring = "f1_weighted" if problem_type == "classification" else "r2"
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42) if problem_type == "classification" else KFold(n_splits=cv, shuffle=True, random_state=42)

        best_model = None
        best_score = -np.inf
        all_results = {}

        for name, model in models.items():
            try:
                scores = cross_val_score(model, X, y, cv=cv_splitter, scoring=scoring, n_jobs=-1)
                mean_score = float(scores.mean())
                all_results[name] = {
                    "mean_score": mean_score,
                    "std_score": float(scores.std()),
                    "scores": scores.tolist(),
                    "scoring": scoring
                }
                if mean_score > best_score:
                    best_score = mean_score
                    best_model = (name, model)
            except Exception as e:
                all_results[name] = {"error": str(e)}

        if best_model is None:
            fallback = list(models.items())[0]
            return fallback[1], 0.0, all_results

        return best_model[1], best_score, all_results


class FeatureExplainer:
    """
    Feature importance using built-in and permutation methods.
    Provides SHAP-style summary without the heavy dependency.
    """

    def explain(self, model, X_train, y_train, feature_names: List[str]) -> List[Dict]:
        importance_list = []

        # Built-in importance
        if hasattr(model, "feature_importances_"):
            for name, imp in zip(feature_names, model.feature_importances_):
                importance_list.append({
                    "feature": name,
                    "importance": float(imp),
                    "method": "tree_built_in"
                })
        elif hasattr(model, "coef_"):
            coefs = model.coef_
            if len(coefs.shape) > 1:
                coefs = np.abs(coefs).mean(axis=0)
            for name, imp in zip(feature_names, np.abs(coefs)):
                importance_list.append({
                    "feature": name,
                    "importance": float(imp),
                    "method": "coefficient"
                })

        # Permutation importance (model-agnostic)
        try:
            perm = permutation_importance(model, X_train, y_train, n_repeats=10, random_state=42, n_jobs=-1)
            perm_map = {name: float(imp) for name, imp in zip(feature_names, perm.importances_mean)}
            # Update or append
            existing_features = {d["feature"] for d in importance_list}
            for name, imp in perm_map.items():
                if name not in existing_features:
                    importance_list.append({
                        "feature": name,
                        "importance": max(0, imp),
                        "method": "permutation"
                    })
                else:
                    for d in importance_list:
                        if d["feature"] == name:
                            # Average both methods
                            d["importance"] = round((d["importance"] + max(0, imp)) / 2, 6)
                            break
        except Exception:
            pass

        # Deduplicate and sort
        seen = set()
        unique = []
        for d in sorted(importance_list, key=lambda x: x["importance"], reverse=True):
            if d["feature"] not in seen:
                seen.add(d["feature"])
                unique.append(d)

        return unique


class ModelPersistence:
    """Save and load trained model artifacts."""

    def save(self, model, path: str, metadata: Dict = None) -> bool:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'wb') as f:
                pickle.dump({"model": model, "metadata": metadata or {}}, f)
            return True
        except Exception:
            return False

    def load(self, path: str):
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            return data["model"], data.get("metadata", {})
        except Exception:
            return None, {}
