"""
ML Engineer Agent - Week 4 (Production Grade).
AutoML model selection, feature engineering, explainability, model comparison.
Dependencies: data_engineer (cleaned_data) + statistician (eda_report).
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, r2_score, mean_absolute_error
)
from .base_agent import Agent
from src.tools.ml_tools import FeatureEngineer, AutoMLSelector, FeatureExplainer, ModelPersistence


class MLEngineerAgent(Agent):
    """
    ML Engineer Agent:
    - Auto-detects problem type (classification / regression)
    - AutoML: tries 5 models, picks best by F1-weighted or R2
    - Feature engineering with interactions on retry
    - SHAP-style permutation importance
    - Model persistence to disk
    - Quality gate: classification F1 > 0.6, regression R2 > 0.5
    """

    def __init__(self, config=None):
        super().__init__("ml_engineer", config)
        self.feature_engineer = FeatureEngineer()
        self.automl = AutoMLSelector()
        self.explainer = FeatureExplainer()
        self.persistence = ModelPersistence()
        self.scaler = StandardScaler()

    def execute(self, message_board, retry=False):
        data = message_board.get("data_engineer", "cleaned_data")
        if not data or "dataframe" not in data:
            return self._error("No cleaned data from Data Engineer")

        df = data["dataframe"]
        schema = data.get("schema", {})

        if df.empty or len(df) < 20:
            return self._error("Dataset too small for modeling (need ≥ 20 rows)")

        # ── Step 1: Detect problem type & target ──────────────────────────
        problem_type, target_col = self._detect_problem(df, schema)
        if not target_col:
            return self._error("Could not auto-detect target column")

        # ── Step 2: Feature engineering ───────────────────────────────────
        df_feat = self.feature_engineer.engineer(df, target_col, retry=retry)
        if df_feat.empty:
            return self._error("Feature engineering produced empty dataset")

        # ── Step 3: Prepare X, y ──────────────────────────────────────────
        X, y, le = self._prepare_xy(df_feat, target_col, problem_type)
        if X is None or len(X) < 10:
            return self._error("Failed to prepare X/y matrices")

        feature_names = X.columns.tolist()

        # ── Step 4: Train/test split ───────────────────────────────────────
        stratify = y if problem_type == "classification" else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify
        )

        # ── Step 5: Scale ─────────────────────────────────────────────────
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)

        # ── Step 6: AutoML ────────────────────────────────────────────────
        candidates = self.automl.get_candidates(problem_type)
        best_model, best_cv, all_results = self.automl.select_best(
            candidates, X_train_s, y_train, problem_type, cv=5
        )

        # ── Step 7: Final fit & metrics ───────────────────────────────────
        best_model.fit(X_train_s, y_train)
        preds = best_model.predict(X_test_s)
        metrics = self._metrics(y_test, preds, problem_type)

        # ── Step 8: Feature importance ────────────────────────────────────
        feature_importance = self.explainer.explain(best_model, X_train_s, y_train, feature_names)

        # ── Step 9: Save model ────────────────────────────────────────────
        model_path = "outputs/models/best_model.pkl"
        self.persistence.save(best_model, model_path, {
            "model_name": type(best_model).__name__,
            "problem_type": problem_type,
            "target_col": target_col,
            "feature_names": feature_names,
            "metrics": metrics
        })

        # ── Step 10: Comparison report ────────────────────────────────────
        comparison = self._build_comparison(all_results, metrics, type(best_model).__name__)
        quality_score = self._quality_score(metrics, problem_type)

        return {
            "type": "models",
            "data": {
                "problem_type": problem_type,
                "target_column": target_col,
                "model_name": type(best_model).__name__,
                "metrics": metrics,
                "feature_importance": feature_importance,
                "cv_score": float(best_cv),
                "all_model_results": all_results,
                "comparison_report": comparison,
                "quality_score": quality_score,
                "model_object": best_model,
                "scaler": self.scaler,
                "feature_columns": feature_names,
                "train_size": len(X_train),
                "test_size": len(X_test),
                "model_path": model_path
            }
        }

    # ── Helpers ───────────────────────────────────────────────────────────

    def _error(self, msg: str) -> dict:
        return {
            "type": "models",
            "data": {
                "quality_score": 0,
                "error": msg,
                "metrics": {},
                "feature_importance": [],
                "problem_type": "unknown",
                "model_name": "None"
            }
        }

    def _detect_problem(self, df, schema):
        """Auto-detect: prefer binary classification, then categorical, then regression."""
        priority = []

        for col in df.columns:
            col_lower = col.lower()
            # Skip IDs
            if col_lower.endswith(("_id", "id", "number", "code", "index")):
                continue
            # Skip if column name is an index proxy
            if col_lower in ("customer_id", "transaction_id", "user_id"):
                continue

            n_unique = df[col].nunique()
            dtype = df[col].dtype

            if n_unique == 2:
                # Binary target — highest priority
                priority.append((4, "classification", col))
            elif pd.api.types.is_object_dtype(dtype) and 2 < n_unique <= 10:
                priority.append((3, "classification", col))
            elif pd.api.types.is_numeric_dtype(dtype) and n_unique > 10:
                # Continuous regression candidate — lower priority
                priority.append((1, "regression", col))

        if priority:
            priority.sort(key=lambda x: (-x[0], x[2]))
            _, prob, col = priority[0]
            return prob, col

        # Last resort: last column
        last = df.columns[-1]
        if df[last].nunique() <= 10:
            return "classification", last
        return "regression", last

    def _prepare_xy(self, df, target_col, problem_type):
        if target_col not in df.columns:
            return None, None, None

        y_raw = df[target_col].copy()
        X = df.drop(columns=[target_col])
        X = X.select_dtypes(include=[np.number])

        if X.empty:
            return None, None, None

        le = None
        if problem_type == "classification":
            le = LabelEncoder()
            y = le.fit_transform(y_raw.astype(str))
        else:
            y = y_raw.values

        return X, y, le

    def _metrics(self, y_true, y_pred, problem_type):
        if problem_type == "classification":
            avg = "weighted"
            return {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0))
            }
        else:
            mse = float(mean_squared_error(y_true, y_pred))
            y_range = max(np.abs(y_true).max(), 1)
            mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100)
            return {
                "rmse": float(np.sqrt(mse)),
                "r2": float(r2_score(y_true, y_pred)),
                "mae": float(mean_absolute_error(y_true, y_pred)),
                "mape": min(mape, 999.0)
            }

    def _build_comparison(self, all_results, final_metrics, winner_name):
        valid = {k: v for k, v in all_results.items() if "mean_score" in v}
        winner = max(valid.items(), key=lambda x: x[1]["mean_score"]) if valid else (winner_name, {})
        return {
            "models_tested": list(all_results.keys()),
            "cv_results": all_results,
            "winner": {"model": winner[0], "cv_score": winner[1].get("mean_score", 0)},
            "final_metrics": final_metrics
        }

    def _quality_score(self, metrics, problem_type):
        if problem_type == "classification":
            acc = metrics.get("accuracy", 0)
            f1 = metrics.get("f1", 0)
            return min(100.0, round((acc * 40 + f1 * 60) * 100, 1))
        else:
            r2 = max(0, metrics.get("r2", 0))
            mape = metrics.get("mape", 100)
            mape_score = max(0, 1 - mape / 100)
            return min(100.0, round((r2 * 60 + mape_score * 40) * 100, 1))
