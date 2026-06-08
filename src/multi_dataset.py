"""
Week 8 Feature 2: Multi-Dataset Support.
Handles multiple CSVs, auto-detects join keys, merges into one
cleaned dataframe for the pipeline to consume.
"""
import os
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")


class DatasetLoader:
    """Load one or multiple CSV files."""

    def load_single(self, path: str) -> pd.DataFrame:
        return pd.read_csv(path)

    def load_multiple(self, paths: List[str]) -> Dict[str, pd.DataFrame]:
        datasets = {}
        for path in paths:
            name = os.path.splitext(os.path.basename(path))[0]
            datasets[name] = pd.read_csv(path)
        return datasets


class JoinKeyDetector:
    """Auto-detect join keys between two DataFrames."""

    def detect(self, df1: pd.DataFrame, df2: pd.DataFrame,
               name1: str = "df1", name2: str = "df2") -> List[Dict]:
        """
        Find candidate join columns by:
        1. Matching column names
        2. Matching value overlap (≥ 50% of smaller set)
        """
        candidates = []
        cols1 = set(df1.columns)
        cols2 = set(df2.columns)

        # Exact name matches
        for col in cols1 & cols2:
            overlap = self._value_overlap(df1[col], df2[col])
            candidates.append({
                "key": col,
                "source": f"{name1}.{col}",
                "target": f"{name2}.{col}",
                "overlap_pct": overlap,
                "match_type": "exact_name"
            })

        # Fuzzy name matches (one contains the other)
        for c1 in cols1:
            for c2 in cols2:
                if c1 == c2:
                    continue
                if c1.lower() in c2.lower() or c2.lower() in c1.lower():
                    overlap = self._value_overlap(df1[c1], df2[c2])
                    if overlap > 0.3:
                        candidates.append({
                            "key": f"{c1}={c2}",
                            "source": f"{name1}.{c1}",
                            "target": f"{name2}.{c2}",
                            "overlap_pct": overlap,
                            "match_type": "fuzzy_name"
                        })

        return sorted(candidates, key=lambda x: -x["overlap_pct"])

    def _value_overlap(self, s1: pd.Series, s2: pd.Series) -> float:
        """Compute fraction of s1 values present in s2."""
        try:
            v1 = set(s1.dropna().astype(str).unique())
            v2 = set(s2.dropna().astype(str).unique())
            if not v1:
                return 0.0
            return len(v1 & v2) / len(v1)
        except Exception:
            return 0.0


class MultiDatasetMerger:
    """
    Merge multiple CSVs into a single analysis-ready DataFrame.
    Strategy: detect join keys → left join all on primary dataset.
    """

    def __init__(self):
        self.loader = DatasetLoader()
        self.key_detector = JoinKeyDetector()
        self.merge_log: List[Dict] = []

    def merge(self, paths: List[str], primary_idx: int = 0) -> Tuple[pd.DataFrame, Dict]:
        """
        Merge a list of CSV paths into one DataFrame.

        Args:
            paths: List of CSV file paths
            primary_idx: Index of the primary (base) dataset

        Returns:
            (merged_df, merge_report)
        """
        if len(paths) == 1:
            df = self.loader.load_single(paths[0])
            return df, {"strategy": "single_dataset", "datasets": [paths[0]], "joins": []}

        datasets = self.loader.load_multiple(paths)
        names = list(datasets.keys())
        dfs = list(datasets.values())

        primary_name = names[primary_idx]
        result = dfs[primary_idx].copy()
        joins_performed = []

        for i, (name, df) in enumerate(zip(names, dfs)):
            if i == primary_idx:
                continue

            candidates = self.key_detector.detect(result, df, primary_name, name)
            best = candidates[0] if candidates else None

            if best and best["overlap_pct"] > 0.3:
                # Parse the key
                if "=" in best["key"]:
                    left_key, right_key = best["key"].split("=")
                else:
                    left_key = right_key = best["key"]

                # Avoid duplicate columns
                right_cols = [c for c in df.columns if c != right_key or right_key == left_key]
                suffix_r = f"_{name}"
                merged = result.merge(
                    df[right_cols],
                    left_on=left_key,
                    right_on=right_key,
                    how="left",
                    suffixes=("", suffix_r)
                )
                self.merge_log.append({
                    "left": primary_name,
                    "right": name,
                    "key": best["key"],
                    "overlap_pct": best["overlap_pct"],
                    "rows_before": len(result),
                    "rows_after": len(merged)
                })
                result = merged
                joins_performed.append({
                    "datasets": [primary_name, name],
                    "join_key": best["key"],
                    "join_type": "left",
                    "overlap": best["overlap_pct"]
                })
            else:
                # Cannot join — concatenate horizontally if same length
                if len(df) == len(result):
                    df_renamed = df.add_suffix(f"_{name}")
                    result = pd.concat([result, df_renamed], axis=1)
                    joins_performed.append({
                        "datasets": [primary_name, name],
                        "join_key": "none",
                        "join_type": "horizontal_concat",
                        "note": "No join key found, same row count"
                    })

        report = {
            "strategy": "multi_dataset_merge",
            "datasets": paths,
            "primary": paths[primary_idx],
            "joins": joins_performed,
            "final_shape": result.shape,
            "merge_log": self.merge_log
        }

        return result, report


def save_merged_dataset(df: pd.DataFrame, output_path: str = "data/processed/merged.csv") -> str:
    """Save merged DataFrame and return path."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path
