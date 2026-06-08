import pandas as pd
import numpy as np
from .base_agent import Agent
from src.tools.data_tools import (
    DataLineageTracker,
    OutlierDetector,
    SmartImputer,
    SQLEngine,
    SchemaDocumenter
)

class DataEngineerAgent(Agent):
    """
    Data Engineer Agent (Week 2 Enhanced):
    - Smart missing value handling (KNN imputation for 5-30% missing)
    - Hybrid outlier detection (IQR + Z-score)
    - SQL DDL + sample INSERT generation
    - Data lineage tracking (full audit trail)
    - Schema documentation (markdown tables)
    - Comprehensive data quality scoring
    """
    def __init__(self, config=None):
        super().__init__("data_engineer", config)
        self.lineage = DataLineageTracker()
        self.outlier_detector = OutlierDetector()
        self.imputer = SmartImputer()
        self.sql_engine = SQLEngine()
        self.documenter = SchemaDocumenter()

    def execute(self, message_board, retry=False):
        """
        Execute enhanced data engineering pipeline.
        """
        raw_data = message_board.get("user", "input")
        if not raw_data:
            return self._error_response('No input data found')

        dataset_path = raw_data.get('dataset')
        if not dataset_path:
            return self._error_response('No dataset path provided')

        try:
            df = pd.read_csv(dataset_path)
        except Exception as e:
            return self._error_response(f'Failed to read CSV: {str(e)}')

        if df.empty:
            return self._error_response('Dataset is empty')

        # Store original stats for lineage
        initial_rows = len(df)
        initial_cols = len(df.columns)
        initial_memory = df.memory_usage(deep=True).sum() / 1024 / 1024

        # === STEP 1: Duplicate Detection & Removal ===
        df_clean = self._remove_duplicates(df)

        # === STEP 2: Missing Value Analysis & Smart Imputation ===
        missing_analysis = self.imputer.analyze_missing(df_clean)
        df_clean, imputation_log = self.imputer.impute(df_clean, missing_analysis)

        # === STEP 3: Outlier Detection & Handling ===
        outliers = self.outlier_detector.detect_all(df_clean)
        outlier_summary = self.outlier_detector.get_summary(df_clean, outliers)
        df_clean = self.outlier_detector.handle_outliers(df_clean, outliers, strategy='cap')

        # === STEP 4: Schema Detection ===
        schema = self._detect_schema(df_clean)

        # === STEP 5: SQL Generation ===
        ddl = self.sql_engine.generate_ddl(schema, "processed_data")
        sample_inserts = self.sql_engine.generate_insert(df_clean, "processed_data", limit=3)

        # === STEP 6: Schema Documentation ===
        schema_doc = self.documenter.document(df_clean, schema)
        data_profile = self.documenter.generate_profile(df_clean)

        # === STEP 7: Data Quality Score ===
        quality_score = self._calculate_quality_score(
            df, df_clean, schema, missing_analysis, outlier_summary
        )

        # === STEP 8: Lineage Summary ===
        lineage_summary = self.lineage.get_summary()

        final_rows = len(df_clean)
        final_cols = len(df_clean.columns)

        return {
            'type': 'cleaned_data',
            'data': {
                'dataframe': df_clean,
                'schema': schema,
                'schema_documentation': schema_doc,
                'data_profile': data_profile,
                'ddl': ddl,
                'sample_inserts': sample_inserts,
                'quality_score': quality_score,
                'transformations': self.lineage.get_lineage(),
                'lineage_summary': lineage_summary,
                'missing_analysis': missing_analysis,
                'outlier_summary': outlier_summary,
                'imputation_log': imputation_log,
                'row_count': final_rows,
                'column_count': final_cols,
                'rows_dropped': initial_rows - final_rows,
                'columns_dropped': initial_cols - final_cols,
                'memory_mb': round(df_clean.memory_usage(deep=True).sum() / 1024 / 1024, 2)
            }
        }

    def _error_response(self, error_msg: str) -> dict:
        """Return standardized error response."""
        return {
            'type': 'cleaned_data',
            'data': {
                'quality_score': 0,
                'error': error_msg,
                'row_count': 0,
                'column_count': 0,
                'schema': {},
                'ddl': '',
                'transformations': []
            }
        }

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows and log to lineage."""
        before_rows = len(df)
        df_clean = df.drop_duplicates().reset_index(drop=True)
        after_rows = len(df_clean)

        self.lineage.log(
            'remove_duplicates',
            f'Removed {before_rows - after_rows} duplicate rows',
            before_stats={'rows': before_rows},
            after_stats={'rows': after_rows}
        )
        return df_clean

    def _detect_schema(self, df: pd.DataFrame) -> dict:
        """Auto-detect schema from dataframe with enhanced metadata."""
        schema = {}
        for col in df.columns:
            dtype = df[col].dtype
            if pd.api.types.is_datetime64_any_dtype(dtype):
                schema[col] = {
                    'type': 'datetime',
                    'format': 'auto',
                    'null_count': int(df[col].isnull().sum()),
                    'null_pct': round(df[col].isnull().sum() / len(df) * 100, 2)
                }
            elif pd.api.types.is_numeric_dtype(dtype):
                schema[col] = {
                    'type': 'numeric',
                    'subtype': 'float' if df[col].dtype == 'float64' else 'int',
                    'min': float(df[col].min()) if not df[col].isnull().all() else None,
                    'max': float(df[col].max()) if not df[col].isnull().all() else None,
                    'mean': float(df[col].mean()) if not df[col].isnull().all() else None,
                    'median': float(df[col].median()) if not df[col].isnull().all() else None,
                    'std': float(df[col].std()) if not df[col].isnull().all() else None,
                    'null_count': int(df[col].isnull().sum()),
                    'null_pct': round(df[col].isnull().sum() / len(df) * 100, 2)
                }
            else:
                unique_count = df[col].nunique()
                unique_ratio = unique_count / len(df) if len(df) > 0 else 0
                if unique_ratio < 0.05:
                    schema[col] = {
                        'type': 'categorical',
                        'cardinality': int(unique_count),
                        'categories': df[col].dropna().unique().tolist()[:20],
                        'null_count': int(df[col].isnull().sum()),
                        'null_pct': round(df[col].isnull().sum() / len(df) * 100, 2)
                    }
                else:
                    schema[col] = {
                        'type': 'text',
                        'avg_length': float(df[col].astype(str).str.len().mean()),
                        'null_count': int(df[col].isnull().sum()),
                        'null_pct': round(df[col].isnull().sum() / len(df) * 100, 2)
                    }
        return schema

    def _calculate_quality_score(self, df_raw: pd.DataFrame, df_clean: pd.DataFrame, 
                                  schema: dict, missing_analysis: dict, 
                                  outlier_summary: dict) -> float:
        """
        Calculate comprehensive data quality score (0-100).
        Components:
        - Completeness: 30 points (missing values)
        - Uniqueness: 20 points (duplicates)
        - Validity: 20 points (outliers)
        - Consistency: 15 points (schema richness)
        - Usability: 15 points (final state)
        """
        score = 0.0

        # 1. Completeness (30 points)
        total_cells = df_clean.shape[0] * df_clean.shape[1]
        if total_cells > 0:
            missing_cells = df_clean.isnull().sum().sum()
            completeness = 1 - (missing_cells / total_cells)
            score += completeness * 30
        else:
            score += 30

        # 2. Uniqueness (20 points)
        if len(df_raw) > 0:
            dup_ratio = 1 - (len(df_clean) / len(df_raw))
            uniqueness = max(0, 1 - dup_ratio * 2)  # Penalize duplicates
            score += uniqueness * 20
        else:
            score += 20

        # 3. Validity (20 points) - based on outliers
        outlier_pct = outlier_summary.get('_total', {}).get('total_percentage', 0)
        validity = max(0, 1 - outlier_pct / 100)
        score += validity * 20

        # 4. Consistency (15 points) - schema richness
        if len(schema) > 0:
            has_numeric = any(s['type'] == 'numeric' for s in schema.values())
            has_categorical = any(s['type'] == 'categorical' for s in schema.values())
            has_datetime = any(s['type'] == 'datetime' for s in schema.values())
            type_diversity = sum([has_numeric, has_categorical, has_datetime])
            score += (type_diversity / 3) * 15

        # 5. Usability (15 points) - final dataset health
        if len(df_clean) > 0 and len(df_clean.columns) > 0:
            score += 15
        else:
            score += 0

        # Penalty for dropped columns (>30% missing)
        dropped_cols = len(df_raw.columns) - len(df_clean.columns)
        if len(df_raw.columns) > 0:
            drop_penalty = (dropped_cols / len(df_raw.columns)) * 10
            score -= drop_penalty

        return max(0.0, min(100.0, round(score, 1)))
