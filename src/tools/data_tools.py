"""
Advanced Data Engineering Tools for Agentic BI Swarm.
Provides: KNN imputation, outlier detection, SQL engine, data lineage.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from sklearn.impute import KNNImputer
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class DataLineageTracker:
    """
    Tracks every transformation applied to data for audit trail.
    Maintains a chain of operations with before/after stats.
    """
    def __init__(self):
        self.operations = []
        self.operation_id = 0

    def log(self, operation: str, details: str, before_stats: dict = None, after_stats: dict = None):
        """Log a transformation operation."""
        self.operation_id += 1
        self.operations.append({
            'id': self.operation_id,
            'operation': operation,
            'details': details,
            'before': before_stats,
            'after': after_stats,
            'timestamp': pd.Timestamp.now().isoformat()
        })

    def get_lineage(self) -> List[Dict]:
        """Return full lineage chain."""
        return self.operations

    def get_summary(self) -> Dict:
        """Return summary of all operations."""
        return {
            'total_operations': len(self.operations),
            'operations': [op['operation'] for op in self.operations],
            'rows_affected': self._calculate_rows_affected(),
            'columns_affected': self._calculate_columns_affected()
        }

    def _calculate_rows_affected(self) -> int:
        """Estimate total rows affected by all operations."""
        total = 0
        for op in self.operations:
            if op['before'] and op['after']:
                before_rows = op['before'].get('rows', 0)
                after_rows = op['after'].get('rows', 0)
                total += abs(before_rows - after_rows)
        return total

    def _calculate_columns_affected(self) -> int:
        """Count unique columns affected."""
        cols = set()
        for op in self.operations:
            if 'column' in op['details'].lower():
                # Extract column name from details (simple heuristic)
                words = op['details'].split()
                for i, word in enumerate(words):
                    if word.lower() in ['column', 'col'] and i + 1 < len(words):
                        cols.add(words[i + 1].strip(chr(34) + '.,'))
        return len(cols)


class OutlierDetector:
    """
    Hybrid outlier detection using IQR and Z-score methods.
    """
    def __init__(self, iqr_multiplier: float = 1.5, zscore_threshold: float = 3.0):
        self.iqr_multiplier = iqr_multiplier
        self.zscore_threshold = zscore_threshold

    def detect_iqr(self, series: pd.Series) -> pd.Series:
        """Detect outliers using IQR method."""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - self.iqr_multiplier * IQR
        upper_bound = Q3 + self.iqr_multiplier * IQR
        return (series < lower_bound) | (series > upper_bound)

    def detect_zscore(self, series: pd.Series) -> pd.Series:
        """Detect outliers using Z-score method."""
        mean = series.mean()
        std = series.std()
        if std == 0:
            return pd.Series(False, index=series.index)
        z_scores = np.abs((series - mean) / std)
        return z_scores > self.zscore_threshold

    def detect_hybrid(self, series: pd.Series) -> pd.Series:
        """
        Hybrid detection: flag as outlier if BOTH IQR and Z-score agree,
        or if Z-score is very extreme (> 4).
        """
        iqr_outliers = self.detect_iqr(series)
        zscore_outliers = self.detect_zscore(series)

        # Conservative: both methods must agree, OR extreme z-score
        extreme_zscore = np.abs((series - series.mean()) / series.std()) > 4.0 if series.std() != 0 else pd.Series(False, index=series.index)

        return (iqr_outliers & zscore_outliers) | extreme_zscore

    def detect_all(self, df: pd.DataFrame, numeric_cols: List[str] = None) -> Dict[str, pd.Series]:
        """Detect outliers in all numeric columns."""
        if numeric_cols is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        outliers = {}
        for col in numeric_cols:
            if df[col].notna().sum() > 0:
                outliers[col] = self.detect_hybrid(df[col])

        return outliers

    def get_summary(self, df: pd.DataFrame, outliers: Dict[str, pd.Series]) -> Dict:
        """Generate outlier summary statistics."""
        summary = {}
        total_outliers = 0
        total_rows = len(df)

        for col, mask in outliers.items():
            count = mask.sum()
            total_outliers += count
            if count > 0:
                summary[col] = {
                    'count': int(count),
                    'percentage': round(float(count) / total_rows * 100, 2),
                    'min_outlier': float(df.loc[mask, col].min()) if count > 0 else None,
                    'max_outlier': float(df.loc[mask, col].max()) if count > 0 else None
                }

        summary['_total'] = {
            'total_outliers': int(total_outliers),
            'total_percentage': round(float(total_outliers) / (total_rows * len(outliers)) * 100, 2) if outliers else 0
        }

        return summary

    def handle_outliers(self, df: pd.DataFrame, outliers: Dict[str, pd.Series], 
                      strategy: str = 'cap') -> pd.DataFrame:
        """
        Handle detected outliers.

        Strategies:
        - 'cap': Winsorize (cap at percentiles)
        - 'remove': Remove rows with outliers
        - 'flag': Add flag columns
        - 'none': Leave as-is
        """
        df_result = df.copy()

        if strategy == 'remove':
            outlier_mask = pd.Series(False, index=df.index)
            for mask in outliers.values():
                outlier_mask |= mask
            df_result = df_result[~outlier_mask].reset_index(drop=True)

        elif strategy == 'cap':
            for col, mask in outliers.items():
                if mask.sum() > 0:
                    Q1 = df_result[col].quantile(0.25)
                    Q3 = df_result[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - self.iqr_multiplier * IQR
                    upper = Q3 + self.iqr_multiplier * IQR
                    df_result[col] = df_result[col].clip(lower, upper)

        elif strategy == 'flag':
            for col, mask in outliers.items():
                if mask.sum() > 0:
                    df_result[f'{col}_outlier_flag'] = mask.astype(int)

        return df_result


class SmartImputer:
    """
    Intelligent missing value imputation strategy.
    - < 5% missing: mean/mode
    - 5-30% missing: KNN imputer
    - > 30% missing: flag as feature (drop or create flag)
    """
    def __init__(self, knn_neighbors: int = 5):
        self.knn_neighbors = knn_neighbors

    def analyze_missing(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """Analyze missing value patterns per column."""
        analysis = {}
        total_rows = len(df)

        for col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_pct = (missing_count / total_rows) * 100 if total_rows > 0 else 0

            strategy = 'none'
            if missing_pct == 0:
                strategy = 'none'
            elif missing_pct < 5:
                strategy = 'simple'
            elif missing_pct < 30:
                strategy = 'knn'
            else:
                strategy = 'drop'

            analysis[col] = {
                'missing_count': int(missing_count),
                'missing_percentage': round(missing_pct, 2),
                'strategy': strategy,
                'dtype': str(df[col].dtype)
            }

        return analysis

    def impute(self, df: pd.DataFrame, analysis: Dict[str, Dict] = None) -> Tuple[pd.DataFrame, Dict]:
        """
        Apply smart imputation strategy.

        Returns:
            (imputed_df, imputation_log)
        """
        if analysis is None:
            analysis = self.analyze_missing(df)

        df_result = df.copy()
        log = {}

        # Identify columns to drop (>30% missing)
        cols_to_drop = [col for col, info in analysis.items() if info['strategy'] == 'drop']
        if cols_to_drop:
            df_result = df_result.drop(columns=cols_to_drop)
            log['dropped'] = cols_to_drop

        # Simple imputation for <5% missing
        simple_cols = [col for col, info in analysis.items() 
                       if info['strategy'] == 'simple' and col in df_result.columns]
        for col in simple_cols:
            if pd.api.types.is_numeric_dtype(df_result[col]):
                df_result[col] = df_result[col].fillna(df_result[col].median())
            else:
                mode_val = df_result[col].mode()
                if not mode_val.empty:
                    df_result[col] = df_result[col].fillna(mode_val[0])
                else:
                    df_result[col] = df_result[col].fillna('Unknown')

        if simple_cols:
            log['simple_imputed'] = simple_cols

        # KNN imputation for 5-30% missing (numeric only)
        knn_cols = [col for col, info in analysis.items() 
                    if info['strategy'] == 'knn' and col in df_result.columns]

        if knn_cols:
            # KNN only works on numeric columns
            numeric_knn_cols = [col for col in knn_cols 
                                if pd.api.types.is_numeric_dtype(df_result[col])]

            if numeric_knn_cols:
                # Prepare data for KNN: only numeric columns
                numeric_df = df_result.select_dtypes(include=[np.number]).copy()

                if not numeric_df.empty and numeric_df.isnull().sum().sum() > 0:
                    imputer = KNNImputer(n_neighbors=min(self.knn_neighbors, len(df_result) - 1))
                    imputed_array = imputer.fit_transform(numeric_df)
                    imputed_df = pd.DataFrame(imputed_array, columns=numeric_df.columns, index=numeric_df.index)

                    # Update only the KNN columns in result
                    for col in numeric_knn_cols:
                        if col in imputed_df.columns:
                            df_result[col] = imputed_df[col]

                log['knn_imputed'] = numeric_knn_cols

            # For non-numeric KNN columns, use simple imputation
            non_numeric_knn = [col for col in knn_cols if col not in numeric_knn_cols]
            for col in non_numeric_knn:
                mode_val = df_result[col].mode()
                if not mode_val.empty:
                    df_result[col] = df_result[col].fillna(mode_val[0])
                else:
                    df_result[col] = df_result[col].fillna('Unknown')

            if non_numeric_knn:
                log['mode_imputed'] = non_numeric_knn

        return df_result, log


class SQLEngine:
    """
    SQL engine for generating and executing DDL/DML statements.
    Uses SQLAlchemy for database abstraction.
    """
    def __init__(self, connection_string: str = None):
        self.connection_string = connection_string
        self.engine = None
        if connection_string:
            self._connect()

    def _connect(self):
        """Establish database connection."""
        from sqlalchemy import create_engine
        self.engine = create_engine(self.connection_string)

    def generate_ddl(self, schema: Dict, table_name: str) -> str:
        """Generate CREATE TABLE statement from schema."""
        columns = []
        for col_name, col_info in schema.items():
            col_type = col_info['type']
            if col_type == 'datetime':
                sql_type = 'TIMESTAMP'
            elif col_type == 'numeric':
                sql_type = 'FLOAT' if col_info.get('subtype') == 'float' else 'INT'
            elif col_type == 'categorical':
                sql_type = 'VARCHAR(255)'
            else:
                sql_type = 'TEXT'

            columns.append(f"    {col_name} {sql_type}")

        ddl = f"CREATE TABLE {table_name} (\n"
        ddl += ",\n".join(columns)
        ddl += "\n);"
        return ddl

    def generate_insert(self, df: pd.DataFrame, table_name: str, limit: int = 5) -> str:
        """Generate INSERT statements for sample data."""
        cols = ', '.join(df.columns)
        inserts = []

        for _, row in df.head(limit).iterrows():
            values = []
            for val in row:
                if pd.isna(val):
                    values.append('NULL')
                elif isinstance(val, str):
                    values.append(f"'{val.replace("'", "''")}'")
                else:
                    values.append(str(val))
            inserts.append(f"INSERT INTO {table_name} ({cols}) VALUES ({', '.join(values)});")

        return '\n'.join(inserts)

    def execute_sql(self, query: str) -> Optional[pd.DataFrame]:
        """Execute SQL query and return results as DataFrame."""
        if not self.engine:
            return None
        try:
            return pd.read_sql(query, self.engine)
        except Exception as e:
            return pd.DataFrame({'error': [str(e)]})

    def create_table(self, df: pd.DataFrame, table_name: str, schema: Dict = None):
        """Create table from DataFrame in connected database."""
        if not self.engine:
            return False
        try:
            df.to_sql(table_name, self.engine, if_exists='replace', index=False)
            return True
        except Exception:
            return False


class SchemaDocumenter:
    """
    Generates comprehensive schema documentation.
    """
    def __init__(self):
        pass

    def document(self, df: pd.DataFrame, schema: Dict) -> str:
        """Generate markdown documentation table."""
        lines = [
            "# Schema Documentation",
            "",
            "| Column | Type | Subtype | Statistics | Missing |",
            "|--------|------|---------|------------|---------|"
        ]

        for col_name, col_info in schema.items():
            col_type = col_info['type']
            subtype = col_info.get('subtype', '-')

            # Build statistics string
            stats = []
            if 'min' in col_info and col_info['min'] is not None:
                stats.append(f"min={col_info['min']:.2f}")
            if 'max' in col_info and col_info['max'] is not None:
                stats.append(f"max={col_info['max']:.2f}")
            if 'mean' in col_info and col_info['mean'] is not None:
                stats.append(f"mean={col_info['mean']:.2f}")
            if 'cardinality' in col_info:
                stats.append(f"card={col_info['cardinality']}")
            if 'avg_length' in col_info:
                stats.append(f"avg_len={col_info['avg_length']:.1f}")

            stats_str = ', '.join(stats) if stats else '-'
            missing = col_info.get('null_count', 0)
            missing_pct = f"{missing / len(df) * 100:.1f}%" if len(df) > 0 else "0%"

            lines.append(f"| {col_name} | {col_type} | {subtype} | {stats_str} | {missing} ({missing_pct}) |")

        return '\n'.join(lines)

    def generate_profile(self, df: pd.DataFrame) -> Dict:
        """Generate comprehensive data profile."""
        profile = {
            'dataset_name': 'Unknown',
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'memory_usage_mb': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
            'column_profiles': {}
        }

        for col in df.columns:
            col_profile = {
                'dtype': str(df[col].dtype),
                'null_count': int(df[col].isnull().sum()),
                'null_pct': round(df[col].isnull().sum() / len(df) * 100, 2),
                'unique_count': int(df[col].nunique()),
                'unique_pct': round(df[col].nunique() / len(df) * 100, 2)
            }

            if pd.api.types.is_numeric_dtype(df[col]):
                col_profile.update({
                    'min': float(df[col].min()) if not df[col].isnull().all() else None,
                    'max': float(df[col].max()) if not df[col].isnull().all() else None,
                    'mean': float(df[col].mean()) if not df[col].isnull().all() else None,
                    'median': float(df[col].median()) if not df[col].isnull().all() else None,
                    'std': float(df[col].std()) if not df[col].isnull().all() else None,
                    'skewness': float(df[col].skew()) if not df[col].isnull().all() else None
                })
            else:
                col_profile.update({
                    'most_common': df[col].mode()[0] if not df[col].mode().empty else None,
                    'most_common_pct': round(df[col].value_counts().iloc[0] / len(df) * 100, 2) if not df[col].value_counts().empty else 0
                })

            profile['column_profiles'][col] = col_profile

        return profile
