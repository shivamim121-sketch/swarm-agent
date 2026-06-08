import pandas as pd
import numpy as np
from scipy import stats
from .base_agent import Agent
from src.tools.stats_tools import (
    AutoPlotSelector,
    HypothesisEngine,
    CorrelationNetwork,
    PowerAnalyzer
)

class StatisticianAgent(Agent):
    """
    Statistician Agent (Week 3 Enhanced):
    - Automated EDA with plot selection and data generation
    - Hypothesis Engine: auto-generates and tests null hypotheses
    - Correlation Network: visual graph of variable relationships
    - Power Analysis: sample size adequacy checking
    - Distribution analysis with auto-selected plots
    - Statistical significance summary table
    """

    def __init__(self, config=None):
        super().__init__("statistician", config)
        self.plot_selector = AutoPlotSelector()
        self.hypothesis_engine = HypothesisEngine(alpha=0.05)
        self.correlation_network = CorrelationNetwork(threshold=0.3)
        self.power_analyzer = PowerAnalyzer()

    def execute(self, message_board, retry=False):
        """Execute enhanced statistical analysis pipeline."""
        data = message_board.get("data_engineer", "cleaned_data")
        if not data:
            return {
                'type': 'eda_report',
                'data': {
                    'quality_score': 0,
                    'error': 'No cleaned data available from Data Engineer'
                }
            }

        if 'dataframe' not in data:
            return {
                'type': 'eda_report',
                'data': {
                    'quality_score': 0,
                    'error': 'Cleaned data missing dataframe'
                }
            }

        df = data["dataframe"]
        schema = data.get("schema", {})

        if df.empty:
            return {
                'type': 'eda_report',
                'data': {
                    'quality_score': 0,
                    'error': 'DataFrame is empty'
                }
            }

        # STEP 1: EDA Summary
        eda_summary = self._generate_eda_summary(df, schema)

        # STEP 2: Auto Plot Selection and Data Generation
        plot_specs = self.plot_selector.select_plots(df, schema)
        plot_data = self._generate_all_plot_data(df, plot_specs)

        # STEP 3: Hypothesis Engine
        hypothesis_results = self.hypothesis_engine.run_all_tests(df)

        # STEP 4: Correlation Network
        network = self.correlation_network.build_network(df)
        central_nodes = self.correlation_network.get_central_nodes(network)

        # STEP 5: Power Analysis
        power_analysis = self.power_analyzer.analyze_dataset(df)

        # STEP 6: Distribution Analysis
        distributions = self._analyze_distributions(df)

        # STEP 7: Statistical Significance Summary
        significance_summary = self._build_significance_summary(hypothesis_results)

        # STEP 8: Quality Score
        quality_score = self._calculate_quality_score(
            eda_summary, hypothesis_results, network, power_analysis, plot_data
        )

        return {
            'type': 'eda_report',
            'data': {
                'eda_summary': eda_summary,
                'plot_specs': plot_specs,
                'plot_data': plot_data,
                'hypothesis_tests': hypothesis_results,
                'correlation_network': network,
                'central_nodes': central_nodes,
                'power_analysis': power_analysis,
                'distributions': distributions,
                'significance_summary': significance_summary,
                'quality_score': quality_score
            }
        }

    def _generate_eda_summary(self, df, schema):
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()

        summary = {
            'total_rows': int(len(df)),
            'total_columns': int(len(df.columns)),
            'numeric_columns': numeric_cols,
            'categorical_columns': categorical_cols,
            'datetime_columns': datetime_cols,
            'missing_values': {col: int(df[col].isnull().sum()) for col in df.columns},
            'missing_percentage': {col: round(float(df[col].isnull().sum()) / len(df) * 100, 2) for col in df.columns},
        }

        if numeric_cols:
            summary['numeric_stats'] = df[numeric_cols].describe().to_dict()

        if categorical_cols:
            summary['categorical_stats'] = {}
            for col in categorical_cols:
                summary['categorical_stats'][col] = {
                    'unique_count': int(df[col].nunique()),
                    'top_values': df[col].value_counts().head(5).to_dict()
                }

        return summary

    def _generate_all_plot_data(self, df, plot_specs):
        plot_data = {}
        for category, plots in plot_specs.items():
            plot_data[category] = []
            for spec in plots[:10]:
                try:
                    data = self.plot_selector.generate_plot_data(df, spec)
                    if data:
                        plot_data[category].append({
                            'spec': spec,
                            'data': data
                        })
                except Exception:
                    pass
        return plot_data

    def _analyze_distributions(self, df):
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        distributions = {}
        for col in numeric_cols:
            col_data = df[col].dropna()
            if len(col_data) == 0:
                continue
            distributions[col] = {
                'mean': float(col_data.mean()),
                'median': float(col_data.median()),
                'std': float(col_data.std()),
                'skewness': float(stats.skew(col_data)),
                'kurtosis': float(stats.kurtosis(col_data)),
                'min': float(col_data.min()),
                'max': float(col_data.max()),
                'q25': float(col_data.quantile(0.25)),
                'q75': float(col_data.quantile(0.75)),
                'iqr': float(col_data.quantile(0.75) - col_data.quantile(0.25)),
                'normality_hint': 'Symmetric' if abs(stats.skew(col_data)) < 0.5 else 'Right-skewed' if stats.skew(col_data) > 0 else 'Left-skewed'
            }
        return distributions

    def _build_significance_summary(self, hypothesis_results):
        total_tests = len(hypothesis_results)
        significant_tests = sum(1 for r in hypothesis_results if r.get("significant", False))
        non_significant = total_tests - significant_tests
        errors = sum(1 for r in hypothesis_results if "error" in r)
        summary = {
            'total_tests': total_tests,
            'significant': significant_tests,
            'non_significant': non_significant,
            'errors': errors,
            'alpha': 0.05,
            'tests': []
        }
        for result in hypothesis_results:
            h = result.get("hypothesis", {})
            summary["tests"].append({
                "type": h.get("type", "unknown"),
                "test_name": result.get("test", "unknown"),
                "p_value": result.get("p_value"),
                "significant": result.get("significant", False),
                "interpretation": result.get("interpretation", "N/A")
            })
        return summary

    def _calculate_quality_score(self, eda_summary, hypothesis_results, network, power_analysis, plot_data):
        score = 50.0
        if eda_summary.get("numeric_stats"):
            score += 10
        if eda_summary.get("categorical_stats"):
            score += 10
        if len(hypothesis_results) > 0:
            score += 10
        if "error" not in network:
            score += 10
        if power_analysis.get("overall", {}).get("adequate", False):
            score += 5
        total_plots = sum(len(v) for v in plot_data.values())
        if total_plots > 0:
            score += min(15, total_plots * 2)
        return min(100.0, score)
