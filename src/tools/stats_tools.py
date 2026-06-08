"""
Advanced Statistical Analysis Tools for Agentic BI Swarm Week 3.
Provides: auto-plot selection, hypothesis engine, correlation networks, power analysis.
"""
import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class AutoPlotSelector:
    """
    Automatically selects appropriate plots based on data types.
    Generates Plotly figure specifications (JSON) for the Designer to render.
    """
    def __init__(self):
        self.plot_registry = {
            'numeric': ['histogram', 'boxplot', 'qq_plot'],
            'categorical': ['bar_chart', 'pie_chart'],
            'time': ['line_chart', 'seasonal_decompose'],
            'numeric_vs_numeric': ['scatter', 'hexbin'],
            'numeric_vs_categorical': ['violin', 'strip', 'box'],
            'categorical_vs_categorical': ['heatmap', 'mosaic']
        }

    def select_plots(self, df: pd.DataFrame, schema: Dict = None) -> Dict[str, List[Dict]]:
        """
        Select and configure plots for all columns.
        Returns plot specifications that can be rendered by Plotly.
        """
        plots = {
            'univariate': [],
            'bivariate': [],
            'multivariate': []
        }

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()

        # Univariate plots
        for col in numeric_cols[:5]:
            plots['univariate'].append({
                'column': col,
                'type': 'histogram',
                'title': f'Distribution of {col}',
                'description': f'Histogram showing frequency distribution of {col}'
            })
            plots['univariate'].append({
                'column': col,
                'type': 'boxplot',
                'title': f'Box Plot of {col}',
                'description': f'Box plot showing quartiles and outliers of {col}'
            })

        for col in categorical_cols[:5]:
            plots['univariate'].append({
                'column': col,
                'type': 'bar_chart',
                'title': f'Frequency of {col}',
                'description': f'Bar chart showing value counts of {col}'
            })

        # Bivariate: numeric vs numeric
        for i in range(min(len(numeric_cols), 4)):
            for j in range(i+1, min(len(numeric_cols), 4)):
                plots['bivariate'].append({
                    'x': numeric_cols[i],
                    'y': numeric_cols[j],
                    'type': 'scatter',
                    'title': f'{numeric_cols[i]} vs {numeric_cols[j]}',
                    'description': f'Scatter plot showing relationship between {numeric_cols[i]} and {numeric_cols[j]}'
                })

        # Bivariate: numeric vs categorical
        if categorical_cols and numeric_cols:
            for cat in categorical_cols[:2]:
                for num in numeric_cols[:2]:
                    plots['bivariate'].append({
                        'x': cat,
                        'y': num,
                        'type': 'violin',
                        'title': f'{num} by {cat}',
                        'description': f'Violin plot showing distribution of {num} across {cat} categories'
                    })

        return plots

    def generate_plot_data(self, df: pd.DataFrame, plot_spec: Dict) -> Dict:
        """Generate actual plot data (counts, bins, etc.) for a plot specification."""
        plot_type = plot_spec['type']

        if plot_type == 'histogram':
            col = plot_spec['column']
            data = df[col].dropna()
            counts, bins = np.histogram(data, bins=20)
            return {
                'type': 'histogram',
                'x': bins.tolist(),
                'y': counts.tolist(),
                'title': plot_spec['title']
            }

        elif plot_type == 'bar_chart':
            col = plot_spec['column']
            counts = df[col].value_counts().head(10)
            return {
                'type': 'bar',
                'x': counts.index.tolist(),
                'y': counts.values.tolist(),
                'title': plot_spec['title']
            }

        elif plot_type == 'scatter':
            x_col = plot_spec['x']
            y_col = plot_spec['y']
            sample = df[[x_col, y_col]].dropna().head(500)
            return {
                'type': 'scatter',
                'x': sample[x_col].tolist(),
                'y': sample[y_col].tolist(),
                'title': plot_spec['title']
            }

        elif plot_type == 'boxplot':
            col = plot_spec['column']
            data = df[col].dropna()
            q1, median, q3 = data.quantile([0.25, 0.5, 0.75])
            iqr = q3 - q1
            return {
                'type': 'boxplot',
                'q1': float(q1),
                'median': float(median),
                'q3': float(q3),
                'min': float(max(data.min(), q1 - 1.5 * iqr)),
                'max': float(min(data.max(), q3 + 1.5 * iqr)),
                'title': plot_spec['title']
            }

        return {}


class HypothesisEngine:
    """
    Automatically generates and tests hypotheses based on data types.
    """
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def generate_hypotheses(self, df: pd.DataFrame, schema: Dict = None) -> List[Dict]:
        """Generate null hypotheses based on data types."""
        hypotheses = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        # Normality hypotheses for numeric columns
        for col in numeric_cols[:5]:
            hypotheses.append({
                'type': 'normality',
                'column': col,
                'null_hypothesis': f'{col} follows a normal distribution',
                'alternative': f'{col} does not follow a normal distribution',
                'test': 'Shapiro-Wilk',
                'reasoning': f'Normality is assumed for many parametric tests involving {col}'
            })

        # Independence hypotheses for categorical columns
        if len(categorical_cols) >= 2:
            for i in range(min(len(categorical_cols), 3)):
                for j in range(i+1, min(len(categorical_cols), 3)):
                    hypotheses.append({
                        'type': 'independence',
                        'columns': [categorical_cols[i], categorical_cols[j]],
                        'null_hypothesis': f'{categorical_cols[i]} and {categorical_cols[j]} are independent',
                        'alternative': f'{categorical_cols[i]} and {categorical_cols[j]} are associated',
                        'test': 'Chi-Square',
                        'reasoning': 'Testing association between two categorical variables'
                    })

        # Mean comparison hypotheses
        if len(numeric_cols) >= 2:
            for i in range(min(len(numeric_cols), 3)):
                for j in range(i+1, min(len(numeric_cols), 3)):
                    hypotheses.append({
                        'type': 'mean_comparison',
                        'columns': [numeric_cols[i], numeric_cols[j]],
                        'null_hypothesis': f'Mean of {numeric_cols[i]} equals mean of {numeric_cols[j]}',
                        'alternative': f'Means of {numeric_cols[i]} and {numeric_cols[j]} differ',
                        'test': 'Independent T-Test',
                        'reasoning': 'Comparing central tendencies of two numeric variables'
                    })

        return hypotheses

    def test_hypothesis(self, df: pd.DataFrame, hypothesis: Dict) -> Dict:
        """Execute a single hypothesis test."""
        h_type = hypothesis['type']

        if h_type == 'normality':
            return self._test_normality(df, hypothesis)
        elif h_type == 'independence':
            return self._test_independence(df, hypothesis)
        elif h_type == 'mean_comparison':
            return self._test_mean_comparison(df, hypothesis)

        return {'error': 'Unknown hypothesis type'}

    def _test_normality(self, df: pd.DataFrame, hypothesis: Dict) -> Dict:
        """Test normality using Shapiro-Wilk."""
        col = hypothesis['column']
        data = df[col].dropna()

        if len(data) < 3:
            return {
                'hypothesis': hypothesis,
                'test': 'Shapiro-Wilk',
                'statistic': None,
                'p_value': None,
                'significant': False,
                'interpretation': 'Insufficient data (n < 3)',
                'sample_size': len(data)
            }

        if len(data) > 5000:
            data = data.sample(5000, random_state=42)

        try:
            stat, p_value = stats.shapiro(data)
            significant = p_value < self.alpha
            return {
                'hypothesis': hypothesis,
                'test': 'Shapiro-Wilk',
                'statistic': float(stat),
                'p_value': float(p_value),
                'alpha': self.alpha,
                'significant': significant,
                'interpretation': 'Non-normal distribution' if significant else 'Normal distribution',
                'sample_size': len(data)
            }
        except Exception as e:
            return {
                'hypothesis': hypothesis,
                'test': 'Shapiro-Wilk',
                'error': str(e),
                'sample_size': len(data)
            }

    def _test_independence(self, df: pd.DataFrame, hypothesis: Dict) -> Dict:
        """Test independence using Chi-Square."""
        cols = hypothesis['columns']
        contingency = pd.crosstab(df[cols[0]], df[cols[1]])

        try:
            chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
            significant = p_value < self.alpha
            return {
                'hypothesis': hypothesis,
                'test': 'Chi-Square',
                'statistic': float(chi2),
                'p_value': float(p_value),
                'dof': int(dof),
                'alpha': self.alpha,
                'significant': significant,
                'interpretation': 'Variables are associated' if significant else 'Variables are independent',
                'contingency_shape': contingency.shape
            }
        except Exception as e:
            return {
                'hypothesis': hypothesis,
                'test': 'Chi-Square',
                'error': str(e)
            }

    def _test_mean_comparison(self, df: pd.DataFrame, hypothesis: Dict) -> Dict:
        """Test mean comparison using independent t-test."""
        cols = hypothesis['columns']
        data1 = df[cols[0]].dropna()
        data2 = df[cols[1]].dropna()

        try:
            stat, p_value = stats.ttest_ind(data1, data2)
            significant = p_value < self.alpha
            return {
                'hypothesis': hypothesis,
                'test': 'Independent T-Test',
                'statistic': float(stat),
                'p_value': float(p_value),
                'alpha': self.alpha,
                'significant': significant,
                'interpretation': 'Significant difference in means' if significant else 'No significant difference',
                'mean_1': float(data1.mean()),
                'mean_2': float(data2.mean()),
                'sample_sizes': [len(data1), len(data2)]
            }
        except Exception as e:
            return {
                'hypothesis': hypothesis,
                'test': 'Independent T-Test',
                'error': str(e)
            }

    def run_all_tests(self, df: pd.DataFrame) -> List[Dict]:
        """Generate and test all hypotheses."""
        hypotheses = self.generate_hypotheses(df)
        results = []
        for h in hypotheses:
            result = self.test_hypothesis(df, h)
            results.append(result)
        return results


class CorrelationNetwork:
    """
    Builds correlation network for visualizing variable relationships.
    Uses NetworkX for graph structure, outputs node/edge data for Plotly.
    """
    def __init__(self, threshold: float = 0.3):
        self.threshold = threshold

    def build_network(self, df: pd.DataFrame) -> Dict:
        """Build correlation network from numeric columns."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) < 2:
            return {'error': 'Need at least 2 numeric columns'}

        corr_matrix = df[numeric_cols].corr(method='pearson').fillna(0)

        # Build nodes
        nodes = []
        for col in numeric_cols:
            variance = df[col].var() if not df[col].isnull().all() else 0
            nodes.append({
                'id': col,
                'label': col,
                'size': float(np.log1p(variance) * 10 + 10),
                'color': 'blue'
            })

        # Build edges (only strong correlations)
        edges = []
        for i in range(len(numeric_cols)):
            for j in range(i+1, len(numeric_cols)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) >= self.threshold:
                    edges.append({
                        'source': numeric_cols[i],
                        'target': numeric_cols[j],
                        'weight': float(abs(corr_val)),
                        'correlation': float(corr_val),
                        'strength': 'Strong' if abs(corr_val) > 0.7 else 'Moderate',
                        'color': 'red' if corr_val > 0 else 'blue'
                    })

        return {
            'nodes': nodes,
            'edges': edges,
            'threshold': self.threshold,
            'total_nodes': len(nodes),
            'total_edges': len(edges),
            'density': len(edges) / (len(nodes) * (len(nodes) - 1) / 2) if len(nodes) > 1 else 0
        }

    def get_central_nodes(self, network: Dict, top_n: int = 5) -> List[Dict]:
        """Find most connected nodes (highest degree centrality)."""
        if 'error' in network:
            return []

        node_degrees = {node['id']: 0 for node in network['nodes']}
        for edge in network['edges']:
            node_degrees[edge['source']] += 1
            node_degrees[edge['target']] += 1

        sorted_nodes = sorted(node_degrees.items(), key=lambda x: x[1], reverse=True)
        return [
            {'node': node, 'degree': degree, 'centrality': degree / (len(network['nodes']) - 1) if len(network['nodes']) > 1 else 0}
            for node, degree in sorted_nodes[:top_n]
        ]


class PowerAnalyzer:
    """
    Power analysis for sample size adequacy checking.
    """
    def __init__(self):
        pass

    def check_sample_size(self, n: int, effect_size: float = 0.5, alpha: float = 0.05, power_target: float = 0.8) -> Dict:
        """Check if sample size is adequate for detecting an effect."""
        if n < 2:
            return {
                'sample_size': n,
                'adequate': False,
                'power_estimate': 0.0,
                'power_target': power_target,
                'recommendation': 'Sample size too small for any meaningful analysis'
            }

        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = stats.norm.ppf(power_target)
        n_required = 2 * ((z_alpha + z_beta) / effect_size) ** 2

        z_beta_estimated = np.sqrt(n / 2) * effect_size - z_alpha
        power_estimated = stats.norm.cdf(z_beta_estimated)

        adequate = n >= n_required and power_estimated >= power_target

        return {
            'sample_size': n,
            'required_sample_size': int(np.ceil(n_required)),
            'power_estimate': round(float(power_estimated), 3),
            'power_target': power_target,
            'effect_size': effect_size,
            'alpha': alpha,
            'adequate': adequate,
            'recommendation': 'Sample size adequate' if adequate else f'Consider increasing sample size to at least {int(np.ceil(n_required))}'
        }

    def analyze_dataset(self, df: pd.DataFrame) -> Dict:
        """Analyze sample size adequacy for entire dataset."""
        n = len(df)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        results = {
            'overall': self.check_sample_size(n),
            'per_column': {}
        }

        for col in numeric_cols:
            col_n = df[col].notna().sum()
            results['per_column'][col] = self.check_sample_size(col_n)

        return results
