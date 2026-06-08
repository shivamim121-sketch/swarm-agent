"""
Visualization Tools for the Designer Agent.
Generates Plotly-compatible chart data and PDF/TXT executive reports.
"""
import os
import json
from datetime import datetime
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd


class PlotlyChartBuilder:
    """Build Plotly chart specifications from analysis results."""

    def build_feature_importance_chart(self, feature_importance: List[Dict]) -> Dict:
        top10 = feature_importance[:10]
        return {
            "type": "bar",
            "data": {
                "x": [d["feature"] for d in reversed(top10)],
                "y": [d["importance"] for d in reversed(top10)],
                "orientation": "h"
            },
            "layout": {
                "title": "Feature Importance (Top 10)",
                "xaxis": {"title": "Importance Score"},
                "yaxis": {"title": "Feature"}
            }
        }

    def build_model_comparison_chart(self, cv_results: Dict) -> Dict:
        valid = {k: v for k, v in cv_results.items() if "mean_score" in v}
        return {
            "type": "bar",
            "data": {
                "x": list(valid.keys()),
                "y": [v["mean_score"] for v in valid.values()],
                "error_y": [v.get("std_score", 0) for v in valid.values()]
            },
            "layout": {
                "title": "Model Comparison (Cross-Validation Score)",
                "xaxis": {"title": "Model"},
                "yaxis": {"title": "CV Score"}
            }
        }

    def build_correlation_heatmap(self, network: Dict) -> Dict:
        if "error" in network:
            return {"error": network["error"]}
        nodes = [n["id"] for n in network.get("nodes", [])]
        n = len(nodes)
        matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            matrix[i][i] = 1.0
        for edge in network.get("edges", []):
            try:
                i = nodes.index(edge["source"])
                j = nodes.index(edge["target"])
                matrix[i][j] = edge["correlation"]
                matrix[j][i] = edge["correlation"]
            except ValueError:
                pass
        return {
            "type": "heatmap",
            "data": {"z": matrix, "x": nodes, "y": nodes},
            "layout": {"title": "Correlation Heatmap"}
        }

    def build_metrics_radar(self, metrics: Dict, problem_type: str) -> Dict:
        if problem_type == "classification":
            cats = ["Accuracy", "Precision", "Recall", "F1"]
            vals = [
                metrics.get("accuracy", 0),
                metrics.get("precision", 0),
                metrics.get("recall", 0),
                metrics.get("f1", 0)
            ]
        else:
            r2 = max(0, min(1, metrics.get("r2", 0)))
            mape = metrics.get("mape", 100)
            mape_norm = max(0, 1 - mape / 100)
            cats = ["R2", "MAE_inv", "RMSE_inv", "MAPE_inv"]
            mae = metrics.get("mae", 0)
            rmse = metrics.get("rmse", 0)
            max_err = max(mae, rmse, 1)
            vals = [r2, 1 - mae / max_err, 1 - rmse / max_err, mape_norm]
        return {
            "type": "radar",
            "data": {"categories": cats, "values": vals},
            "layout": {"title": "Model Performance Radar"}
        }


class ReportGenerator:
    """Generate text-based executive reports."""

    def generate(
        self,
        strategy: Dict,
        ml: Dict,
        eda: Dict,
        data_eng: Dict,
        business_question: str = "N/A"
    ) -> str:
        nl = "\n"
        sep = "=" * 70
        sub = "-" * 40
        now = datetime.now().strftime("%Y-%m-%d %H:%M")

        lines = [
            sep,
            "  AGENTIC BI SWARM — EXECUTIVE REPORT",
            f"  Generated: {now}",
            f"  Business Question: {business_question}",
            sep, "",
            "1. PIPELINE OVERVIEW",
            sub
        ]

        # Data overview
        if data_eng:
            lines += [
                f"  Records Analyzed : {data_eng.get('row_count', 0):,}",
                f"  Dimensions       : {data_eng.get('column_count', 0)}",
                f"  Data Quality     : {data_eng.get('quality_score', 0):.1f}/100",
                f"  Rows Dropped     : {data_eng.get('rows_dropped', 0)}",
                f"  Memory Usage     : {data_eng.get('memory_mb', 0):.2f} MB",
                ""
            ]

        # Statistics
        lines += ["", "2. STATISTICAL ANALYSIS", sub]
        if eda:
            sig = eda.get("significance_summary", {})
            cn = eda.get("correlation_network", {})
            pa = eda.get("power_analysis", {}).get("overall", {})
            lines += [
                f"  Hypothesis Tests   : {sig.get('total_tests', 0)} total | {sig.get('significant', 0)} significant",
                f"  Correlation Pairs  : {cn.get('total_edges', 0)} (threshold ≥ {cn.get('threshold', 0.3)})",
                f"  Sample Power       : {pa.get('power_estimate', 0):.3f} (target: {pa.get('power_target', 0.8):.2f})",
                f"  Sample Adequate    : {'Yes ✓' if pa.get('adequate') else 'No ✗'}",
                ""
            ]

        # ML
        lines += ["", "3. MACHINE LEARNING", sub]
        if ml and not ml.get("error"):
            metrics = ml.get("metrics", {})
            lines += [
                f"  Problem Type   : {ml.get('problem_type', 'N/A').title()}",
                f"  Best Model     : {ml.get('model_name', 'N/A')}",
                f"  CV Score       : {ml.get('cv_score', 0):.4f}",
                f"  Train / Test   : {ml.get('train_size', 0)} / {ml.get('test_size', 0)} samples",
                ""
            ]
            for metric, value in metrics.items():
                lines.append(f"  {metric.upper():12s}: {value:.4f}")

            fi = ml.get("feature_importance", [])
            if fi:
                lines += ["", "  Top Predictors:"]
                for i, feat in enumerate(fi[:5], 1):
                    lines.append(f"    {i}. {feat['feature']:25s} {feat['importance']:.4f}  [{feat.get('method','built_in')}]")
            lines.append("")

        # Insights
        insights = strategy.get("insights", []) if strategy else []
        lines += ["", "4. KEY BUSINESS INSIGHTS", sub]
        for i, ins in enumerate(insights, 1):
            conf = ins.get("confidence", "medium").upper()
            lines += [
                f"  {i}. [{conf}] {ins.get('title', 'Insight')}",
                f"     {ins.get('description', '')}",
                f"     Evidence: {ins.get('evidence', 'N/A')}",
                ""
            ]

        # Recommendations
        recs = strategy.get("recommendations", []) if strategy else []
        lines += ["", "5. RECOMMENDATIONS", sub]
        for i, rec in enumerate(recs, 1):
            lines += [
                f"  {i}. {rec.get('title', 'Recommendation')}",
                f"     ROI       : {rec.get('expected_roi', 0):.1f}%",
                f"     Impact    : {rec.get('impact', 'N/A')}  |  Effort: {rec.get('effort', 'N/A')}  |  Timeline: {rec.get('timeline', 'N/A')}",
                f"     How       : {rec.get('how', 'N/A')}",
            ]
            kpis = rec.get("kpis", [])
            if kpis:
                lines.append(f"     KPIs      : {', '.join(kpis)}")
            lines.append("")

        # Scenarios
        scenarios = strategy.get("scenarios", []) if strategy else []
        if scenarios:
            lines += ["", "6. WHAT-IF SCENARIOS", sub]
            for i, sc in enumerate(scenarios, 1):
                lines += [
                    f"  {i}. {sc.get('scenario', '')}",
                    f"     Current   : {sc.get('current_state', '')}",
                    f"     Projected : {sc.get('projected_impact', '')}",
                    f"     Impact    : {sc.get('revenue_impact', '')}",
                    ""
                ]

        # Risks
        risks = strategy.get("risk_matrix", []) if strategy else []
        if risks:
            lines += ["", "7. RISK ASSESSMENT", sub]
            for risk in risks[:4]:
                lines += [
                    f"  Recommendation : {risk.get('recommendation', '')}",
                    f"  Risk Level     : {risk.get('risk_level', 'Unknown')}",
                    f"  Risk-Adj ROI   : {risk.get('risk_adjusted_roi', 0):.1f}%",
                    f"  Mitigation     : {risk.get('mitigation', '')}",
                    ""
                ]

        # Business translation
        if strategy and strategy.get("llm_output"):
            bt = strategy["llm_output"].get("business_translation", {})
            if bt:
                lines += ["", "8. BUSINESS LANGUAGE SUMMARY", sub]
                for key, val in bt.items():
                    lines.append(f"  • {key.replace('_', ' ').title()}: {val}")
                lines.append("")

        lines += ["", sep, "  END OF REPORT — Agentic BI Swarm", sep]
        return nl.join(lines)


class ArtifactExporter:
    """Export pipeline artifacts to disk."""

    def export_all(self, mb_state: Dict, output_dir: str = "outputs/final_reports") -> Dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)
        exported = {}

        # Export logs
        logs = mb_state.get("logs", [])
        log_path = os.path.join(output_dir, "pipeline_logs.txt")
        with open(log_path, "w") as f:
            for entry in logs:
                f.write(f"[{entry['timestamp']}] {entry['message']}\n")
        exported["logs"] = log_path

        # Export quality summary
        quality_path = os.path.join(output_dir, "quality_summary.json")
        quality_data = {}
        for agent_name, agent_data in mb_state.get("agents", {}).items():
            if isinstance(agent_data.get("data"), dict):
                qs = agent_data["data"].get("quality_score")
                if qs is not None:
                    quality_data[agent_name] = {
                        "quality_score": qs,
                        "timestamp": agent_data.get("timestamp", "")
                    }
        with open(quality_path, "w") as f:
            json.dump(quality_data, f, indent=2)
        exported["quality_summary"] = quality_path

        return exported
