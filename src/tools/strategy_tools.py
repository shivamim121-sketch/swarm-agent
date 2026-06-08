"""
Strategy Tools for the Strategist Agent.
Provides: ROI calculator, scenario simulator, priority matrix, risk assessor.
"""
import math
from typing import Dict, List, Any


class ROICalculator:
    """Calculate ROI for recommendations based on model metrics."""

    def calculate(self, recommendation: Dict, ml_metrics: Dict, problem_type: str) -> float:
        base_roi = 100.0
        impact = recommendation.get("impact", "Medium")
        effort = recommendation.get("effort", "Medium")

        impact_mult = {"High": 1.8, "Medium": 1.2, "Low": 0.7}.get(impact, 1.2)
        effort_mult = {"Low": 1.5, "Medium": 1.0, "High": 0.6}.get(effort, 1.0)

        if problem_type == "classification":
            accuracy = ml_metrics.get("accuracy", 0.5)
            f1 = ml_metrics.get("f1", 0.5)
            perf_mult = (accuracy + f1) / 2
        else:
            r2 = max(0, ml_metrics.get("r2", 0))
            perf_mult = r2

        roi = base_roi * impact_mult * effort_mult * (1 + perf_mult)
        return round(roi, 1)


class ScenarioSimulator:
    """What-if scenario analysis."""

    def simulate(self, ml_metrics: Dict, problem_type: str, feature_importance: List[Dict]) -> List[Dict]:
        scenarios = []

        if problem_type == "classification":
            acc = ml_metrics.get("accuracy", 0)
            prec = ml_metrics.get("precision", 0)
            rec = ml_metrics.get("recall", 0)
            f1 = ml_metrics.get("f1", 0)

            scenarios.append({
                "scenario": "Improve precision by 10% via threshold tuning",
                "current_state": f"Precision: {prec:.1%}",
                "assumption": "Raise classification threshold from 0.5 to 0.6",
                "projected_impact": f"Precision → {min(1.0, prec * 1.1):.1%}, slight recall drop",
                "revenue_impact": "+15% reduction in false-positive interventions",
                "effort": "Low"
            })
            scenarios.append({
                "scenario": "Increase recall by 15% via data augmentation",
                "current_state": f"Recall: {rec:.1%}",
                "assumption": "Add 20% more labeled samples for minority class",
                "projected_impact": f"Recall → {min(1.0, rec * 1.15):.1%}",
                "revenue_impact": "+20% case capture rate",
                "effort": "High"
            })
            scenarios.append({
                "scenario": "Improve F1 with ensemble stacking",
                "current_state": f"F1: {f1:.3f}",
                "assumption": "Stack top 3 models from CV comparison",
                "projected_impact": f"F1 → {min(1.0, f1 * 1.08):.3f} (estimated)",
                "revenue_impact": "+8% overall model performance",
                "effort": "Medium"
            })
        else:
            r2 = ml_metrics.get("r2", 0)
            rmse = ml_metrics.get("rmse", 0)
            scenarios.append({
                "scenario": "Improve R² via polynomial feature expansion",
                "current_state": f"R²: {r2:.3f}",
                "assumption": "Add degree-2 polynomial features for top 3 predictors",
                "projected_impact": f"R² → {min(1.0, r2 * 1.1):.3f}",
                "revenue_impact": "+10% forecast accuracy",
                "effort": "Medium"
            })
            scenarios.append({
                "scenario": "Reduce RMSE with hyperparameter tuning",
                "current_state": f"RMSE: {rmse:.2f}",
                "assumption": "Bayesian hyperparameter optimization",
                "projected_impact": f"RMSE → {rmse * 0.9:.2f}",
                "revenue_impact": "+12% prediction confidence",
                "effort": "Low"
            })

        if feature_importance:
            top = feature_importance[0]
            fname = top["feature"]
            scenarios.append({
                "scenario": f"Intervene on top driver: {fname}",
                "current_state": f"{fname} importance: {top['importance']:.4f}",
                "assumption": f"Improve {fname} by 20% through targeted program",
                "projected_impact": "Cascading positive effect on target variable",
                "revenue_impact": "+18% predicted outcome improvement",
                "effort": "Medium"
            })

        return scenarios


class PriorityMatrix:
    """Create Impact vs Effort priority quadrant."""

    def build(self, recommendations: List[Dict]) -> Dict:
        matrix = {
            "high_impact_low_effort": [],
            "high_impact_high_effort": [],
            "low_impact_low_effort": [],
            "low_impact_high_effort": [],
            "medium_anything": []
        }

        for rec in recommendations:
            impact = rec.get("impact", "Medium")
            effort = rec.get("effort", "Medium")
            title = rec.get("title", "Unnamed")

            if impact == "High" and effort == "Low":
                matrix["high_impact_low_effort"].append(title)
            elif impact == "High" and effort in ("Medium", "High"):
                matrix["high_impact_high_effort"].append(title)
            elif impact == "Low" and effort == "Low":
                matrix["low_impact_low_effort"].append(title)
            elif impact == "Low" and effort in ("Medium", "High"):
                matrix["low_impact_high_effort"].append(title)
            else:
                matrix["medium_anything"].append(title)

        matrix["quick_wins"] = matrix["high_impact_low_effort"]
        matrix["strategic_investments"] = matrix["high_impact_high_effort"]
        matrix["fill_ins"] = matrix["low_impact_low_effort"]
        matrix["deprioritize"] = matrix["low_impact_high_effort"]

        return matrix


class RiskAssessor:
    """Assess risks for each recommendation."""

    RISK_TEMPLATES = {
        "High": [
            "Model performance degradation if distribution shifts significantly",
            "High implementation cost may exceed ROI if adoption is slow",
            "Requires cross-functional coordination and change management"
        ],
        "Medium": [
            "Dependent on data pipeline reliability and freshness",
            "Results may vary across market segments",
            "Requires periodic revalidation as business context evolves"
        ],
        "Low": [
            "Minimal risk — isolated, reversible action",
            "Easy to roll back if results are not as expected"
        ]
    }

    def assess(self, recommendations: List[Dict]) -> List[Dict]:
        risks = []
        for rec in recommendations:
            impact = rec.get("impact", "Medium")
            effort = rec.get("effort", "Medium")
            roi = rec.get("expected_roi", 0)

            # Risk level
            if impact == "High" and effort == "High":
                risk_level = "High"
            elif impact == "High" or effort == "High":
                risk_level = "Medium"
            else:
                risk_level = "Low"

            risk_items = self.RISK_TEMPLATES.get(risk_level, self.RISK_TEMPLATES["Medium"])

            risks.append({
                "recommendation": rec.get("title", "Unnamed"),
                "risk_level": risk_level,
                "risks": risk_items,
                "mitigation": self._get_mitigation(risk_level),
                "expected_roi": roi,
                "risk_adjusted_roi": round(roi * (0.6 if risk_level == "High" else 0.8 if risk_level == "Medium" else 0.95), 1)
            })

        return risks

    def _get_mitigation(self, risk_level: str) -> str:
        mitigations = {
            "High": "Pilot with 10% of users first; establish rollback plan; set up real-time monitoring",
            "Medium": "Schedule monthly performance reviews; document assumptions; appoint a responsible owner",
            "Low": "Standard QA review; log outcomes for future reference"
        }
        return mitigations.get(risk_level, "Review and monitor")
