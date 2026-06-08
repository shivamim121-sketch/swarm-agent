"""
Strategist Agent - Week 5 (Production Grade).
LLM-powered business insights, ROI, scenarios, risk matrix.
Dependencies: statistician (eda_report) + ml_engineer (models).
"""
import json
from .base_agent import Agent
from src.tools.strategy_tools import ROICalculator, ScenarioSimulator, PriorityMatrix, RiskAssessor
from src.utils.llm_client import LLMClient


class StrategistAgent(Agent):
    """
    Strategist Agent:
    - Uses LLMClient (Groq → OpenAI → structured fallback)
    - ROI calculation for every recommendation
    - 3 what-if scenarios
    - Risk matrix with risk-adjusted ROI
    - Business language translation
    - Priority matrix (Impact × Effort quadrant)
    """

    def __init__(self, config=None):
        super().__init__("strategist", config)
        self.llm = LLMClient(provider="auto")
        self.roi_calc = ROICalculator()
        self.scenario_sim = ScenarioSimulator()
        self.priority_matrix = PriorityMatrix()
        self.risk_assessor = RiskAssessor()

    def execute(self, message_board, retry=False):
        eda = message_board.get("statistician", "eda_report")
        ml = message_board.get("ml_engineer", "models")

        if not eda:
            return self._error("Missing EDA report from Statistician")
        if not ml:
            return self._error("Missing ML results from ML Engineer")

        eda_summary = eda.get("eda_summary", {})
        ml_metrics = ml.get("metrics", {})
        problem_type = ml.get("problem_type", "unknown")
        target_col = ml.get("target_column", "target")
        feature_importance = ml.get("feature_importance", [])
        model_name = ml.get("model_name", "Unknown")
        cv_score = ml.get("cv_score", 0)

        # ── LLM-powered strategy ───────────────────────────────────────────
        llm_output = self._call_llm(eda_summary, ml_metrics, problem_type, target_col, feature_importance, model_name)

        # ── Build insights (merge LLM + rule-based) ───────────────────────
        insights = self._build_insights(llm_output, eda_summary, ml_metrics, problem_type, target_col, feature_importance, model_name, cv_score)

        # ── Build recommendations (merge LLM + rule-based) ────────────────
        recommendations = self._build_recommendations(llm_output, ml_metrics, problem_type, feature_importance, target_col, model_name)

        # ── Attach ROI to each recommendation ─────────────────────────────
        for rec in recommendations:
            rec["expected_roi"] = self.roi_calc.calculate(rec, ml_metrics, problem_type)

        # ── Scenarios ─────────────────────────────────────────────────────
        scenarios = self.scenario_sim.simulate(ml_metrics, problem_type, feature_importance)

        # ── Risk matrix ───────────────────────────────────────────────────
        risk_matrix = self.risk_assessor.assess(recommendations)

        # ── Priority matrix ───────────────────────────────────────────────
        priority_quadrant = self.priority_matrix.build(recommendations)

        # ── Business language translation ─────────────────────────────────
        business_translation = self._translate(ml_metrics)

        quality_score = self._quality_score(insights, recommendations, scenarios)

        return {
            "type": "insights",
            "data": {
                "insights": insights,
                "recommendations": recommendations,
                "scenarios": scenarios,
                "risk_matrix": risk_matrix,
                "priority_quadrant": priority_quadrant,
                "llm_output": {
                    "provider": self.llm.provider,
                    "business_translation": business_translation,
                    "raw": llm_output
                },
                "quality_score": quality_score
            }
        }

    # ── Private helpers ────────────────────────────────────────────────────

    def _error(self, msg):
        return {"type": "insights", "data": {"quality_score": 0, "error": msg}}

    def _call_llm(self, eda_summary, ml_metrics, problem_type, target_col, feature_importance, model_name):
        top5_features = [{"feature": f["feature"], "importance": round(f["importance"], 4)} for f in feature_importance[:5]]
        prompt = f"""You are a senior business strategist at Fractal Analytics.

DATASET OVERVIEW:
- Total Records: {eda_summary.get('total_rows', 'N/A')}
- Columns: {eda_summary.get('total_columns', 'N/A')}
- Numeric Features: {len(eda_summary.get('numeric_columns', []))}

ML MODEL RESULTS:
- Problem Type: {problem_type}
- Target Variable: {target_col}
- Best Model: {model_name}
- Performance: {json.dumps(ml_metrics, indent=2)}
- Top 5 Features: {json.dumps(top5_features, indent=2)}

Generate a comprehensive business strategy. Respond ONLY with valid JSON:
{{
  "insights": [
    {{"title": "...", "description": "...", "evidence": "...", "confidence": "high|medium|low"}}
  ],
  "recommendations": [
    {{"title": "...", "description": "...", "impact": "High|Medium|Low", "effort": "High|Medium|Low", "timeline": "...", "how": "...", "kpis": ["..."]}}
  ],
  "risk_matrix": [],
  "business_translation": {{}}
}}"""

        try:
            result = self.llm.generate(prompt, response_format="json")
            if isinstance(result, dict) and result:
                return result
        except Exception:
            pass
        return {}

    def _build_insights(self, llm_out, eda_summary, ml_metrics, problem_type, target_col, feature_importance, model_name, cv_score):
        insights = []

        # Use LLM insights if available
        if llm_out.get("insights"):
            insights.extend(llm_out["insights"][:3])

        # Always add rule-based insights
        total_rows = eda_summary.get("total_rows", 0)
        total_cols = eda_summary.get("total_columns", 0)
        insights.append({
            "title": "Dataset Scale & Complexity",
            "description": f"Analysis covers {total_rows:,} records across {total_cols} dimensions, providing a robust foundation for {problem_type} modeling.",
            "evidence": f"rows={total_rows}, cols={total_cols}",
            "confidence": "high"
        })

        if problem_type == "classification":
            acc = ml_metrics.get("accuracy", 0)
            f1 = ml_metrics.get("f1", 0)
            conf = "high" if acc > 0.8 else "medium" if acc > 0.7 else "low"
            insights.append({
                "title": "Predictive Model Reliability",
                "description": f"{model_name} achieves {acc:.1%} accuracy with F1={f1:.3f} for predicting '{target_col}'.",
                "evidence": f"accuracy={acc:.3f}, f1={f1:.3f}, cv_score={cv_score:.3f}",
                "confidence": conf
            })
        else:
            r2 = ml_metrics.get("r2", 0)
            rmse = ml_metrics.get("rmse", 0)
            conf = "high" if r2 > 0.7 else "medium" if r2 > 0.5 else "low"
            insights.append({
                "title": "Variance Explained by Model",
                "description": f"{model_name} explains {r2:.1%} of variance in '{target_col}' (RMSE={rmse:.2f}).",
                "evidence": f"r2={r2:.3f}, rmse={rmse:.2f}",
                "confidence": conf
            })

        if feature_importance:
            top = feature_importance[0]
            insights.append({
                "title": f"Primary Driver: {top['feature']}",
                "description": f"'{top['feature']}' is the strongest predictor (importance={top['importance']:.4f}). Operational focus here has the highest leverage.",
                "evidence": f"feature_importance_rank=1, score={top['importance']:.4f}",
                "confidence": "high"
            })

        return insights

    def _build_recommendations(self, llm_out, ml_metrics, problem_type, feature_importance, target_col, model_name):
        recs = []

        # Use LLM recommendations if available
        if llm_out.get("recommendations"):
            for r in llm_out["recommendations"][:3]:
                if "impact" not in r:
                    r["impact"] = "High"
                if "effort" not in r:
                    r["effort"] = "Medium"
                recs.append(r)

        # Always add rule-based recommendations
        if problem_type == "classification":
            acc = ml_metrics.get("accuracy", 0)
            prec = ml_metrics.get("precision", 0)
            rec_val = ml_metrics.get("recall", 0)
            f1 = ml_metrics.get("f1", 0)
            recs.append({
                "title": "Deploy Real-Time Predictive Scoring",
                "description": f"Operationalize the {acc:.1%}-accurate {model_name} to score {target_col} in real time, enabling proactive intervention.",
                "impact": "High",
                "effort": "Medium",
                "timeline": "2-3 months",
                "how": "Wrap model in REST API; integrate into CRM/ops platform; schedule batch scoring nightly",
                "kpis": [f"Precision: {prec:.1%}", f"Recall: {rec_val:.1%}", "False Positive Rate < 10%", "API latency < 200ms"]
            })
        else:
            r2 = ml_metrics.get("r2", 0)
            recs.append({
                "title": "Embed Forecasting in Planning Cycle",
                "description": f"Use the {r2:.1%} R²-accuracy {model_name} to drive monthly planning with data-backed forecasts.",
                "impact": "High",
                "effort": "Medium",
                "timeline": "1-2 months",
                "how": "Schedule automated forecasts; pipe output into BI dashboards for planners",
                "kpis": ["MAPE < 15%", "Forecast horizon 30 days", "Adoption by planning team > 80%"]
            })

        if feature_importance and len(feature_importance) >= 2:
            t1 = feature_importance[0]["feature"]
            t2 = feature_importance[1]["feature"]
            recs.append({
                "title": f"Focus Ops on {t1} and {t2}",
                "description": f"These two features drive the most model signal. Targeted improvements here yield the fastest ROI.",
                "impact": "High",
                "effort": "Low",
                "timeline": "1 month",
                "how": "A/B test operational changes targeting these variables; measure uplift weekly",
                "kpis": ["Feature metric improvement > 10%", "Experiment significance p < 0.05"]
            })

        recs.append({
            "title": "Establish Continuous Model Monitoring",
            "description": "Set up automated drift detection and weekly accuracy reviews to maintain model performance over time.",
            "impact": "Medium",
            "effort": "Low",
            "timeline": "3 weeks",
            "how": "Weekly holdout scoring; alert on >5% accuracy drop; quarterly retraining schedule",
            "kpis": ["Drift alert SLA < 24h", "Retraining cadence ≤ quarterly"]
        })

        return recs

    def _translate(self, ml_metrics):
        t = {}
        if "accuracy" in ml_metrics:
            t["accuracy"] = f"We correctly identify {ml_metrics['accuracy']:.0%} of all cases"
        if "precision" in ml_metrics:
            t["precision"] = f"When we flag a case, we are right {ml_metrics['precision']:.0%} of the time"
        if "recall" in ml_metrics:
            t["recall"] = f"We catch {ml_metrics['recall']:.0%} of all actual positive cases"
        if "f1" in ml_metrics:
            t["f1_score"] = f"Balanced model performance score: {ml_metrics['f1']:.3f} out of 1.0"
        if "r2" in ml_metrics:
            t["r2"] = f"Model explains {ml_metrics['r2']:.0%} of outcome variation"
        if "rmse" in ml_metrics:
            t["rmse"] = f"Average prediction error: {ml_metrics['rmse']:.2f} units"
        return t

    def _quality_score(self, insights, recommendations, scenarios):
        score = 40.0
        score += min(30, len(insights) * 6)
        score += min(20, len(recommendations) * 5)
        score += min(10, len(scenarios) * 3)
        return min(100.0, round(score, 1))
