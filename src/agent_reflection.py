"""
Week 8 Feature 5: Agent Reflection System.
When an agent fails a quality gate, it "reflects" on why it failed
and auto-adjusts its parameters before retrying.
Each agent class registers reflection strategies.
"""
from typing import Dict, Any, Optional, Callable
import logging

logger = logging.getLogger(__name__)


class ReflectionStrategy:
    """Base class for a reflection strategy."""

    def reflect(self, output: Dict, quality_score: float, attempt: int) -> Dict:
        """
        Analyze failed output and return adjusted parameters.

        Args:
            output: The agent's output that failed quality gate
            quality_score: The quality score that was too low
            attempt: Which retry attempt this is (1, 2, ...)

        Returns:
            Dict of adjusted parameters to pass to agent.execute()
        """
        return {}


class DataEngineerReflection(ReflectionStrategy):
    """Reflection for Data Engineer: relax imputation / outlier thresholds."""

    def reflect(self, output: Dict, quality_score: float, attempt: int) -> Dict:
        data = output.get("data", {})
        params = {}

        # If quality is low due to missing values — try more aggressive imputation
        missing = data.get("missing_analysis", {})
        high_missing_cols = [
            col for col, info in missing.items()
            if info.get("missing_percentage", 0) > 20
        ]
        if high_missing_cols:
            params["imputation_strategy"] = "aggressive"  # use mean for all
            params["drop_threshold"] = 0.5               # drop only >50% missing

        # If outliers are causing score drop — switch from cap to flag
        outlier_total = data.get("outlier_summary", {}).get("_total", {}).get("total_percentage", 0)
        if outlier_total > 10:
            params["outlier_strategy"] = "flag"  # flag instead of removing

        params["attempt"] = attempt
        return params


class MLEngineerReflection(ReflectionStrategy):
    """Reflection for ML Engineer: switch models, add interactions, adjust CV."""

    def reflect(self, output: Dict, quality_score: float, attempt: int) -> Dict:
        data = output.get("data", {})
        params = {"retry": True}

        metrics = data.get("metrics", {})
        problem_type = data.get("problem_type", "classification")

        if problem_type == "classification":
            f1 = metrics.get("f1", 0)
            if f1 < 0.6:
                # Add interaction features and use ensemble
                params["add_interactions"] = True
                params["use_ensemble"] = True

        elif problem_type == "regression":
            r2 = metrics.get("r2", 0)
            if r2 < 0.5:
                params["add_polynomial"] = True
                params["reduce_regularization"] = True

        params["attempt"] = attempt
        return params


class StatisticianReflection(ReflectionStrategy):
    """Reflection for Statistician: relax correlation threshold."""

    def reflect(self, output: Dict, quality_score: float, attempt: int) -> Dict:
        return {
            "correlation_threshold": 0.1,  # lower threshold → more edges
            "max_hypothesis_tests": 20,
            "attempt": attempt
        }


class ReflectionEngine:
    """
    Manages reflection strategies for all agents.
    Called by the Orchestrator when quality gate fails.
    """

    _strategies: Dict[str, ReflectionStrategy] = {
        "data_engineer": DataEngineerReflection(),
        "ml_engineer":   MLEngineerReflection(),
        "statistician":  StatisticianReflection(),
    }

    @classmethod
    def reflect(cls, agent_name: str, output: Dict, quality_score: float, attempt: int) -> Dict:
        """
        Get adjusted parameters for an agent that failed quality gate.

        Returns dict of adjusted params to be passed as kwargs to agent.execute().
        """
        strategy = cls._strategies.get(agent_name)
        if not strategy:
            return {"retry": True, "attempt": attempt}

        adjusted = strategy.reflect(output, quality_score, attempt)
        logger.info(f"Reflection [{agent_name}] attempt={attempt} adjustments={list(adjusted.keys())}")
        return adjusted

    @classmethod
    def register(cls, agent_name: str, strategy: ReflectionStrategy):
        """Register a custom reflection strategy for an agent."""
        cls._strategies[agent_name] = strategy

    @classmethod
    def get_reflection_log(cls) -> Dict:
        """Return info about registered strategies."""
        return {
            name: type(strategy).__name__
            for name, strategy in cls._strategies.items()
        }
