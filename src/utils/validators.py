"""
Quality gate validators for the Agentic BI Swarm.
"""

class QualityValidator:
    """Static validation methods for agent outputs."""

    @staticmethod
    def validate_data_quality(score: float, min_score: float = 70) -> tuple[bool, str]:
        """Validate data quality score meets minimum threshold."""
        if score >= min_score:
            return True, f"Quality score {score} meets minimum {min_score}"
        return False, f"Quality score {score} below minimum {min_score}"

    @staticmethod
    def validate_schema(schema: dict) -> tuple[bool, str]:
        """Validate schema is non-empty and well-formed."""
        if not schema or not isinstance(schema, dict):
            return False, "Schema is empty or invalid"
        return True, f"Schema valid with {len(schema)} columns"

    @staticmethod
    def validate_metrics(metrics: dict, problem_type: str) -> tuple[bool, str]:
        """Validate metrics dictionary contains required keys."""
        if not metrics or not isinstance(metrics, dict):
            return False, "No metrics provided"
        if problem_type == 'classification':
            if 'accuracy' not in metrics:
                return False, "Classification metrics missing accuracy"
        elif problem_type == 'regression':
            if 'r2' not in metrics:
                return False, "Regression metrics missing R2"
        return True, "Metrics valid"

    @staticmethod
    def validate_insights(insights: list) -> tuple[bool, str]:
        """Validate insights list is non-empty."""
        if not insights or not isinstance(insights, list):
            return False, "No insights generated"
        return True, f"Generated {len(insights)} insights"

    @staticmethod
    def validate_recommendations(recommendations: list) -> tuple[bool, str]:
        """Validate recommendations list is non-empty."""
        if not recommendations or not isinstance(recommendations, list):
            return False, "No recommendations generated"
        return True, f"Generated {len(recommendations)} recommendations"
