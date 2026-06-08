from abc import ABC, abstractmethod
from typing import Any, Dict

class Agent(ABC):
    """
    Base class for all agents in the Agentic BI Swarm.
    Every agent must implement execute() and can use validate() for output checking.
    """
    def __init__(self, name: str, config: Dict = None):
        self.name = name
        self.config = config or {}
        self.transformations_log = []

    @abstractmethod
    def execute(self, message_board, retry: bool = False) -> Dict[str, Any]:
        """
        Execute the agent's task.

        Args:
            message_board: The shared MessageBoard instance
            retry: Whether this is a retry attempt after quality gate failure

        Returns:
            Dict with keys: 'type' (str), 'data' (dict)
        """
        pass

    def validate(self, output: Dict[str, Any]) -> tuple[bool, str]:
        """
        Validate agent output structure.

        Returns:
            (is_valid, message)
        """
        if not output:
            return False, "Output is empty"
        if 'type' not in output:
            return False, "Output missing 'type' field"
        if 'data' not in output:
            return False, "Output missing 'data' field"
        if not isinstance(output['data'], dict):
            return False, "Output 'data' must be a dict"
        return True, "Valid output"

    def log_transform(self, operation: str, details: str):
        """Log a transformation operation for audit trail."""
        self.transformations_log.append({
            "operation": operation,
            "details": details
        })
