import json
import os
from datetime import datetime
from typing import Any, Dict, Optional

class MessageBoard:
    """
    Shared state manager for the Agentic BI Swarm.
    Handles JSON state storage with versioning and DataFrame serialization via Parquet.
    """
    def __init__(self, state_file: str = None):
        self.state_file = state_file
        self.state = {
            "version": 0,
            "agents": {},
            "artifacts": {},
            "quality_checks": {},
            "logs": [],
            "pipeline_status": "initialized"
        }
        if state_file:
            self._load_state()

    def post(self, agent_name: str, output_type: str, data: Any):
        """Post output from an agent to the message board."""
        # Handle DataFrames by saving to parquet
        processed_data = self._serialize_data(data, agent_name, output_type)

        self.state["agents"][agent_name] = {
            "output_type": output_type,
            "data": processed_data,
            "timestamp": datetime.now().isoformat()
        }
        self.state["version"] += 1
        self._persist_state()

    def get(self, agent_name: str, output_type: str = None):
        """Retrieve data from a specific agent."""
        agent_data = self.state["agents"].get(agent_name, {})
        if not agent_data:
            return None
        if output_type and agent_data.get("output_type") != output_type:
            return None

        raw_data = agent_data.get("data")
        return self._deserialize_data(raw_data)

    def log(self, message: str):
        """Log a message to the pipeline log."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "message": message
        }
        self.state["logs"].append(entry)
        print(f"[LOG] {message}")

    def _serialize_data(self, data: Any, agent_name: str, output_type: str) -> Any:
        """Serialize data for storage. DataFrames are saved as Parquet files."""
        import pandas as pd

        if isinstance(data, pd.DataFrame):
            path = f"outputs/artifacts/{agent_name}_{output_type}_dataframe.parquet"
            os.makedirs(os.path.dirname(path), exist_ok=True)
            data.to_parquet(path, index=False)
            return {"__dataframe__": path}

        if isinstance(data, dict):
            result = {}
            for key, value in data.items():
                if isinstance(value, pd.DataFrame):
                    path = f"outputs/artifacts/{agent_name}_{output_type}_{key}.parquet"
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    value.to_parquet(path, index=False)
                    result[key] = {"__dataframe__": path}
                else:
                    result[key] = value
            return result

        return data

    def _deserialize_data(self, data: Any) -> Any:
        """Deserialize data from storage. DataFrames are loaded from Parquet files."""
        import pandas as pd

        if isinstance(data, dict):
            if "__dataframe__" in data:
                return pd.read_parquet(data["__dataframe__"])

            result = {}
            for key, value in data.items():
                if isinstance(value, dict) and "__dataframe__" in value:
                    result[key] = pd.read_parquet(value["__dataframe__"])
                else:
                    result[key] = value
            return result

        return data

    def _persist_state(self):
        """Persist state to JSON file."""
        if not self.state_file:
            return
        try:
            os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
        except Exception:
            pass
        try:
            with open(self.state_file, 'w') as f:
                json.dump(self.state, f, indent=2, default=str)
        except (TypeError, ValueError) as e:
            # If serialization fails (e.g., non-serializable objects), skip persist
            pass

    def _load_state(self):
        """Load state from JSON file."""
        try:
            with open(self.state_file, 'r') as f:
                self.state = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    def get_logs(self):
        """Return all logs."""
        return self.state["logs"]

    def get_status(self):
        """Return current pipeline status."""
        return {
            "version": self.state["version"],
            "completed_agents": list(self.state["agents"].keys()),
            "pipeline_status": self.state.get("pipeline_status", "unknown")
        }
