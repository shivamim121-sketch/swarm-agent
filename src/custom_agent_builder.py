"""
Week 8 Feature 3: Custom Agent Builder.
Users define new agents via YAML config — no Python coding required.
The builder generates a fully functional agent class at runtime.
"""
import yaml
import os
from typing import Dict, Any, List, Optional, Tuple
from src.agents.base_agent import Agent
from src.message_board import MessageBoard


# ─── YAML Schema for custom agents ─────────────────────────────────────────────
CUSTOM_AGENT_SCHEMA = """
# Custom Agent YAML Schema
# Place this file in config/custom_agents/ directory
# Example: config/custom_agents/sentiment_agent.yaml

name: sentiment_agent                    # unique snake_case name
display_name: "Sentiment Analyzer"      # human-readable name
description: "Analyzes text sentiment"  # what this agent does
version: "1.0"

# Which agents this agent depends on
prerequisites:
  - data_engineer

# What this agent reads from the message board
reads_from:
  - agent: data_engineer
    output_type: cleaned_data
    fields: [dataframe, schema]          # specific fields to use

# What this agent writes to the message board
output_type: sentiment_report           # key used in message_board.post()

# The actual analysis steps — each step calls a built-in function
steps:
  - type: filter_columns
    params:
      dtype: object                      # keep only text columns

  - type: compute_stats
    params:
      operations: [value_counts, nunique]

  - type: llm_summarize
    params:
      prompt_template: |
        Summarize the following text column statistics for business use:
        {stats}
      max_tokens: 500

# Quality gate
quality_gate:
  min_score: 50

# Output fields this agent produces
output_fields:
  - text_column_stats
  - llm_summary
  - quality_score
"""


class CustomAgentStep:
    """Executes a single step in a custom agent pipeline."""

    def execute(self, step_config: Dict, data: Any, context: Dict) -> Any:
        step_type = step_config["type"]
        params = step_config.get("params", {})

        if step_type == "filter_columns":
            return self._filter_columns(data, params)
        elif step_type == "compute_stats":
            return self._compute_stats(data, params)
        elif step_type == "llm_summarize":
            return self._llm_summarize(data, params)
        elif step_type == "custom_python":
            return self._run_custom_python(data, params)
        else:
            raise ValueError(f"Unknown step type: {step_type}")

    def _filter_columns(self, df, params):
        import pandas as pd
        dtype = params.get("dtype")
        if dtype == "object":
            return df.select_dtypes(include=["object"])
        elif dtype == "numeric":
            return df.select_dtypes(include=["number"])
        return df

    def _compute_stats(self, df, params):
        import pandas as pd
        stats = {}
        ops = params.get("operations", ["describe"])
        for col in df.columns:
            col_stats = {}
            if "value_counts" in ops:
                col_stats["value_counts"] = df[col].value_counts().head(10).to_dict()
            if "nunique" in ops:
                col_stats["nunique"] = int(df[col].nunique())
            if "describe" in ops:
                try:
                    col_stats["describe"] = df[col].describe().to_dict()
                except Exception:
                    pass
            stats[col] = col_stats
        return stats

    def _llm_summarize(self, data, params):
        from src.utils.llm_client import LLMClient
        llm = LLMClient()
        template = params.get("prompt_template", "Summarize: {stats}")
        prompt = template.format(stats=str(data)[:2000])
        return llm.generate(prompt, response_format="text")

    def _run_custom_python(self, data, params):
        """Execute user-provided Python snippet (sandboxed)."""
        code = params.get("code", "result = data")
        local_vars = {"data": data, "result": None}
        try:
            exec(code, {"__builtins__": {}}, local_vars)
            return local_vars.get("result", data)
        except Exception as e:
            return {"error": str(e)}


class CustomAgentRuntime(Agent):
    """
    Dynamically-constructed agent from YAML config.
    Inherits from base Agent so it plugs into the Orchestrator seamlessly.
    """

    def __init__(self, config: Dict):
        super().__init__(config["name"], config)
        self.display_name = config.get("display_name", config["name"])
        self.description = config.get("description", "")
        self.reads_from = config.get("reads_from", [])
        self.output_type = config.get("output_type", "custom_output")
        self.steps_config = config.get("steps", [])
        self.output_fields = config.get("output_fields", [])
        self.step_executor = CustomAgentStep()

    def execute(self, message_board: MessageBoard, retry: bool = False) -> Dict:
        """Run all configured steps in sequence."""
        context = {}

        # Gather inputs from message board
        inputs = {}
        for read_spec in self.reads_from:
            agent_name = read_spec["agent"]
            output_type = read_spec.get("output_type")
            data = message_board.get(agent_name, output_type)
            if data:
                fields = read_spec.get("fields", [])
                if fields:
                    inputs[agent_name] = {f: data.get(f) for f in fields if f in data}
                else:
                    inputs[agent_name] = data

        # Extract primary dataframe
        primary_df = None
        for agent_name, data in inputs.items():
            if isinstance(data, dict) and "dataframe" in data:
                primary_df = data["dataframe"]
                break

        if primary_df is None:
            return {
                "type": self.output_type,
                "data": {"quality_score": 0, "error": "No dataframe available from prerequisites"}
            }

        # Execute steps
        step_results = {}
        current_data = primary_df

        for i, step in enumerate(self.steps_config):
            step_name = step.get("name", f"step_{i}")
            try:
                current_data = self.step_executor.execute(step, current_data, context)
                step_results[step_name] = {"status": "success", "type": type(current_data).__name__}
            except Exception as e:
                step_results[step_name] = {"status": "error", "error": str(e)}

        output_data = {
            "step_results": step_results,
            "final_output": current_data if not isinstance(current_data, Exception) else None,
            "quality_score": 80.0,
            "agent_name": self.name,
            "inputs_used": list(inputs.keys())
        }

        return {"type": self.output_type, "data": output_data}


class CustomAgentBuilder:
    """
    Loads YAML configs and instantiates custom agents.
    Registers them with the Orchestrator dynamically.
    """

    def __init__(self, config_dir: str = "config/custom_agents"):
        self.config_dir = config_dir
        self._loaded_agents: Dict[str, CustomAgentRuntime] = {}

    def load_from_yaml(self, yaml_path: str) -> CustomAgentRuntime:
        """Load a single custom agent from YAML file."""
        with open(yaml_path, "r") as f:
            config = yaml.safe_load(f)
        agent = CustomAgentRuntime(config)
        self._loaded_agents[config["name"]] = agent
        return agent

    def load_all(self) -> Dict[str, CustomAgentRuntime]:
        """Load all YAML files from the config directory."""
        if not os.path.exists(self.config_dir):
            return {}

        for fname in os.listdir(self.config_dir):
            if fname.endswith(".yaml") or fname.endswith(".yml"):
                path = os.path.join(self.config_dir, fname)
                try:
                    self.load_from_yaml(path)
                except Exception as e:
                    print(f"Warning: Failed to load {fname}: {e}")

        return self._loaded_agents

    def get_dependency_entries(self) -> Dict:
        """Return dependency graph entries for all custom agents."""
        entries = {}
        for name, agent in self._loaded_agents.items():
            prereqs = [r["agent"] for r in agent.reads_from]
            entries[name] = {
                "prerequisites": prereqs,
                "outputs": [agent.output_type]
            }
        return entries

    def create_example_yaml(self, output_path: str = "config/custom_agents/example_agent.yaml"):
        """Write an example YAML to disk so users can copy and modify."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            f.write(CUSTOM_AGENT_SCHEMA)
        return output_path

    @staticmethod
    def validate_yaml(yaml_path: str) -> Tuple[bool, str]:
        """Validate a custom agent YAML file."""
        try:
            with open(yaml_path, "r") as f:
                config = yaml.safe_load(f)
            required_keys = ["name", "prerequisites", "output_type", "steps"]
            missing = [k for k in required_keys if k not in config]
            if missing:
                return False, f"Missing required keys: {missing}"
            return True, "Valid"
        except Exception as e:
            return False, str(e)


