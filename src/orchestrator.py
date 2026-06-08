"""
Orchestrator - Week 8 (Production + Advanced Features).
Adds: HITL checkpoints, Agent Reflection, Custom Agent support.
"""
import os
import traceback
import yaml
from typing import Dict, List, Tuple, Optional

from src.message_board import MessageBoard
from src.agents import (
    DataEngineerAgent, StatisticianAgent,
    MLEngineerAgent, StrategistAgent, DesignerAgent
)
from src.agent_reflection import ReflectionEngine
from src.human_in_loop import HITLManager

DEPENDENCY_GRAPH = {
    "data_engineer": {"prerequisites": [],                              "outputs": ["cleaned_data"]},
    "statistician":  {"prerequisites": ["data_engineer"],               "outputs": ["eda_report"]},
    "ml_engineer":   {"prerequisites": ["data_engineer","statistician"],"outputs": ["models"]},
    "strategist":    {"prerequisites": ["statistician","ml_engineer"],  "outputs": ["insights"]},
    "designer":      {"prerequisites": ["all"],                         "outputs": ["pdf_report"]},
}

DEFAULT_QUALITY_GATES = {
    "data_engineer": {"min_score": 70},
    "statistician":  {"min_score": 60},
    "ml_engineer":   {"min_score": 60},
    "strategist":    {"min_score": 50},
    "designer":      {"min_score": 0},
}


class Orchestrator:
    """
    Manages the full Agentic BI Swarm pipeline.
    Week 8: supports HITL, reflection, custom agents, benchmarking hooks.
    """

    def __init__(
        self,
        message_board: MessageBoard,
        config_path: str = "config/orchestrator.yaml",
        hitl_manager: Optional[HITLManager] = None,
        custom_agents: Dict = None
    ):
        self.mb = message_board
        self.config = self._load_config(config_path)
        self._dependency_graph = {
            **self.config.get("dependency_graph", DEPENDENCY_GRAPH),
            **(custom_agents or {})
        }
        self.quality_gates = self.config.get("quality_gates", DEFAULT_QUALITY_GATES)
        self.hitl = hitl_manager or HITLManager(mode="auto")
        self.agent_registry: Dict = {
            "data_engineer": DataEngineerAgent(),
            "statistician":  StatisticianAgent(),
            "ml_engineer":   MLEngineerAgent(),
            "strategist":    StrategistAgent(),
            "designer":      DesignerAgent(),
        }
        # Register any custom agents
        if custom_agents:
            from src.custom_agent_builder import CustomAgentBuilder
            builder = CustomAgentBuilder()
            loaded = builder.load_all()
            self.agent_registry.update(loaded)

    # ── Public API ──────────────────────────────────────────────────────────

    def run_pipeline(self, dataset_path: str, business_question: str) -> Dict:
        """Run the full agent pipeline end-to-end."""
        for d in ["outputs/artifacts", "outputs/models", "outputs/final_reports"]:
            os.makedirs(d, exist_ok=True)

        self.mb.post("user", "input", {"dataset": dataset_path, "question": business_question})
        self.mb.state["pipeline_status"] = "running"

        self.mb.log("=" * 60)
        self.mb.log("AGENTIC BI SWARM — PIPELINE STARTED")
        self.mb.log(f"Dataset  : {dataset_path}")
        self.mb.log(f"Question : {business_question}")
        self.mb.log(f"HITL     : {self.hitl.mode} | Agents under review: {self.hitl.agents_requiring_review or 'none'}")
        self.mb.log("=" * 60)

        execution_order = self._topological_sort()
        self.mb.log(f"Execution order: {' → '.join(execution_order)}")

        stats = {"passed": [], "failed": [], "skipped": []}

        for agent_name in execution_order:
            can_run, reason = self.can_execute(agent_name)
            if not can_run:
                self.mb.log(f"⏭  SKIP {agent_name}: {reason}")
                stats["skipped"].append(agent_name)
                continue

            self.mb.log(f"\n{'─'*50}")
            self.mb.log(f"▶  EXECUTING: {agent_name.upper()}")

            passed = self._run_with_reflection(agent_name)
            (stats["passed"] if passed else stats["failed"]).append(agent_name)

        self.mb.state["pipeline_status"] = "completed"
        self.mb.log(
            f"\n{'='*60}\nPIPELINE COMPLETED  "
            f"✓{len(stats['passed'])} passed  "
            f"✗{len(stats['failed'])} failed  "
            f"⏭{len(stats['skipped'])} skipped\n{'='*60}"
        )
        return self.mb.state

    def can_execute(self, agent_name: str) -> Tuple[bool, str]:
        prereqs = self._dependency_graph[agent_name]["prerequisites"]
        if prereqs == ["all"]:
            for other in set(self._dependency_graph.keys()) - {agent_name}:
                if other not in self.mb.state["agents"]:
                    return False, f"Waiting for: {other}"
            return True, "All prerequisites complete"
        for prereq in prereqs:
            if prereq not in self.mb.state["agents"]:
                return False, f"Missing prerequisite: {prereq}"
        return True, "Ready"

    def check_quality(self, agent_name: str, output: Dict) -> Tuple[bool, str]:
        gate = self.quality_gates.get(agent_name)
        if not gate:
            return True, "No quality gate"
        score = output.get("data", {}).get("quality_score", 0)
        min_score = gate.get("min_score", 0)
        if score < min_score:
            return False, f"Quality {score:.1f} < min {min_score}"
        return True, f"Quality {score:.1f} ≥ min {min_score} ✓"

    @property
    def dependency_graph(self):
        return self._dependency_graph

    # ── Private ─────────────────────────────────────────────────────────────

    def _run_with_reflection(self, agent_name: str, max_attempts: int = 3) -> bool:
        """Run agent with reflection-based retry on quality gate failure."""
        agent = self.agent_registry[agent_name]
        adjusted_params: Dict = {}

        for attempt in range(1, max_attempts + 1):
            retry = (attempt > 1)
            label = f"Attempt {attempt}/{max_attempts}"

            try:
                # Pass adjusted params if this is a reflection retry
                output = agent.execute(self.mb, retry=retry, **adjusted_params)
            except TypeError:
                # Agent doesn't accept extra kwargs — call without them
                output = agent.execute(self.mb, retry=retry)
            except Exception as e:
                self.mb.log(f"✗  ERROR [{label}] {agent_name}: {e}")
                self.mb.log(f"   {traceback.format_exc()[-300:]}")
                if attempt >= max_attempts:
                    return False
                continue

            valid, vmsg = agent.validate(output)
            if not valid:
                self.mb.log(f"✗  VALIDATION FAIL [{label}] {agent_name}: {vmsg}")
                if attempt >= max_attempts:
                    return False
                continue

            passed, qmsg = self.check_quality(agent_name, output)
            self.mb.log(f"   Quality: {qmsg}")

            if passed:
                # ── HITL checkpoint ────────────────────────────────────────
                if self.hitl.requires_review(agent_name):
                    summary = self.hitl.build_cli_summary(agent_name, output)
                    decision = self.hitl.request_review(agent_name, output, summary)
                    self.mb.log(f"   HITL decision for {agent_name}: {decision.upper()}")
                    if decision == "rejected":
                        self.mb.log(f"⚠  HITL rejected {agent_name}. Retrying...")
                        if attempt >= max_attempts:
                            return False
                        adjusted_params = ReflectionEngine.reflect(agent_name, output, 0, attempt)
                        continue
                    # Use potentially modified output
                    pending = self.hitl._pending
                    if pending and pending.status == "modified":
                        output["data"].update(pending.get_final_output().get("data", {}))

                self.mb.post(agent_name, output["type"], output["data"])
                self.mb.log(f"✓  PASS {agent_name}: {qmsg}")
                return True

            # Quality gate failed → reflect
            self.mb.log(f"⚠  QUALITY FAIL [{label}] {agent_name}")
            if attempt >= max_attempts:
                # Best-effort post
                self.mb.post(agent_name, output["type"], output["data"])
                self.mb.log(f"⚠  Posted {agent_name} (below quality gate — best effort)")
                return False

            score = output.get("data", {}).get("quality_score", 0)
            adjusted_params = ReflectionEngine.reflect(agent_name, output, score, attempt)
            self.mb.log(f"   Reflection adjustments: {list(adjusted_params.keys())}")

        return False

    def _load_config(self, path: str) -> Dict:
        try:
            with open(path, "r") as f:
                return yaml.safe_load(f)
        except Exception:
            return {"dependency_graph": DEPENDENCY_GRAPH, "quality_gates": DEFAULT_QUALITY_GATES}

    def _topological_sort(self) -> List[str]:
        all_agents = list(self._dependency_graph.keys())
        in_degree = {a: 0 for a in all_agents}
        adj = {a: [] for a in all_agents}

        for agent, info in self._dependency_graph.items():
            prereqs = info["prerequisites"]
            if prereqs == ["all"]:
                for other in all_agents:
                    if other != agent:
                        adj[other].append(agent)
                        in_degree[agent] += 1
            else:
                for prereq in prereqs:
                    if prereq in self._dependency_graph:
                        adj[prereq].append(agent)
                        in_degree[agent] += 1

        queue = [a for a, d in in_degree.items() if d == 0]
        order = []
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for nb in adj[cur]:
                in_degree[nb] -= 1
                if in_degree[nb] == 0:
                    queue.append(nb)

        order.extend(a for a in all_agents if a not in order)
        return order
