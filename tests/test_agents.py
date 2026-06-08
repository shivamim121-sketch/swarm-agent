"""
Unit tests for Agentic BI Swarm agents.
Run: pytest tests/test_agents.py -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import pandas as pd
import numpy as np

from src.message_board import MessageBoard
from src.orchestrator import Orchestrator
from src.agents.data_engineer import DataEngineerAgent
from src.agents.statistician import StatisticianAgent
from src.agents.ml_engineer import MLEngineerAgent
from src.agents.strategist import StrategistAgent
from src.agents.designer import DesignerAgent
from src.tools.data_tools import SmartImputer, OutlierDetector, SQLEngine
from src.tools.stats_tools import HypothesisEngine, CorrelationNetwork
from src.tools.ml_tools import FeatureEngineer, AutoMLSelector
from src.tools.strategy_tools import ROICalculator, ScenarioSimulator
from src.utils.llm_client import LLMClient


# ─── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "age":      np.random.randint(18, 70, n),
        "income":   np.random.exponential(50000, n),
        "tenure":   np.random.randint(1, 60, n),
        "segment":  np.random.choice(["A", "B", "C"], n),
        "churn":    np.random.choice([0, 1], n)
    })


@pytest.fixture
def clean_message_board(tmp_path):
    return MessageBoard(state_file=str(tmp_path / "state.json"))


@pytest.fixture
def populated_board(sample_df, tmp_path):
    """A board with data_engineer output already posted."""
    mb = MessageBoard(state_file=str(tmp_path / "state.json"))
    mb.post("user", "input", {"dataset": "data/synthetic/churn_dataset.csv", "question": "Test?"})
    mb.post("data_engineer", "cleaned_data", {
        "dataframe": sample_df,
        "schema": {
            "age":     {"type": "numeric", "subtype": "int"},
            "income":  {"type": "numeric", "subtype": "float"},
            "tenure":  {"type": "numeric", "subtype": "int"},
            "segment": {"type": "categorical", "cardinality": 3},
            "churn":   {"type": "numeric", "subtype": "int"}
        },
        "quality_score": 90.0,
        "row_count": len(sample_df),
        "column_count": len(sample_df.columns),
        "rows_dropped": 0,
        "memory_mb": 0.1,
        "missing_analysis": {},
        "outlier_summary": {"_total": {"total_outliers": 0, "total_percentage": 0}},
        "imputation_log": {},
        "ddl": "CREATE TABLE data (age INT, income FLOAT, tenure INT, segment VARCHAR(255), churn INT);",
        "sample_inserts": "",
        "schema_documentation": "# Schema\n| Column | Type |\n|--------|------|\n| age | numeric |",
        "data_profile": {"total_rows": len(sample_df), "total_columns": 5, "memory_usage_mb": 0.1, "column_profiles": {}},
        "lineage_summary": {"total_operations": 1, "rows_affected": 0, "columns_affected": 0},
        "transformations": []
    })
    return mb


# ─── MessageBoard Tests ────────────────────────────────────────────────────────

class TestMessageBoard:
    def test_post_and_get(self, clean_message_board):
        clean_message_board.post("test_agent", "test_type", {"key": "value"})
        result = clean_message_board.get("test_agent", "test_type")
        assert result is not None
        assert result["key"] == "value"

    def test_get_missing_returns_none(self, clean_message_board):
        assert clean_message_board.get("nonexistent") is None

    def test_version_increments(self, clean_message_board):
        v0 = clean_message_board.state["version"]
        clean_message_board.post("a", "t", {})
        assert clean_message_board.state["version"] == v0 + 1

    def test_log(self, clean_message_board):
        clean_message_board.log("test message")
        logs = clean_message_board.get_logs()
        assert len(logs) == 1
        assert "test message" in logs[0]["message"]

    def test_dataframe_serialization(self, clean_message_board, sample_df, tmp_path):
        clean_message_board.post("test", "df", {"dataframe": sample_df})
        result = clean_message_board.get("test", "df")
        assert "dataframe" in result
        assert isinstance(result["dataframe"], pd.DataFrame)
        assert len(result["dataframe"]) == len(sample_df)


# ─── Orchestrator Tests ────────────────────────────────────────────────────────

class TestOrchestrator:
    def test_topological_sort(self, clean_message_board):
        orch = Orchestrator(clean_message_board)
        order = orch._topological_sort()
        assert order.index("data_engineer") < order.index("statistician")
        assert order.index("statistician") < order.index("ml_engineer")
        assert order.index("ml_engineer") < order.index("strategist")
        assert order.index("designer") == len(order) - 1

    def test_can_execute_no_prereqs(self, clean_message_board):
        orch = Orchestrator(clean_message_board)
        can, msg = orch.can_execute("data_engineer")
        assert can is True

    def test_can_execute_with_missing_prereq(self, clean_message_board):
        orch = Orchestrator(clean_message_board)
        can, msg = orch.can_execute("statistician")
        assert can is False
        assert "data_engineer" in msg

    def test_full_pipeline(self, tmp_path):
        """Integration test: full pipeline on real CSV."""
        mb = MessageBoard(state_file=str(tmp_path / "state.json"))
        orch = Orchestrator(mb)
        result = orch.run_pipeline("data/synthetic/churn_dataset.csv", "Who will churn?")
        agent_names = [a for a in result["agents"].keys() if a != "user"]
        assert "data_engineer" in agent_names
        assert result["pipeline_status"] == "completed"


# ─── Data Engineer Tests ──────────────────────────────────────────────────────

class TestDataEngineer:
    def test_execute_returns_correct_type(self, clean_message_board):
        clean_message_board.post("user", "input", {
            "dataset": "data/synthetic/churn_dataset.csv",
            "question": "Test?"
        })
        agent = DataEngineerAgent()
        output = agent.execute(clean_message_board)
        assert output["type"] == "cleaned_data"
        assert "data" in output

    def test_quality_score_positive(self, clean_message_board):
        clean_message_board.post("user", "input", {
            "dataset": "data/synthetic/churn_dataset.csv",
            "question": "Test?"
        })
        agent = DataEngineerAgent()
        output = agent.execute(clean_message_board)
        assert output["data"]["quality_score"] > 0

    def test_missing_data_handled(self, clean_message_board, tmp_path):
        # Create CSV with missing values
        df = pd.DataFrame({
            "a": [1, 2, None, 4, 5],
            "b": ["x", None, "z", "x", "y"],
            "target": [0, 1, 0, 1, 0]
        })
        path = str(tmp_path / "test.csv")
        df.to_csv(path, index=False)
        clean_message_board.post("user", "input", {"dataset": path, "question": "Test?"})
        agent = DataEngineerAgent()
        output = agent.execute(clean_message_board)
        assert output["data"]["quality_score"] >= 0


# ─── Statistician Tests ───────────────────────────────────────────────────────

class TestStatistician:
    def test_execute_requires_data_engineer(self, clean_message_board):
        agent = StatisticianAgent()
        output = agent.execute(clean_message_board)
        assert "error" in output["data"]

    def test_execute_with_board(self, populated_board):
        agent = StatisticianAgent()
        output = agent.execute(populated_board)
        assert output["type"] == "eda_report"
        assert output["data"]["quality_score"] >= 0

    def test_hypothesis_engine(self, sample_df):
        engine = HypothesisEngine()
        results = engine.run_all_tests(sample_df)
        assert isinstance(results, list)
        assert len(results) > 0
        for r in results:
            assert "test" in r or "error" in r

    def test_correlation_network(self, sample_df):
        cn = CorrelationNetwork(threshold=0.1)
        network = cn.build_network(sample_df)
        assert "nodes" in network
        assert "edges" in network
        assert network["total_nodes"] > 0


# ─── ML Engineer Tests ───────────────────────────────────────────────────────

class TestMLEngineer:
    def test_feature_engineer(self, sample_df):
        fe = FeatureEngineer()
        result = fe.engineer(sample_df, "churn", retry=False)
        assert isinstance(result, pd.DataFrame)
        assert "churn" in result.columns

    def test_feature_engineer_retry_adds_interactions(self, sample_df):
        fe = FeatureEngineer()
        r_normal = fe.engineer(sample_df, "churn", retry=False)
        r_retry  = fe.engineer(sample_df, "churn", retry=True)
        assert len(r_retry.columns) >= len(r_normal.columns)

    def test_automl_classification(self, sample_df):
        from sklearn.preprocessing import StandardScaler
        fe = FeatureEngineer()
        df_f = fe.engineer(sample_df, "churn")
        X = df_f.drop(columns=["churn"]).select_dtypes(include=[np.number])
        y = df_f["churn"].values
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)
        aml = AutoMLSelector()
        candidates = aml.get_candidates("classification")
        best, score, results = aml.select_best(candidates, X_s, y, "classification", cv=3)
        assert best is not None
        assert score >= 0

    def test_execute_full(self, populated_board):
        agent = MLEngineerAgent()
        output = agent.execute(populated_board)
        assert output["type"] == "models"
        assert "problem_type" in output["data"]


# ─── Strategist Tests ─────────────────────────────────────────────────────────

class TestStrategist:
    def _build_full_board(self, populated_board):
        """Add statistician and ML outputs."""
        eda_data = {
            "eda_summary": {"total_rows": 200, "total_columns": 5, "numeric_columns": ["age", "income"], "categorical_columns": ["segment"]},
            "significance_summary": {"total_tests": 5, "significant": 3, "non_significant": 2, "tests": []},
            "correlation_network": {"nodes": [], "edges": [], "total_nodes": 3, "total_edges": 1, "density": 0.2},
            "central_nodes": [],
            "power_analysis": {"overall": {"adequate": True, "power_estimate": 0.9, "power_target": 0.8, "required_sample_size": 50, "sample_size": 200}},
            "distributions": {},
            "plot_specs": {},
            "plot_data": {},
            "quality_score": 80.0
        }
        populated_board.post("statistician", "eda_report", eda_data)

        ml_data = {
            "problem_type": "classification",
            "target_column": "churn",
            "model_name": "RandomForestClassifier",
            "metrics": {"accuracy": 0.82, "precision": 0.80, "recall": 0.82, "f1": 0.81},
            "feature_importance": [{"feature": "income", "importance": 0.35, "method": "built_in"},
                                   {"feature": "age", "importance": 0.25, "method": "built_in"}],
            "cv_score": 0.80,
            "all_model_results": {},
            "comparison_report": {"winner": {"model": "RF", "cv_score": 0.80}},
            "quality_score": 82.0
        }
        populated_board.post("ml_engineer", "models", ml_data)
        return populated_board

    def test_execute_output_structure(self, populated_board):
        board = self._build_full_board(populated_board)
        agent = StrategistAgent()
        output = agent.execute(board)
        assert output["type"] == "insights"
        assert "insights" in output["data"]
        assert "recommendations" in output["data"]
        assert len(output["data"]["insights"]) > 0

    def test_roi_calculator(self):
        calc = ROICalculator()
        rec = {"impact": "High", "effort": "Low"}
        roi = calc.calculate(rec, {"accuracy": 0.85, "f1": 0.83}, "classification")
        assert roi > 0

    def test_scenario_simulator(self):
        sim = ScenarioSimulator()
        scenarios = sim.simulate({"accuracy": 0.8, "precision": 0.78, "recall": 0.82, "f1": 0.80}, "classification", [])
        assert len(scenarios) >= 2


# ─── LLM Client Tests ─────────────────────────────────────────────────────────

class TestLLMClient:
    def test_fallback_returns_json(self):
        client = LLMClient(provider="fallback")
        result = client.generate("Test prompt", response_format="json")
        assert isinstance(result, dict)
        assert "insights" in result or "recommendations" in result

    def test_fallback_returns_text(self):
        client = LLMClient(provider="fallback")
        result = client.generate("Test prompt", response_format="text")
        assert isinstance(result, str)

    def test_is_not_live_in_fallback(self):
        client = LLMClient(provider="fallback")
        assert client.is_live is False


# ─── End-to-End Integration Test ─────────────────────────────────────────────

class TestEndToEnd:
    def test_full_pipeline_passes_all_gates(self, tmp_path):
        mb = MessageBoard(state_file=str(tmp_path / "state.json"))
        orch = Orchestrator(mb)
        orch.run_pipeline("data/synthetic/churn_dataset.csv", "Who will churn?")

        # All 5 agents should have run
        for agent in ["data_engineer", "statistician", "ml_engineer", "strategist", "designer"]:
            assert agent in mb.state["agents"], f"{agent} did not complete"

        # Quality scores should be positive
        de_qs = mb.get("data_engineer", "cleaned_data")["quality_score"]
        assert de_qs >= 70, f"Data engineer quality too low: {de_qs}"

    def test_pipeline_produces_report(self, tmp_path):
        mb = MessageBoard(state_file=str(tmp_path / "state.json"))
        orch = Orchestrator(mb)
        orch.run_pipeline("data/synthetic/churn_dataset.csv", "Test question")

        designer = mb.get("designer", "pdf_report")
        assert designer is not None
        assert "report_content" in designer
        assert len(designer["report_content"]) > 100


# ─── Week 8 Tests ─────────────────────────────────────────────────────────────

class TestHumanInLoop:
    def test_auto_approve(self):
        from src.human_in_loop import HITLManager
        hitl = HITLManager(mode="auto")
        decision = hitl.request_review("ml_engineer", {"type":"models","data":{"quality_score":80}}, "summary")
        assert decision == "approved"

    def test_requires_review_true(self):
        from src.human_in_loop import HITLManager
        hitl = HITLManager(mode="auto", agents_requiring_review=["ml_engineer"])
        assert hitl.requires_review("ml_engineer") is True
        assert hitl.requires_review("designer") is False

    def test_review_history_recorded(self):
        from src.human_in_loop import HITLManager
        hitl = HITLManager(mode="auto", agents_requiring_review=["ml_engineer"])
        hitl.request_review("ml_engineer", {"data": {}}, "test")
        assert len(hitl.review_history) == 1
        assert hitl.review_history[0].status == "approved"

    def test_summary_builder(self):
        from src.human_in_loop import HITLManager
        hitl = HITLManager(mode="auto")
        output = {"data": {"problem_type": "classification", "model_name": "RF", "cv_score": 0.8, "metrics": {"accuracy": 0.82}}}
        summary = hitl.build_cli_summary("ml_engineer", output)
        assert isinstance(summary, str)
        assert len(summary) > 0


class TestMultiDataset:
    def test_single_path_returns_df(self, tmp_path):
        from src.multi_dataset import MultiDatasetMerger
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        p = str(tmp_path / "t.csv")
        df.to_csv(p, index=False)
        merger = MultiDatasetMerger()
        result, report = merger.merge([p])
        assert isinstance(result, pd.DataFrame)
        assert report["strategy"] == "single_dataset"

    def test_two_datasets_merge(self, tmp_path):
        from src.multi_dataset import MultiDatasetMerger
        df1 = pd.DataFrame({"customer_id": [1, 2, 3], "age": [25, 30, 35]})
        df2 = pd.DataFrame({"customer_id": [1, 2, 3], "spend": [100, 200, 300]})
        p1 = str(tmp_path / "df1.csv")
        p2 = str(tmp_path / "df2.csv")
        df1.to_csv(p1, index=False)
        df2.to_csv(p2, index=False)
        merger = MultiDatasetMerger()
        result, report = merger.merge([p1, p2])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3

    def test_join_key_detector(self):
        from src.multi_dataset import JoinKeyDetector
        df1 = pd.DataFrame({"id": [1, 2, 3], "a": [10, 20, 30]})
        df2 = pd.DataFrame({"id": [1, 2, 3], "b": [4, 5, 6]})
        detector = JoinKeyDetector()
        candidates = detector.detect(df1, df2)
        assert len(candidates) > 0
        assert candidates[0]["key"] == "id"
        assert candidates[0]["overlap_pct"] == 1.0


class TestCustomAgentBuilder:
    def test_create_example_yaml(self, tmp_path):
        from src.custom_agent_builder import CustomAgentBuilder
        builder = CustomAgentBuilder(config_dir=str(tmp_path))
        path = builder.create_example_yaml(str(tmp_path / "example.yaml"))
        assert os.path.exists(path)

    def test_validate_yaml_missing_keys(self, tmp_path):
        from src.custom_agent_builder import CustomAgentBuilder
        bad = {"name": "test"}  # missing required keys
        import yaml
        p = str(tmp_path / "bad.yaml")
        with open(p, "w") as f:
            yaml.dump(bad, f)
        valid, msg = CustomAgentBuilder.validate_yaml(p)
        assert valid is False
        assert "Missing" in msg

    def test_load_all_empty_dir(self, tmp_path):
        from src.custom_agent_builder import CustomAgentBuilder
        builder = CustomAgentBuilder(config_dir=str(tmp_path))
        agents = builder.load_all()
        assert agents == {}


class TestAgentReflection:
    def test_unknown_agent_returns_retry_flag(self):
        from src.agent_reflection import ReflectionEngine
        params = ReflectionEngine.reflect("unknown_agent", {}, 50.0, 1)
        assert params.get("retry") is True

    def test_ml_engineer_reflection(self):
        from src.agent_reflection import ReflectionEngine
        output = {"data": {"problem_type": "classification", "metrics": {"f1": 0.4}}}
        params = ReflectionEngine.reflect("ml_engineer", output, 40.0, 1)
        assert "retry" in params or "add_interactions" in params

    def test_reflection_log(self):
        from src.agent_reflection import ReflectionEngine
        log = ReflectionEngine.get_reflection_log()
        assert "data_engineer" in log
        assert "ml_engineer" in log


class TestBenchmarker:
    def test_monolithic_benchmark_runs(self):
        from src.benchmarker import SwarmBenchmarker
        b = SwarmBenchmarker(output_path="/tmp/bench_test.json")
        result = b.run_monolithic_benchmark("data/synthetic/churn_dataset.csv")
        assert result.mode == "monolithic"
        assert len(result.agent_results) > 0

    def test_compare_generates_verdict(self):
        from src.benchmarker import SwarmBenchmarker, PipelineBenchmark, AgentBenchmark
        swarm = PipelineBenchmark(); swarm.mode = "swarm"
        ab1 = AgentBenchmark("test"); ab1.elapsed_s = 5; ab1.quality_score = 90; ab1.success = True
        swarm.add_agent(ab1)

        mono = PipelineBenchmark(); mono.mode = "monolithic"
        ab2 = AgentBenchmark("mono"); ab2.elapsed_s = 1; ab2.quality_score = 60; ab2.success = True
        mono.add_agent(ab2)

        b = SwarmBenchmarker()
        comp = b.compare(swarm, mono)
        assert "verdict" in comp
        assert "delta" in comp
        assert "quality_gain" in comp["delta"]
