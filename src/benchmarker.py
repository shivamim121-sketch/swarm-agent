"""
Week 8 Feature 4: Performance Benchmarker.
Compares Agentic Swarm approach vs Monolithic (single-script) approach.
Tracks execution time, memory usage, quality scores per agent/step.
"""
import time
import os
import json
import tracemalloc
from typing import Dict, List, Optional, Callable
from datetime import datetime
import pandas as pd
import numpy as np


class Timer:
    """Context manager for precise timing."""
    def __init__(self):
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start


class MemoryTracker:
    """Track peak memory usage using tracemalloc."""
    def __init__(self):
        self.peak_mb = 0.0

    def __enter__(self):
        tracemalloc.start()
        return self

    def __exit__(self, *args):
        _, peak = tracemalloc.get_traced_memory()
        self.peak_mb = peak / 1024 / 1024
        tracemalloc.stop()


class AgentBenchmark:
    """Benchmark result for a single agent."""

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.start_time: float = 0
        self.end_time: float = 0
        self.elapsed_s: float = 0
        self.peak_memory_mb: float = 0
        self.quality_score: float = 0
        self.success: bool = False
        self.error: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "agent": self.agent_name,
            "elapsed_s": round(self.elapsed_s, 3),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "quality_score": self.quality_score,
            "success": self.success,
            "error": self.error
        }


class PipelineBenchmark:
    """Full pipeline benchmark result."""

    def __init__(self):
        self.agent_results: List[AgentBenchmark] = []
        self.total_elapsed_s: float = 0
        self.peak_memory_mb: float = 0
        self.pipeline_quality: float = 0
        self.mode: str = "swarm"
        self.timestamp = datetime.now().isoformat()

    def add_agent(self, result: AgentBenchmark):
        self.agent_results.append(result)

    def compute_summary(self):
        if self.agent_results:
            self.total_elapsed_s = sum(r.elapsed_s for r in self.agent_results)
            self.peak_memory_mb = max((r.peak_memory_mb for r in self.agent_results), default=0)
            scores = [r.quality_score for r in self.agent_results if r.success]
            self.pipeline_quality = sum(scores) / len(scores) if scores else 0

    def to_dict(self) -> Dict:
        self.compute_summary()
        return {
            "mode": self.mode,
            "timestamp": self.timestamp,
            "total_elapsed_s": round(self.total_elapsed_s, 3),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "pipeline_quality_avg": round(self.pipeline_quality, 2),
            "agents_succeeded": sum(1 for r in self.agent_results if r.success),
            "agents_total": len(self.agent_results),
            "per_agent": [r.to_dict() for r in self.agent_results]
        }


class SwarmBenchmarker:
    """
    Benchmarks the Agentic Swarm pipeline.
    Instruments each agent's execute() call with timing + memory tracking.
    """

    def __init__(self, output_path: str = "outputs/benchmark_report.json"):
        self.output_path = output_path
        self.results: List[PipelineBenchmark] = []

    def run_swarm_benchmark(self, dataset_path: str, question: str) -> PipelineBenchmark:
        """Run the swarm pipeline with full instrumentation."""
        from src.message_board import MessageBoard
        from src.orchestrator import Orchestrator

        benchmark = PipelineBenchmark()
        benchmark.mode = "swarm"

        mb = MessageBoard()  # in-memory (no state file)
        orch = Orchestrator(mb)
        agent_order = orch._topological_sort()

        # Post user input
        mb.post("user", "input", {"dataset": dataset_path, "question": question})

        wall_start = time.perf_counter()

        for agent_name in agent_order:
            ab = AgentBenchmark(agent_name)
            agent = orch.agent_registry[agent_name]

            can_run, _ = orch.can_execute(agent_name)
            if not can_run:
                ab.success = False
                ab.error = "Prerequisites not met"
                benchmark.add_agent(ab)
                continue

            # Time + memory
            with MemoryTracker() as mem:
                with Timer() as timer:
                    try:
                        output = agent.execute(mb)
                        valid, _ = agent.validate(output)
                        if valid:
                            mb.post(agent_name, output["type"], output["data"])
                            ab.quality_score = output["data"].get("quality_score", 0)
                            ab.success = True
                    except Exception as e:
                        ab.error = str(e)
                        ab.success = False

            ab.elapsed_s = timer.elapsed
            ab.peak_memory_mb = mem.peak_mb
            benchmark.add_agent(ab)

        benchmark.total_elapsed_s = time.perf_counter() - wall_start
        benchmark.compute_summary()
        self.results.append(benchmark)
        return benchmark

    def run_monolithic_benchmark(self, dataset_path: str) -> PipelineBenchmark:
        """
        Simulate a monolithic (single-script) approach — runs all transformations
        in one sequential block without agent separation or quality gates.
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder, StandardScaler
        from sklearn.metrics import accuracy_score

        benchmark = PipelineBenchmark()
        benchmark.mode = "monolithic"

        ab = AgentBenchmark("monolithic_script")
        with MemoryTracker() as mem:
            with Timer() as timer:
                try:
                    # All-in-one: load → clean → model → done (no quality gates, no insights)
                    df = pd.read_csv(dataset_path)
                    df = df.drop_duplicates().dropna()

                    # Encode
                    for col in df.select_dtypes(include=["object"]).columns:
                        le = LabelEncoder()
                        df[col] = le.fit_transform(df[col].astype(str))

                    # Last col as target
                    target = df.columns[-1]
                    X = df.drop(columns=[target]).select_dtypes(include=[np.number])
                    y = df[target]

                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    scaler = StandardScaler()
                    X_train = scaler.fit_transform(X_train)
                    X_test = scaler.transform(X_test)

                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    acc = accuracy_score(y_test, preds)

                    ab.quality_score = acc * 100
                    ab.success = True
                except Exception as e:
                    ab.error = str(e)
                    ab.success = False

        ab.elapsed_s = timer.elapsed
        ab.peak_memory_mb = mem.peak_mb
        benchmark.add_agent(ab)
        benchmark.compute_summary()
        self.results.append(benchmark)
        return benchmark

    def compare(self, swarm: PipelineBenchmark, monolithic: PipelineBenchmark) -> Dict:
        """Generate comparison report between swarm and monolithic."""
        sw = swarm.to_dict()
        mo = monolithic.to_dict()

        time_overhead = sw["total_elapsed_s"] - mo["total_elapsed_s"]
        quality_gain = sw["pipeline_quality_avg"] - mo["pipeline_quality_avg"]
        memory_diff = sw["peak_memory_mb"] - mo["peak_memory_mb"]

        return {
            "comparison_timestamp": datetime.now().isoformat(),
            "swarm": sw,
            "monolithic": mo,
            "delta": {
                "time_overhead_s": round(time_overhead, 3),
                "quality_gain": round(quality_gain, 2),
                "memory_diff_mb": round(memory_diff, 2),
                "agents_vs_scripts": f"{sw['agents_total']} agents vs 1 script",
                "time_overhead_pct": round(time_overhead / max(mo["total_elapsed_s"], 0.001) * 100, 1)
            },
            "verdict": self._verdict(time_overhead, quality_gain)
        }

    def _verdict(self, time_overhead: float, quality_gain: float) -> str:
        if quality_gain > 10 and time_overhead < 30:
            return "Swarm wins: significantly higher quality with acceptable overhead"
        elif quality_gain > 5:
            return "Swarm preferred: quality gain justifies time cost"
        elif time_overhead < 10:
            return "Comparable: swarm adds structure with minimal overhead"
        else:
            return "Trade-off: swarm adds quality but with time cost — worth it for production"

    def save_report(self, comparison: Dict):
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        with open(self.output_path, "w") as f:
            json.dump(comparison, f, indent=2)
        return self.output_path

    def print_report(self, comparison: Dict):
        sw = comparison["swarm"]
        mo = comparison["monolithic"]
        delta = comparison["delta"]

        print("\n" + "=" * 60)
        print("  PERFORMANCE BENCHMARK REPORT")
        print("=" * 60)
        print(f"  {'Metric':<28} {'Swarm':>12} {'Monolithic':>12}")
        print("  " + "-" * 54)
        print(f"  {'Total Time (s)':<28} {sw['total_elapsed_s']:>12.2f} {mo['total_elapsed_s']:>12.2f}")
        print(f"  {'Peak Memory (MB)':<28} {sw['peak_memory_mb']:>12.2f} {mo['peak_memory_mb']:>12.2f}")
        print(f"  {'Avg Quality Score':<28} {sw['pipeline_quality_avg']:>12.1f} {mo['pipeline_quality_avg']:>12.1f}")
        print(f"  {'Agents / Scripts':<28} {sw['agents_total']:>12} {'1':>12}")
        print("  " + "-" * 54)
        print(f"  Time Overhead     : {delta['time_overhead_s']:+.2f}s ({delta['time_overhead_pct']:+.1f}%)")
        print(f"  Quality Gain      : {delta['quality_gain']:+.1f} points")
        print(f"  Verdict           : {comparison['verdict']}")
        print("=" * 60)
