#!/usr/bin/env python3
"""
CLI Runner for Agentic BI Swarm — Week 8 (All Features).

Usage:
  python run.py --dataset data/synthetic/churn_dataset.csv
  python run.py --dataset data/synthetic/churn_dataset.csv --verbose
  python run.py --datasets data/d1.csv data/d2.csv          # multi-dataset
  python run.py --dataset ... --hitl ml_engineer strategist  # human review
  python run.py --benchmark                                   # swarm vs monolithic
  python run.py --list-custom-agents                          # show custom agents
"""
import sys, os, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.orchestrator import Orchestrator
from src.message_board import MessageBoard


def main():
    parser = argparse.ArgumentParser(
        description="Agentic BI Swarm — Week 8",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    # Core
    parser.add_argument("--dataset",    help="Path to single CSV dataset")
    parser.add_argument("--datasets",   nargs="+", help="Multiple CSV paths (multi-dataset mode)")
    parser.add_argument("--question",   default="What insights can we derive from this data?")
    parser.add_argument("--state-file", default="outputs/message_board_state.json")
    parser.add_argument("--output-dir", default="outputs/final_reports")
    parser.add_argument("--verbose",    action="store_true")

    # Week 8 flags
    parser.add_argument("--hitl",       nargs="*", metavar="AGENT",
                        help="Enable Human-in-the-Loop for specified agents (or all if no args)")
    parser.add_argument("--benchmark",  action="store_true",
                        help="Run swarm vs monolithic benchmark")
    parser.add_argument("--list-custom-agents", action="store_true",
                        help="List custom agents from config/custom_agents/")
    parser.add_argument("--validate-custom-agent", metavar="YAML",
                        help="Validate a custom agent YAML file")

    args = parser.parse_args()

    # ── Special modes ──────────────────────────────────────────────────────
    if args.list_custom_agents:
        _list_custom_agents()
        return

    if args.validate_custom_agent:
        _validate_custom_agent(args.validate_custom_agent)
        return

    if args.benchmark:
        dataset = args.dataset or "data/synthetic/churn_dataset.csv"
        _run_benchmark(dataset)
        return

    # ── Determine dataset path ─────────────────────────────────────────────
    if args.datasets:
        dataset_path = _handle_multi_dataset(args.datasets)
    elif args.dataset:
        dataset_path = args.dataset
    else:
        dataset_path = "data/synthetic/churn_dataset.csv"
        print("ℹ  No dataset specified — using demo: data/synthetic/churn_dataset.csv")

    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found: {dataset_path}")
        sys.exit(1)

    # ── Setup HITL ──────────────────────────────────────────────────────────
    from src.human_in_loop import HITLManager
    if args.hitl is not None:
        agents_to_review = args.hitl if args.hitl else ["ml_engineer", "strategist"]
        hitl = HITLManager(mode="cli", agents_requiring_review=agents_to_review)
        print(f"🤝 HITL enabled for: {agents_to_review}")
    else:
        hitl = HITLManager(mode="auto")

    # ── Banner ──────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  🐝 AGENTIC BI SWARM — Week 8")
    print("=" * 60)
    print(f"  Dataset  : {dataset_path}")
    print(f"  Question : {args.question}")
    print(f"  HITL     : {hitl.mode} {hitl.agents_requiring_review or ''}")
    print("=" * 60)

    for d in [args.output_dir, "outputs/artifacts", "outputs/models"]:
        os.makedirs(d, exist_ok=True)

    # ── Run pipeline ────────────────────────────────────────────────────────
    t0 = time.time()
    mb = MessageBoard(state_file=args.state_file)
    orchestrator = Orchestrator(mb, hitl_manager=hitl)

    try:
        result = orchestrator.run_pipeline(dataset_path, args.question)
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    elapsed = time.time() - t0

    # ── Summary ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PIPELINE SUMMARY")
    print("=" * 60)
    agent_names = [a for a in result["agents"].keys() if a != "user"]
    total = len(orchestrator.dependency_graph)
    print(f"  Agents Completed : {len(agent_names)}/{total}")
    for a in agent_names:
        d = mb.get(a)
        qs = d.get("quality_score", "N/A") if isinstance(d, dict) else "N/A"
        print(f"    ✓ {a:20s}  Quality: {qs}")
    print(f"  Pipeline Time    : {elapsed:.1f}s")
    print(f"  Log Entries      : {len(result['logs'])}")

    # Save report
    ds = mb.get("designer", "pdf_report")
    if ds and "report_content" in ds:
        rp = os.path.join(args.output_dir, "executive_report.txt")
        with open(rp, "w") as f:
            f.write(ds["report_content"])
        print(f"\n  📄 Report → {rp}")

    # HITL summary
    if hitl.review_history:
        review_sum = hitl.get_review_summary()
        print(f"\n  🤝 HITL Reviews: {review_sum['total_reviews']} total | "
              f"{review_sum['approved']} approved | {review_sum['rejected']} rejected")

    if args.verbose:
        _print_verbose(mb)

    print("\n  ✅ Done! Launch: streamlit run app/streamlit_app.py")


# ── Helper functions ──────────────────────────────────────────────────────────

def _handle_multi_dataset(paths: list) -> str:
    """Merge multiple CSVs and return path to merged file."""
    from src.multi_dataset import MultiDatasetMerger, save_merged_dataset

    print(f"📂 Multi-dataset mode: merging {len(paths)} files...")
    merger = MultiDatasetMerger()
    merged_df, report = merger.merge(paths)
    output_path = save_merged_dataset(merged_df)

    print(f"  ✓ Merged shape: {merged_df.shape}")
    print(f"  ✓ Joins performed: {len(report.get('joins', []))}")
    for j in report.get("joins", []):
        print(f"    → {j['datasets']} on key={j['join_key']} type={j['join_type']}")
    print(f"  ✓ Saved to: {output_path}")
    return output_path


def _run_benchmark(dataset_path: str):
    """Run swarm vs monolithic performance benchmark."""
    from src.benchmarker import SwarmBenchmarker

    print("=" * 60)
    print("  🏎  PERFORMANCE BENCHMARK")
    print("=" * 60)
    print(f"  Dataset: {dataset_path}")

    benchmarker = SwarmBenchmarker()

    print("\n  Running monolithic pipeline...")
    mono = benchmarker.run_monolithic_benchmark(dataset_path)

    print("  Running swarm pipeline...")
    swarm = benchmarker.run_swarm_benchmark(dataset_path, "Benchmark run")

    comparison = benchmarker.compare(swarm, mono)
    benchmarker.print_report(comparison)
    path = benchmarker.save_report(comparison)
    print(f"\n  📄 Benchmark report → {path}")


def _list_custom_agents():
    """List all custom agents defined in config/custom_agents/."""
    from src.custom_agent_builder import CustomAgentBuilder
    builder = CustomAgentBuilder()
    agents = builder.load_all()
    print(f"\n🔧 Custom Agents ({len(agents)} found in config/custom_agents/):")
    if agents:
        for name, agent in agents.items():
            print(f"  • {name} — {agent.description}")
    else:
        print("  No custom agents found.")
        print("  Create one at: config/custom_agents/my_agent.yaml")
        print("  See example:   config/custom_agents/example_sentiment_agent.yaml")


def _validate_custom_agent(yaml_path: str):
    """Validate a custom agent YAML file."""
    from src.custom_agent_builder import CustomAgentBuilder
    valid, msg = CustomAgentBuilder.validate_yaml(yaml_path)
    if valid:
        print(f"✅ Valid: {yaml_path}")
    else:
        print(f"❌ Invalid: {yaml_path}\n   {msg}")


def _print_verbose(mb):
    sep = "─" * 50
    de = mb.get("data_engineer", "cleaned_data")
    if de:
        print(f"\n{sep}\nDATA ENGINEER\n{sep}")
        print(f"  Quality: {de.get('quality_score',0):.1f}/100 | Rows: {de.get('row_count',0):,} | Cols: {de.get('column_count',0)}")
        print(f"  Outliers: {de.get('outlier_summary',{}).get('_total',{}).get('total_outliers',0)}")

    st = mb.get("statistician", "eda_report")
    if st:
        ss = st.get("significance_summary", {})
        cn = st.get("correlation_network", {})
        print(f"\n{sep}\nSTATISTICIAN\n{sep}")
        print(f"  Quality: {st.get('quality_score',0):.1f}/100")
        print(f"  Tests: {ss.get('total_tests',0)} ({ss.get('significant',0)} significant)")
        print(f"  Network: {cn.get('total_nodes',0)} nodes, {cn.get('total_edges',0)} edges")

    ml = mb.get("ml_engineer", "models")
    if ml:
        print(f"\n{sep}\nML ENGINEER\n{sep}")
        print(f"  Quality: {ml.get('quality_score',0):.1f}/100 | Model: {ml.get('model_name','N/A')} | CV: {ml.get('cv_score',0):.4f}")
        for k, v in ml.get("metrics", {}).items():
            print(f"  {k.upper():12s}: {v:.4f}")
        fi = ml.get("feature_importance", [])
        if fi:
            print("  Top 5 features:")
            for f in fi[:5]:
                print(f"    {f['feature']:25s} {f['importance']:.4f}")

    stg = mb.get("strategist", "insights")
    if stg:
        lo = stg.get("llm_output", {})
        print(f"\n{sep}\nSTRATEGIST\n{sep}")
        print(f"  Quality: {stg.get('quality_score',0):.1f}/100 | LLM: {lo.get('provider','fallback')}")
        print(f"  Insights: {len(stg.get('insights',[]))} | Recs: {len(stg.get('recommendations',[]))} | Scenarios: {len(stg.get('scenarios',[]))}")
        for bt_k, bt_v in lo.get("business_translation", {}).items():
            print(f"  • {bt_v}")

    ds = mb.get("designer", "pdf_report")
    if ds:
        print(f"\n{sep}\nDESIGNER\n{sep}")
        print(f"  Quality: {ds.get('quality_score',0):.1f}/100 | Report: {len(ds.get('report_content',''))} chars")


if __name__ == "__main__":
    main()
