"""
Streamlit Dashboard — Agentic BI Swarm (Week 7 Production).
Run with: streamlit run app/streamlit_app.py
"""
import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np

from src.orchestrator import Orchestrator
from src.message_board import MessageBoard

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic BI Swarm",
    page_icon="🐝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header  { font-size:2.4rem; font-weight:800; color:#1f77b4; }
    .sub-header   { font-size:1.1rem; color:#888; margin-bottom:1rem; }
    .agent-card   { background:#1e2130; border-radius:8px; padding:12px; margin:4px 0; }
    .kpi-label    { font-size:0.75rem; color:#aaa; text-transform:uppercase; }
    .kpi-value    { font-size:1.8rem; font-weight:700; color:#1f77b4; }
    .insight-card { background:#1e2130; border-left:4px solid #1f77b4;
                    padding:10px 14px; margin:6px 0; border-radius:4px; }
    .rec-card     { background:#1e2130; border-left:4px solid #2ca02c;
                    padding:10px 14px; margin:6px 0; border-radius:4px; }
    .stTabs [data-baseweb="tab"] { font-size:0.9rem; }
</style>
""", unsafe_allow_html=True)

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🐝 Agentic BI Swarm</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Fractal-Style Automated Analytics Consulting</p>', unsafe_allow_html=True)

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Project Control")

    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

    # Show preview of synthetic dataset option
    use_demo = st.checkbox("Use demo dataset (churn)", value=(uploaded_file is None))

    business_question = st.text_area(
        "Business Question",
        value="Which customers are at risk of churning and what is the revenue impact?",
        height=80
    )

    run_btn = st.button("🚀 Run Analysis Swarm", type="primary", use_container_width=True)
    reset_btn = st.button("🔄 Reset Pipeline", use_container_width=True)

    st.divider()
    st.header("📊 Agent Status")
    agent_status_placeholder = st.empty()

    # Show current agent statuses
    def render_agent_status(mb=None):
        agents = ["data_engineer", "statistician", "ml_engineer", "strategist", "designer"]
        icons = ["🔧", "📈", "🤖", "💡", "📋"]
        with agent_status_placeholder.container():
            for icon, ag in zip(icons, agents):
                if mb and mb.get(ag):
                    st.success(f"{icon} {ag.replace('_',' ').title()}")
                else:
                    st.info(f"{icon} {ag.replace('_',' ').title()}")

    render_agent_status()

# ─── Reset ─────────────────────────────────────────────────────────────────────
if reset_btn:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

# ─── Run Pipeline ──────────────────────────────────────────────────────────────
if run_btn:
    if uploaded_file is None and not use_demo:
        st.sidebar.error("Upload a CSV or check 'Use demo dataset'")
    else:
        os.makedirs("data/raw", exist_ok=True)
        os.makedirs("outputs/artifacts", exist_ok=True)
        os.makedirs("outputs/models", exist_ok=True)

        if uploaded_file:
            file_path = f"data/raw/{uploaded_file.name}"
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        else:
            file_path = "data/synthetic/churn_dataset.csv"

        progress = st.progress(0, "Starting pipeline...")
        status_text = st.empty()

        mb = MessageBoard(state_file="outputs/message_board_state.json")
        orchestrator = Orchestrator(mb)

        agents_order = ["data_engineer", "statistician", "ml_engineer", "strategist", "designer"]

        try:
            # Stream agent completion
            import threading

            result_container = {}

            def run_pipeline():
                result_container["state"] = orchestrator.run_pipeline(file_path, business_question)
                result_container["mb"] = mb

            t = threading.Thread(target=run_pipeline)
            t.start()

            step = 0
            while t.is_alive():
                completed = [a for a in agents_order if a in mb.state.get("agents", {})]
                pct = int(len(completed) / len(agents_order) * 95)
                if completed:
                    status_text.text(f"✓ {completed[-1].replace('_',' ').title()} complete...")
                progress.progress(min(pct, 95), f"Running agents ({len(completed)}/{len(agents_order)})...")
                render_agent_status(mb)
                time.sleep(0.3)

            t.join()
            progress.progress(100, "Pipeline complete!")
            status_text.text("✅ All agents finished!")

            st.session_state["mb"] = result_container.get("mb", mb)
            st.session_state["pipeline_complete"] = True

        except Exception as e:
            st.error(f"Pipeline error: {e}")
            import traceback
            st.code(traceback.format_exc())

# ─── Main Dashboard ────────────────────────────────────────────────────────────
if st.session_state.get("pipeline_complete"):
    mb: MessageBoard = st.session_state["mb"]
    render_agent_status(mb)

    # Top KPI bar
    de  = mb.get("data_engineer", "cleaned_data") or {}
    eda = mb.get("statistician", "eda_report")    or {}
    ml  = mb.get("ml_engineer",  "models")         or {}
    stg = mb.get("strategist",   "insights")       or {}
    ds  = mb.get("designer",     "pdf_report")     or {}

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Data Quality",  f"{de.get('quality_score', 0):.0f}/100")
    k2.metric("Records",       f"{de.get('row_count', 0):,}")

    metrics = ml.get("metrics", {})
    if ml.get("problem_type") == "classification":
        k3.metric("Model Accuracy", f"{metrics.get('accuracy', 0):.1%}")
        k4.metric("F1 Score",       f"{metrics.get('f1', 0):.3f}")
    else:
        k3.metric("R² Score", f"{metrics.get('r2', 0):.3f}")
        k4.metric("RMSE",     f"{metrics.get('rmse', 0):.2f}")
    k5.metric("Recommendations", len(stg.get("recommendations", [])))

    st.divider()

    # ─── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🔧 Data Engineering",
        "📈 EDA & Statistics",
        "🤖 ML Models",
        "💡 Strategy",
        "📋 Executive Report",
        "📜 Pipeline Logs"
    ])

    # ── Tab 1: Data Engineering ────────────────────────────────────────────────
    with tab1:
        st.header("Data Engineering Output")
        if de:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Quality Score",  f"{de.get('quality_score', 0):.1f}/100")
            c2.metric("Rows",           f"{de.get('row_count', 0):,}")
            c3.metric("Columns",        de.get("column_count", 0))
            c4.metric("Rows Dropped",   de.get("rows_dropped", 0))
            c5.metric("Memory (MB)",    f"{de.get('memory_mb', 0):.2f}")

            if "dataframe" in de:
                st.subheader("Cleaned Data Preview (first 10 rows)")
                st.dataframe(de["dataframe"].head(10), use_container_width=True)

            col_l, col_r = st.columns(2)

            with col_l:
                if "missing_analysis" in de:
                    with st.expander("🔍 Missing Value Analysis"):
                        rows = [{"Column": k, **v} for k, v in de["missing_analysis"].items()]
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)

                if "outlier_summary" in de:
                    with st.expander("⚠️ Outlier Summary"):
                        summary = de["outlier_summary"]
                        tot = summary.get("_total", {})
                        st.metric("Total Outliers", tot.get("total_outliers", 0))
                        details = {k: v for k, v in summary.items() if not k.startswith("_")}
                        if details:
                            st.dataframe(pd.DataFrame([{"Column": k, **v} for k, v in details.items()]), use_container_width=True)

            with col_r:
                if "schema_documentation" in de:
                    with st.expander("📋 Schema Documentation"):
                        st.markdown(de["schema_documentation"])

                if "data_profile" in de:
                    with st.expander("📊 Data Profile"):
                        profile = de["data_profile"]
                        cp = profile.get("column_profiles", {})
                        if cp:
                            st.dataframe(
                                pd.DataFrame([{"Column": k, **v} for k, v in cp.items()]),
                                use_container_width=True
                            )

            if "ddl" in de:
                with st.expander("🗄️ Generated SQL DDL"):
                    st.code(de["ddl"], language="sql")

            if "transformations" in de and de["transformations"]:
                with st.expander("🔗 Data Lineage Trail"):
                    st.dataframe(pd.DataFrame(de["transformations"]), use_container_width=True)
        else:
            st.info("Data Engineer output not available.")

    # ── Tab 2: EDA & Statistics ────────────────────────────────────────────────
    with tab2:
        st.header("Statistical Analysis")
        if eda:
            c1, c2 = st.columns(2)
            c1.metric("EDA Quality",   f"{eda.get('quality_score', 0):.0f}/100")
            summary = eda.get("eda_summary", {})
            c2.metric("Total Records", f"{summary.get('total_rows', 0):,}")

            col_l, col_r = st.columns(2)

            with col_l:
                if "significance_summary" in eda:
                    with st.expander("📊 Hypothesis Tests", expanded=True):
                        ss = eda["significance_summary"]
                        cc1, cc2, cc3 = st.columns(3)
                        cc1.metric("Total Tests",   ss.get("total_tests", 0))
                        cc2.metric("Significant",   ss.get("significant", 0))
                        cc3.metric("Non-Significant", ss.get("non_significant", 0))
                        tests = ss.get("tests", [])
                        if tests:
                            st.dataframe(pd.DataFrame(tests), use_container_width=True)

                if "power_analysis" in eda:
                    with st.expander("⚡ Power Analysis"):
                        pa = eda["power_analysis"].get("overall", {})
                        c1p, c2p, c3p = st.columns(3)
                        c1p.metric("Power Estimate", f"{pa.get('power_estimate', 0):.3f}")
                        c2p.metric("Required N",     pa.get("required_sample_size", 0))
                        c3p.metric("Actual N",       pa.get("sample_size", 0))
                        st.success("Sample size adequate ✓") if pa.get("adequate") else st.warning("Sample size may be insufficient")

            with col_r:
                if "correlation_network" in eda:
                    with st.expander("🔗 Correlation Network", expanded=True):
                        cn = eda["correlation_network"]
                        if "error" not in cn:
                            cc1, cc2, cc3 = st.columns(3)
                            cc1.metric("Nodes",   cn.get("total_nodes", 0))
                            cc2.metric("Edges",   cn.get("total_edges", 0))
                            cc3.metric("Density", f"{cn.get('density', 0):.3f}")
                            if eda.get("central_nodes"):
                                st.write("Most connected variables:")
                                st.dataframe(pd.DataFrame(eda["central_nodes"]), use_container_width=True)
                            if cn.get("edges"):
                                st.write("Significant correlations:")
                                edge_df = pd.DataFrame(cn["edges"])[["source", "target", "correlation", "strength"]]
                                st.dataframe(edge_df, use_container_width=True)
                        else:
                            st.info(cn["error"])

            if "distributions" in eda:
                with st.expander("📈 Distribution Analysis"):
                    dist_df = pd.DataFrame([{"Column": k, **v} for k, v in eda["distributions"].items()])
                    st.dataframe(dist_df, use_container_width=True)

            if "eda_summary" in eda and "numeric_stats" in eda["eda_summary"]:
                with st.expander("📋 Descriptive Statistics"):
                    ns = eda["eda_summary"]["numeric_stats"]
                    stats_df = pd.DataFrame(ns)
                    st.dataframe(stats_df, use_container_width=True)
        else:
            st.info("Statistician output not available.")

    # ── Tab 3: ML Models ──────────────────────────────────────────────────────
    with tab3:
        st.header("Machine Learning")
        if ml and not ml.get("error"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Model",        ml.get("model_name", "N/A"))
            c2.metric("Problem Type", ml.get("problem_type", "N/A").title())
            c3.metric("Target",       ml.get("target_column", "N/A"))
            c4.metric("CV Score",     f"{ml.get('cv_score', 0):.4f}")

            st.subheader("Model Performance")
            mcc = st.columns(len(metrics))
            for col, (k, v) in zip(mcc, metrics.items()):
                col.metric(k.upper(), f"{v:.4f}")

            col_l, col_r = st.columns(2)

            with col_l:
                fi = ml.get("feature_importance", [])
                if fi:
                    st.subheader("Feature Importance")
                    fi_df = pd.DataFrame(fi[:15])
                    # Simple bar chart using streamlit
                    chart_data = fi_df.set_index("feature")["importance"].head(10)
                    st.bar_chart(chart_data)

            with col_r:
                cr = ml.get("comparison_report", {})
                if cr:
                    st.subheader("Model Comparison")
                    winner = cr.get("winner", {})
                    if winner:
                        st.success(f"🏆 Winner: **{winner.get('model')}** (CV={winner.get('cv_score', 0):.4f})")
                    cv_res = cr.get("cv_results", {})
                    if cv_res:
                        valid = {k: v for k, v in cv_res.items() if "mean_score" in v}
                        if valid:
                            cv_df = pd.DataFrame([{"Model": k, "CV Score": v["mean_score"], "Std": v["std_score"]} for k, v in valid.items()])
                            st.dataframe(cv_df.sort_values("CV Score", ascending=False), use_container_width=True)

            if fi:
                with st.expander("📋 Full Feature Importance Table"):
                    st.dataframe(pd.DataFrame(fi), use_container_width=True)

            info_cols = st.columns(2)
            info_cols[0].info(f"Train samples: {ml.get('train_size', 0):,}")
            info_cols[1].info(f"Test  samples: {ml.get('test_size', 0):,}")

        elif ml and ml.get("error"):
            st.error(f"ML Engineer error: {ml['error']}")
        else:
            st.info("ML Engineer output not available.")

    # ── Tab 4: Strategy & Insights ────────────────────────────────────────────
    with tab4:
        st.header("Strategic Insights")
        if stg and not stg.get("error"):
            lo = stg.get("llm_output", {})
            provider = lo.get("provider", "fallback")
            st.caption(f"LLM Provider: {provider} {'🟢' if provider != 'fallback' else '🟡 (structured fallback)'}")

            col_l, col_r = st.columns([3, 2])

            with col_l:
                st.subheader("🔍 Key Insights")
                for i, ins in enumerate(stg.get("insights", []), 1):
                    conf = ins.get("confidence", "medium")
                    badge = "🟢" if conf == "high" else "🟡" if conf == "medium" else "🔴"
                    st.markdown(f"""
<div class="insight-card">
  {badge} <strong>{i}. {ins.get('title','')}</strong><br>
  {ins.get('description','')}<br>
  <small>Evidence: {ins.get('evidence','N/A')}</small>
</div>""", unsafe_allow_html=True)

                st.subheader("🎯 Recommendations")
                for i, rec in enumerate(stg.get("recommendations", []), 1):
                    with st.expander(f"{i}. {rec.get('title','')} — ROI: {rec.get('expected_roi', 0):.0f}%"):
                        st.write(rec.get("description", ""))
                        rc1, rc2, rc3 = st.columns(3)
                        rc1.metric("Impact",   rec.get("impact", "N/A"))
                        rc2.metric("Effort",   rec.get("effort", "N/A"))
                        rc3.metric("Timeline", rec.get("timeline", "N/A"))
                        st.write(f"**How:** {rec.get('how','N/A')}")
                        kpis = rec.get("kpis", [])
                        if kpis:
                            st.write(f"**KPIs:** {', '.join(kpis)}")

            with col_r:
                if "priority_quadrant" in stg:
                    st.subheader("📊 Priority Matrix")
                    pq = stg["priority_quadrant"]
                    for qname, items in pq.items():
                        if items and "_" not in qname[:3]:
                            continue
                        if items and qname in ("quick_wins", "strategic_investments", "fill_ins"):
                            label = qname.replace("_", " ").title()
                            color = "🟢" if "win" in qname else "🔵" if "strategic" in qname else "⚪"
                            st.write(f"{color} **{label}:**")
                            for item in items:
                                st.write(f"  • {item}")

                if "scenarios" in stg:
                    st.subheader("🔮 What-If Scenarios")
                    for sc in stg["scenarios"][:3]:
                        with st.expander(sc.get("scenario", "Scenario")):
                            st.write(f"**Current:** {sc.get('current_state','')}")
                            st.write(f"**Projected:** {sc.get('projected_impact','')}")
                            st.write(f"**Revenue Impact:** {sc.get('revenue_impact','')}")
                            st.write(f"**Effort:** {sc.get('effort', 'N/A')}")

                if "risk_matrix" in stg and stg["risk_matrix"]:
                    st.subheader("⚠️ Risk Matrix")
                    for risk in stg["risk_matrix"][:3]:
                        level = risk.get("risk_level", "Medium")
                        color = "🔴" if level == "High" else "🟡" if level == "Medium" else "🟢"
                        st.write(f"{color} **{risk.get('recommendation','')}** — {level} Risk")
                        st.caption(f"Risk-Adj ROI: {risk.get('risk_adjusted_roi', 0):.0f}% | {risk.get('mitigation','')}")

                if lo.get("business_translation"):
                    st.subheader("💬 Business Language")
                    for k, v in lo["business_translation"].items():
                        st.write(f"• **{k.replace('_',' ').title()}:** {v}")

        elif stg and stg.get("error"):
            st.error(f"Strategist error: {stg['error']}")
        else:
            st.info("Strategist output not available.")

    # ── Tab 5: Executive Report ───────────────────────────────────────────────
    with tab5:
        st.header("Executive Report")
        if ds:
            rc = ds.get("report_content", "")
            if rc:
                st.text_area("Full Report", rc, height=600)
                st.download_button(
                    "📥 Download Report (.txt)",
                    rc,
                    file_name="executive_report.txt",
                    mime="text/plain"
                )

            art = ds.get("artifact_summary", {})
            if art:
                with st.expander("📦 Artifact Summary"):
                    st.metric("Agents Completed", f"{art.get('agents_completed', 0)}/{art.get('total_agents', 5)}")
                    for a in art.get("artifacts", []):
                        qs = a.get("quality_score", 0)
                        st.write(f"**{a['agent'].replace('_',' ').title()}** — Quality: {qs:.1f} — {', '.join(a.get('outputs', []))}")

            charts = ds.get("charts", {})
            if charts:
                with st.expander("📊 Chart Specifications (JSON)"):
                    import json
                    safe = {}
                    for name, spec in charts.items():
                        try:
                            json.dumps(spec)
                            safe[name] = spec
                        except Exception:
                            safe[name] = {"error": "Non-serializable chart spec"}
                    st.json(safe)
        else:
            st.info("Designer output not available.")

    # ── Tab 6: Pipeline Logs ──────────────────────────────────────────────────
    with tab6:
        st.header("Pipeline Execution Logs")
        logs = mb.get_logs()
        if logs:
            status = mb.get_status()
            st.metric("Pipeline Version", status.get("version", 0))
            st.metric("Total Log Entries", len(logs))

            log_text = "\n".join(f"[{l['timestamp']}] {l['message']}" for l in logs)
            st.text_area("Logs", log_text, height=400)
            st.download_button("📥 Download Logs", log_text, file_name="pipeline_logs.txt", mime="text/plain")
        else:
            st.info("No logs available.")

else:
    # ── Landing Page ──────────────────────────────────────────────────────────
    st.info("👈 Upload a CSV (or use the demo dataset) and click **🚀 Run Analysis Swarm** to start!")

    st.subheader("How It Works")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown("### 🔧 Data Engineer\nCleans data, detects schema, calculates quality score, generates SQL DDL")
    with c2:
        st.markdown("### 📈 Statistician\nRunning EDA, hypothesis tests, correlation network, power analysis")
    with c3:
        st.markdown("### 🤖 ML Engineer\nAutoML: 5 models, picks best by F1/R², feature importance, saves model")
    with c4:
        st.markdown("### 💡 Strategist\nBusiness insights, ROI calc, what-if scenarios, risk matrix")
    with c5:
        st.markdown("### 📋 Designer\nExecutive report, dashboard spec, artifact export")

    st.divider()
    st.caption("Built for Fractal Analytics | Agentic BI Swarm v2.0 | June 2026")
