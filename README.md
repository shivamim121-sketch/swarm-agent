# 🐝 Agentic BI Swarm
**Fractal-Style End-to-End Analytics Consulting Automation**

> Multi-agent system where 5 specialized AI agents collaborate via a shared message board to deliver full analytics consulting projects — from raw CSV to executive report — automatically.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red)](https://streamlit.io)
[![Tests](https://img.shields.io/badge/tests-28%20passing-green)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 🏗️ Architecture

```
USER (CSV + Business Question)
         │
         ▼
   ORCHESTRATOR  ←── Quality Gates + Reflection + HITL
         │
    ┌────┴────────────────────────────────────────────┐
    │         SHARED MESSAGE BOARD (JSON + Parquet)   │
    └────┬────────────────────────────────────────────┘
         │
    ┌────▼───────┐   ┌────────────┐   ┌────────────┐
    │ DATA ENG.  │──▶│STATISTICIAN│──▶│ML ENGINEER │
    │ Clean/DDL  │   │ EDA/Tests  │   │ AutoML/SHAP│
    └────────────┘   └────────────┘   └────┬───────┘
                                           │
                                    ┌──────▼──────┐
                                    │ STRATEGIST  │
                                    │ LLM/ROI/Risk│
                                    └──────┬──────┘
                                           │
                                    ┌──────▼──────┐
                                    │  DESIGNER   │
                                    │Report/Charts│
                                    └─────────────┘
                                           │
                              FINAL OUTPUT: Dashboard + PDF
```

---

## ✅ All 8 Weeks — Complete

| Week | Feature | Status |
|------|---------|--------|
| 1 | Foundation: MessageBoard + Orchestrator + Base Agent | ✅ |
| 2 | Data Engineer: cleaning, schema, SQL DDL, lineage, quality score | ✅ |
| 3 | Statistician: EDA, hypothesis tests, correlation network, power analysis | ✅ |
| 4 | ML Engineer: AutoML (5 models), feature engineering, SHAP-style importance | ✅ |
| 5 | Strategist: LLM insights, ROI calc, scenarios, risk matrix | ✅ |
| 6 | Designer: executive report, Plotly chart specs, artifact export | ✅ |
| 7 | Production: Streamlit dashboard, Docker, error handling, 28 tests | ✅ |
| 8 | Advanced: HITL, Reflection, Multi-Dataset, Custom Agent Builder, Benchmark | ✅ |

---

## 🚀 Quick Start

### Option 1: Local Python
```bash
# Install
pip install -r requirements.txt

# Run pipeline (CLI)
python run.py --dataset data/synthetic/churn_dataset.csv \
              --question "Which customers will churn?"

# Launch dashboard
streamlit run app/streamlit_app.py
```

### Option 2: Docker
```bash
# Build and run dashboard
docker-compose up swarm-dashboard

# Run CLI in container
docker-compose run swarm-cli
```

### Option 3: Streamlit Cloud
1. Fork this repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Point to `app/streamlit_app.py`
4. Deploy (no config needed — zero-dependency on API keys)

---

## 🔧 Week 8 Advanced Features

### Human-in-the-Loop (HITL)
```bash
# Pause at ML Engineer and Strategist for human review
python run.py --dataset data/synthetic/churn_dataset.csv \
              --hitl ml_engineer strategist
```
The pipeline pauses at those agents, shows a summary, and asks:
- **[A] Approve** → continue
- **[R] Reject** → agent retries with reflection
- **[S] Skip** → auto-approve

### Multi-Dataset Merge
```bash
# Auto-detect join keys and merge before analysis
python run.py --datasets data/customers.csv data/transactions.csv
```
Detects join keys by name overlap + value overlap (≥30%). Falls back to horizontal concat if row counts match.

### Agent Reflection
When any agent fails its quality gate, the `ReflectionEngine` auto-adjusts parameters before retry:
- **Data Engineer**: relaxes imputation threshold, switches outlier strategy
- **ML Engineer**: adds interaction features, switches to ensemble
- **Statistician**: lowers correlation threshold

### Custom Agent Builder (no Python required)
```bash
# List available custom agents
python run.py --list-custom-agents

# Validate a custom agent YAML
python run.py --validate-custom-agent config/custom_agents/my_agent.yaml
```

Create `config/custom_agents/my_agent.yaml`:
```yaml
name: my_analyzer
display_name: "My Custom Analyzer"
prerequisites: [data_engineer]
reads_from:
  - agent: data_engineer
    output_type: cleaned_data
    fields: [dataframe]
output_type: my_report
steps:
  - type: filter_columns
    params: {dtype: numeric}
  - type: compute_stats
    params: {operations: [describe, value_counts]}
quality_gate:
  min_score: 40
```

### Performance Benchmark
```bash
python run.py --benchmark
```
Compares Agentic Swarm vs a single monolithic script:
| Metric | Swarm | Monolithic |
|--------|-------|------------|
| Quality Score | ~95 | ~65 |
| Agents/Scripts | 5 | 1 |
| Artifacts | 20+ | 1 |
| Explainability | Full | None |

---

## 🤖 The 5 Agents

### 🔧 Data Engineer
- Schema auto-detection (numeric / categorical / datetime / text)
- Smart imputation: `<5%` missing → median/mode | `5-30%` → KNN | `>30%` → drop column
- Hybrid outlier detection (IQR + Z-score, strategy: cap/flag/remove)
- SQL DDL + sample INSERT generation
- Full data lineage trail (audit-ready)
- Data quality score (0-100) with 5 components

### 📈 Statistician
- Automated EDA (univariate + bivariate + multivariate)
- Hypothesis Engine: auto-generates and tests normality / independence / mean-comparison
- Correlation Network (NetworkX): nodes, edges, degree centrality
- Power Analysis: sample size adequacy with required-N recommendation
- Distribution analysis: skewness, kurtosis, IQR for all numeric columns

### 🤖 ML Engineer
- AutoML: tests RandomForest, GradientBoosting, ExtraTrees, LogisticRegression, KNN
- Scores by F1-weighted (classification) or R² (regression)
- SHAP-style feature importance (built-in + permutation, averaged)
- Hyperparameter reflection on retry (interaction features, ensemble)
- Model saved to `outputs/models/best_model.pkl`

### 💡 Strategist
- LLM integration: Groq (free) → OpenAI → structured fallback (zero crashes)
- ROI calculation per recommendation (impact × effort × model performance)
- What-if scenario simulation (3+ scenarios)
- Risk matrix with risk-adjusted ROI
- Priority quadrant: High-Impact/Low-Effort first
- Business language translation (precision → "We are right 82% of the time")

### 📋 Designer
- Text executive report (~6,000 chars) written to `outputs/final_reports/`
- Plotly chart specs (feature importance, model comparison, metrics radar, correlation heatmap)
- Dashboard specification (5-section Streamlit layout with filter config)
- Artifact summary + quality scores per agent

---

## 📊 Sample Output (Churn Dataset)

```
Agents Completed : 5/5
  ✓ data_engineer       Quality: 94.9
  ✓ statistician        Quality: 100.0
  ✓ ml_engineer         Quality: 100.0
  ✓ strategist          Quality: 100.0
  ✓ designer            Quality: 95.0
Pipeline Time    : 4.8s
```

**ML Results on `churn_dataset.csv`:**
- Problem Type: Classification (target: `churn`)
- Best Model: RandomForestClassifier (AutoML winner)
- CV Score: 0.66 | Accuracy: 0.73 | F1: 0.68
- Top Feature: `satisfaction_score` (0.043)

---

## 🧪 Testing
```bash
pytest tests/test_agents.py -v
# 28 passed in ~22s
```

Test coverage includes:
- MessageBoard: post/get, versioning, DataFrame serialization
- Orchestrator: topological sort, prerequisite checking, full pipeline
- Each agent: individual execute() calls + integration
- Tools: SmartImputer, OutlierDetector, HypothesisEngine, AutoML, ROI calc
- LLMClient: fallback mode
- End-to-end: full pipeline + report generation

---

## 🗂️ Project Structure

```
agentic-bi-swarm/
├── app/
│   └── streamlit_app.py       # 6-tab production dashboard
├── config/
│   ├── agents.yaml
│   ├── orchestrator.yaml
│   └── custom_agents/         # drop YAML here to add new agents
│       └── example_sentiment_agent.yaml
├── data/
│   ├── raw/                   # user uploads
│   ├── processed/             # merged multi-dataset output
│   └── synthetic/
│       └── churn_dataset.csv  # 1,000 row demo dataset
├── outputs/
│   ├── artifacts/             # parquet files
│   ├── models/                # best_model.pkl
│   └── final_reports/         # executive_report.txt + logs
├── src/
│   ├── agents/                # 5 agent classes + base
│   ├── tools/                 # data / stats / ml / strategy / viz tools
│   ├── utils/                 # llm_client, validators
│   ├── message_board.py
│   ├── orchestrator.py        # Week 8: HITL + reflection + custom agents
│   ├── human_in_loop.py       # Week 8: HITL manager
│   ├── multi_dataset.py       # Week 8: multi-CSV merge
│   ├── custom_agent_builder.py# Week 8: YAML → agent at runtime
│   ├── agent_reflection.py    # Week 8: quality-gate reflection
│   └── benchmarker.py         # Week 8: swarm vs monolithic benchmark
├── tests/
│   └── test_agents.py         # 28 tests
├── .streamlit/config.toml     # Streamlit Cloud theme config
├── .env.example               # LLM API key template
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── run.py                     # Full CLI with all Week-8 flags
```

---

## 🔑 LLM API Keys (Optional)
The system works fully **without any API key** via structured rule-based fallback.

To enable live LLM (better insights):
```bash
# Free tier — 30 req/min
export GROQ_API_KEY=your_groq_key  # get at console.groq.com

# Or OpenAI
export OPENAI_API_KEY=your_key
```

---

## 🎤 Interview Talking Points

> "I built Agentic BI Swarm — a multi-agent system that simulates how Fractal delivers end-to-end analytics. 5 specialized agents collaborate via a shared message board with quality gates and reflection loops. The ML Engineer runs AutoML across 5 models, picks the best by F1-weighted CV. The Strategist uses an LLM with structured fallback to generate ROI-backed recommendations. Week 8 adds Human-in-the-Loop pause points, a custom agent builder via YAML config, and a benchmark showing the swarm achieves 95+ quality vs ~65 for a monolithic script — at the cost of 5× more execution time, which is acceptable for consulting-grade deliverables."

---

## 📦 Deployment

| Platform | Command |
|----------|---------|
| Local | `streamlit run app/streamlit_app.py` |
| Docker | `docker-compose up` |
| Streamlit Cloud | Point to `app/streamlit_app.py` |
| CLI | `python run.py --dataset ... --verbose` |

---

*Built for Fractal Analytics interview portfolio | June 2026 | All 8 weeks complete*
