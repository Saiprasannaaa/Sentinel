# SENTINEL

**Self-Explaining Notifier for Tabular Intelligence with Narrative Explanations and Live Interventions**

A unified LLM-powered agent that monitors structured/tabular data in production, detects silent distribution shifts, explains what changed in plain language, simulates counterfactual interventions, and recommends concrete actions.

---

## The Problem It Solves

Every ML team running models on tabular data faces four problems — always in silence:

| Problem | What happens in practice |
|---|---|
| **Silent drift** | Partner behavior changes. Your model keeps running. Performance quietly degrades. Nobody knows. |
| **Opaque failures** | Your MAPE shoots up. SHAP tells you feature X matters. It doesn't tell you *why X changed* or *what it means*. |
| **No what-if** | You want to ask "what happens to revenue if partner logins drop 20%?" There's no tool. |
| **Actionability gap** | You have a report. It says "drift detected." You still don't know what to *do*. |

**SENTINEL solves all four — in one pipeline.**

---

## How It Works

```
Reference Data ──► ┌─────────────┐  Drift Signal  ┌─────────────┐
Current Data   ──► │  DriftScope │ ─────────────► │  CausalSim  │
                   │  (Module 1) │                │  (Module 2) │
                   └─────────────┘                └──────┬──────┘
                          │                              │
                    Plain-language                 Counterfactual
                     narrative                     simulations
                          │                              │
                          └──────────────┬───────────────┘
                                         ▼
                                ┌─────────────────┐
                                │  ActionBridge   │
                                │  (Module 3)     │
                                └────────┬────────┘
                                         │
                              Ranked recommendations
                              with confidence + reasoning
```

### Module 1 — DriftScope: Detect & Narrate
- KS test + Population Stability Index (PSI) per feature
- Identifies which features drifted, direction, magnitude, severity
- **Grounded LLM narration**: LLM is constrained to only explain statistically-confirmed drifted features → no hallucination of invented causes

### Module 2 — CausalSim: Simulate Interventions
- Hybrid causal graph inference: LLM world-knowledge prior + correlation-based statistical refinement
- Propagates interventions through the graph with uncertainty-aware confidence multipliers
- "What if partner logins drop 20%?" → estimated effects on all downstream features, with HIGH/MEDIUM/LOW confidence per effect

### Module 3 — ActionBridge: Recommend Decisions
- Synthesizes drift signals + simulation results
- Ranks recommendations by urgency × confidence × effort
- Each recommendation: specific action, expected outcome, reasoning, confidence level

---

## Quick Start

### 1. Install

```bash
# Clone or unzip the project
cd sentinel

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install SENTINEL as a package
pip install -e .
```

### 2. Run the demo (no API key needed)

```bash
python notebooks/quickstart_demo.py
```

This runs the full pipeline in **stats-only mode** — all three modules work, with rule-based narratives instead of LLM-generated ones.

### 3. Run with LLM narration

```bash
export ANTHROPIC_API_KEY=your_key_here

python -m sentinel.pipeline \
    --reference data/bench/scenario_d_pre.csv \
    --current   data/bench/scenario_d_post.csv \
    --provider  anthropic
```

### 4. Use in Python

```python
from sentinel.pipeline import SentinelPipeline

pipeline = SentinelPipeline(
    provider="anthropic",   # or "openai"
    stats_only=False,       # True = no LLM calls, faster
)

report = pipeline.run(
    reference_data=pre_df,
    current_data=current_df,
    schema_context={
        "partner_logins":      "Number of partner portal logins per month",
        "deals_created":       "New deals created in the sales pipeline",
        "quarterly_revenue":   "Total quarterly revenue in USD",
    },
    simulate_features=[
        {"feature": "partner_logins", "delta": -20, "type": "percentage"},
    ],
)

print(report.summary())
report_json = report.to_json()
```

---

## Project Structure

```
sentinel/
├── sentinel/
│   ├── __init__.py
│   ├── pipeline.py          ← Main entry point (SentinelPipeline)
│   ├── drift/
│   │   ├── __init__.py
│   │   └── detector.py      ← DriftScope: detection + narration
│   ├── causal/
│   │   ├── __init__.py
│   │   ├── graph_inference.py  ← Hybrid causal graph inference
│   │   └── simulator.py     ← CausalSim: counterfactual simulation
│   ├── action/
│   │   ├── __init__.py
│   │   └── recommender.py   ← ActionBridge: ranked recommendations
│   ├── bench/
│   │   ├── __init__.py
│   │   └── generator.py     ← SENTINEL-Bench: synthetic benchmark
│   └── utils/
│       ├── __init__.py
│       └── helpers.py       ← LLM client factory, formatting utils
├── notebooks/
│   └── quickstart_demo.py   ← End-to-end demo script
├── tests/
│   └── test_sentinel.py     ← Full test suite (no API key needed)
├── configs/
│   └── sentinel_config.json ← Default configuration
├── data/
│   └── bench/               ← Generated benchmark CSVs (auto-created)
├── requirements.txt
├── setup.py
└── README.md
```

---

## SENTINEL-Bench

Built-in synthetic benchmark with **known causal structure** and **controlled drift injection**. Lets you measure detection accuracy against ground truth.

```python
from sentinel.bench.generator import SentinelBenchGenerator

gen = SentinelBenchGenerator()

# 4 pre-built scenarios:
pre, post, ground_truth = gen.generate("scenario_a")  # Simple chain: A→B→C
pre, post, ground_truth = gen.generate("scenario_b")  # Multi-root: Price, Marketing → Demand → Revenue
pre, post, ground_truth = gen.generate("scenario_c")  # Concept drift: X same, Y relationship changes
pre, post, ground_truth = gen.generate("scenario_d")  # Enterprise B2B: logins → deals → revenue

# Custom drift injection:
pre, post, gt = gen.generate(
    "scenario_a",
    drift_type="mean_shift",      # mean_shift | variance_shift | covariate | concept
    drift_feature="revenue",      # Which feature to inject drift on
    drift_magnitude=3.0,          # How much
)

print(ground_truth["drift_event"])
# {'feature': 'revenue', 'type': 'mean_shift', 'magnitude': 3.0,
#  'direction': 'up', 'downstream_affected': ['engagement', 'churn_risk']}
```

---

## Running Tests

```bash
# Run full test suite (no API key required)
python3 -m pytest tests/ -v

# Or run directly
python3 tests/test_sentinel.py
```

All tests run in stats-only mode — no LLM API key needed.

---

## Configuration

Edit `configs/sentinel_config.json`:

```json
{
  "llm": {
    "provider": "anthropic",
    "model": "claude-sonnet-4-20250514"
  },
  "drift": {
    "significance_level": 0.05,
    "psi_threshold": 0.2
  },
  "causal": {
    "n_sample_rows_for_llm": 5,
    "min_correlation_threshold": 0.1
  },
  "action": {
    "max_recommendations": 5
  }
}
```

### LLM Providers

SENTINEL works with any LLM provider. Set the relevant environment variable:

```bash
# Anthropic (recommended)
export ANTHROPIC_API_KEY=sk-ant-...

# OpenAI
export OPENAI_API_KEY=sk-...
```

Then pass `provider="anthropic"` or `provider="openai"` to `SentinelPipeline`.

---

## Key Design Decisions

**Why grounded narration?** Naive LLM querying produces hallucinated causal explanations. SENTINEL's LLM prompt is constructed exclusively from features the statistical layer confirmed drifted. The LLM cannot reference features not in the signal — preventing hallucination by construction.

**Why hybrid causal inference?** LLM-only graph inference invents edges with false confidence. Statistical-only methods miss domain semantics (e.g., "logins causes revenue" is obvious from names, hard to detect from correlations alone in short windows). The hybrid uses LLM priors, then validates/prunes with correlation data.

**Why uncertainty-aware propagation?** A chain of causal edges should not produce the same confidence as a single direct edge. SENTINEL propagates confidence multipliers through paths — so a HIGH → LOW → HIGH chain produces a LOW-confidence final effect, not an averaged one.

---

## Roadmap

- [ ] Real-time streaming mode (continuous monitoring)
- [ ] FastAPI serving layer (REST API)
- [ ] Evaluation harness: automated scoring vs. SENTINEL-Bench ground truth
- [ ] User study module: practitioner feedback collection
- [ ] Support for categorical features
- [ ] Integration with popular ML frameworks (MLflow, Weights & Biases)
- [ ] Paper: formal evaluation + SENTINEL-Bench benchmark publication

---

## Citation

If you use SENTINEL in research:

```bibtex
@software{sentinel2026,
  author = {Sai Prasanna},
  title = {SENTINEL: Self-Explaining Notifier for Tabular Intelligence},
  year = {2026},
  url = {https://github.com/yourusername/sentinel}
}
```

---

*Built by Sai Prasanna — M.Tech CS, VIT-AP | 2026*
