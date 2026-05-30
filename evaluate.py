"""
SENTINEL Evaluation Harness  v3
================================
Automated scoring of SENTINEL vs SENTINEL-Bench ground truth.
Produces Table 1 + Figure 2 for the paper.

Metrics
-------
Drift Detection:   Precision, Recall, F1  (per scenario, per magnitude)
Causal Graph:      Direction Accuracy, Edge Coverage, SHD
Simulation:        Coverage, Direction Accuracy
Clean Scenario:    Specificity (False Positive Rate on no-drift data)

Usage
-----
    python evaluate.py                                             # stats-only
    python evaluate.py --llm                                      # LLM mode
    python evaluate.py --llm --magnitudes 0.05 0.1 0.2 0.3 0.5 0.75 1.0
    python evaluate.py --llm --magnitudes 0.05 0.1 0.2 0.3 0.5 0.75 1.0 --clean --plot
"""

from dotenv import load_dotenv
import os, sys, json, argparse, time
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

from sentinel.bench.generator import SentinelBenchGenerator
from sentinel.pipeline import SentinelPipeline


# ── Ground truth ───────────────────────────────────────────────────────────────
GROUND_TRUTH_EDGES = {
    "scenario_a": [
        ("revenue",     "engagement",  +1),
        ("engagement",  "churn_risk",  -1),
    ],
    "scenario_b": [
        ("price",           "demand",   -1),
        ("marketing_spend", "demand",   +1),
        ("demand",          "revenue",  +1),
        ("price",           "revenue",  -1),
    ],
    "scenario_c": [
        ("feature_x1", "target_y", +1),
        ("feature_x2", "target_y", +1),
        ("feature_x3", "target_y", +1),
    ],
    "scenario_d": [
        ("partner_logins", "deals_created",     +1),
        ("deals_created",  "deals_closed",      +1),
        ("deals_closed",   "quarterly_revenue", +1),
        ("partner_logins", "quarterly_revenue", +1),
    ],
}

SCHEMA_CONTEXTS = {
    "scenario_a": {
        "revenue":    "Monthly revenue (USD)",
        "engagement": "User engagement score (0-1)",
        "churn_risk": "Churn probability (0-1)",
    },
    "scenario_b": {
        "price":           "Product price (USD)",
        "marketing_spend": "Monthly marketing budget (USD)",
        "demand":          "Units demanded per month",
        "revenue":         "Total monthly revenue (USD)",
    },
    "scenario_c": {
        "feature_x1": "Input feature 1",
        "feature_x2": "Input feature 2",
        "feature_x3": "Input feature 3",
        "target_y":   "Prediction target",
    },
    "scenario_d": {
        "partner_logins":    "Partner portal logins per month",
        "deals_created":     "New deals created in pipeline",
        "deals_closed":      "Deals successfully closed",
        "quarterly_revenue": "Total quarterly revenue (USD)",
    },
}

SIMULATE_FEATURES = {
    "scenario_a": [{"feature": "revenue",        "delta": -15, "type": "percentage"}],
    "scenario_b": [{"feature": "price",          "delta": -15, "type": "percentage"}],
    "scenario_c": [{"feature": "feature_x1",     "delta": -15, "type": "percentage"}],
    "scenario_d": [{"feature": "partner_logins", "delta": -20, "type": "percentage"}],
}


# ── Dataclasses ────────────────────────────────────────────────────────────────
@dataclass
class DriftMetrics:
    precision: float
    recall: float
    f1: float
    true_positives: List[str]
    false_positives: List[str]
    false_negatives: List[str]

@dataclass
class CausalMetrics:
    edges_correct: int       # inferred edges with correct direction
    edges_wrong: int         # inferred edges with wrong direction
    edges_missing: int       # GT edges not found at all
    edges_extra: int         # inferred edges not in GT
    edges_total_inferred: int
    edges_total_gt: int
    direction_accuracy: float  # correct / total_inferred
    coverage: float            # GT edges found / total GT edges
    shd: int                   # Structural Hamming Distance

@dataclass
class SimulationMetrics:
    features_simulated: int
    features_expected: int
    coverage: float
    direction_correct: int
    direction_wrong: int
    direction_accuracy: Optional[float]

@dataclass
class CleanMetrics:
    n_features: int
    n_falsely_flagged: int
    false_positive_rate: float
    specificity: float

@dataclass
class ScenarioResult:
    scenario: str
    magnitude: float
    drift: DriftMetrics
    causal: CausalMetrics
    simulation: SimulationMetrics
    runtime_seconds: float
    llm_enabled: bool


# ── Scoring ────────────────────────────────────────────────────────────────────
def score_drift(report, ground_truth: dict) -> DriftMetrics:
    detected  = set(report.drift_result.get("drifted_features", []) or [])
    root      = ground_truth["drift_event"]["feature"]
    downstream = set(ground_truth["drift_event"]["downstream_affected"])
    all_true  = {root} | downstream

    tp = detected & all_true
    fp = detected - all_true
    fn = all_true - detected

    precision = len(tp) / len(detected) if detected else 0.0
    recall    = len(tp) / len(all_true) if all_true else 0.0
    f1 = (2*precision*recall / (precision+recall)) if (precision+recall) > 0 else 0.0

    return DriftMetrics(
        precision=round(precision, 4), recall=round(recall, 4), f1=round(f1, 4),
        true_positives=sorted(tp), false_positives=sorted(fp), false_negatives=sorted(fn),
    )


def score_causal(report, scenario: str) -> CausalMetrics:
    """
    Score causal graph quality.

    Metrics:
      - Direction Accuracy: fraction of inferred edges with correct sign
      - Coverage: fraction of GT edges that appear in inferred graph
      - SHD (Structural Hamming Distance):
            SHD = wrong_direction + missing_edges + extra_edges
        Lower is better. SHD=0 means perfect recovery.
    """
    gt_edges    = GROUND_TRUTH_EDGES[scenario]
    gt_sign_map = {(c, e): s for c, e, s in gt_edges}
    gt_pairs    = set(gt_sign_map.keys())

    inferred = [(e.cause, e.effect, e.strength) for e in (report.graph_edges or [])]
    inferred_pairs = set()

    correct   = 0
    wrong_dir = 0
    covered_gt = set()

    for cause, effect, strength in inferred:
        pair    = (cause, effect)
        reverse = (effect, cause)
        inferred_pairs.add(pair)

        if pair in gt_sign_map:
            covered_gt.add(pair)
            inferred_sign = +1 if strength >= 0 else -1
            if inferred_sign == gt_sign_map[pair]:
                correct += 1
            else:
                wrong_dir += 1
        elif reverse in gt_sign_map:
            # Reversed edge — counts as wrong direction in SHD
            wrong_dir += 1

    missing = len(gt_pairs - covered_gt)
    extra   = len(inferred_pairs - gt_pairs - {(e, c) for c, e in gt_pairs})
    shd     = wrong_dir + missing + extra

    total = len(inferred)
    return CausalMetrics(
        edges_correct=correct,
        edges_wrong=wrong_dir,
        edges_missing=missing,
        edges_extra=extra,
        edges_total_inferred=total,
        edges_total_gt=len(gt_edges),
        direction_accuracy=round(correct / total, 4) if total > 0 else 0.0,
        coverage=round(len(covered_gt) / len(gt_edges), 4) if gt_edges else 0.0,
        shd=shd,
    )


def score_simulation(report, ground_truth: dict, scenario: str) -> SimulationMetrics:
    """
    Score counterfactual simulation quality.

    Direction accuracy: did the simulator predict the correct sign of each
    downstream effect?

    Key fix from v2: use the actual intervention_delta stored in the
    SimulationResult (not hardcoded -1) so that positive and negative
    interventions are both handled correctly.
    """
    sim_feature   = SIMULATE_FEATURES[scenario][0]["feature"]
    downstream_gt = set(ground_truth["drift_event"]["downstream_affected"])

    target_sim = next(
        (s for s in (report.simulation_results or []) if s.intervention_feature == sim_feature),
        None
    )
    if not target_sim:
        return SimulationMetrics(0, len(downstream_gt), 0.0, 0, 0, None)

    effects   = target_sim.effects
    simulated = set(effects.keys())
    coverage  = len(simulated & downstream_gt) / len(downstream_gt) if downstream_gt else 0.0

    # Use the ACTUAL intervention delta stored in the result
    # (handles both -15% and +15% interventions correctly)
    intervention_delta = getattr(target_sim, "intervention_delta", -1.0)
    delta_sign = +1 if intervention_delta >= 0 else -1

    gt_sign_map = {(c, e): s for c, e, s in GROUND_TRUTH_EDGES[scenario]}

    dir_correct = dir_wrong = 0
    for feat, effect_info in effects.items():
        val = effect_info.get("estimated_delta", 0.0) if isinstance(effect_info, dict) else float(effect_info)

        gt_edge_sign = gt_sign_map.get((sim_feature, feat))
        if gt_edge_sign is None:
            continue  # not a direct GT edge — skip

        # Expected direction: sign of intervention × sign of causal edge
        expected_sign = delta_sign * gt_edge_sign
        actual_sign   = +1 if val > 0 else -1  # exclude val==0 (degenerate)

        if val == 0.0:
            continue  # zero delta — can't assess direction

        if actual_sign == expected_sign:
            dir_correct += 1
        else:
            dir_wrong += 1

    total_dir = dir_correct + dir_wrong
    return SimulationMetrics(
        features_simulated=len(simulated),
        features_expected=len(downstream_gt),
        coverage=round(coverage, 4),
        direction_correct=dir_correct,
        direction_wrong=dir_wrong,
        direction_accuracy=round(dir_correct / total_dir, 4) if total_dir > 0 else None,
    )


def score_clean(report, n_features: int) -> CleanMetrics:
    flagged = len(report.drift_result.get("drifted_features", []) or [])
    fpr     = flagged / n_features if n_features > 0 else 0.0
    return CleanMetrics(
        n_features=n_features,
        n_falsely_flagged=flagged,
        false_positive_rate=round(fpr, 4),
        specificity=round(1.0 - fpr, 4),
    )


# ── Runners ────────────────────────────────────────────────────────────────────
def run_scenario(scenario: str, magnitude: float, stats_only: bool) -> ScenarioResult:
    gen = SentinelBenchGenerator(output_dir="data/bench")
    pre, post, gt = gen.generate(scenario, drift_type="mean_shift", drift_magnitude=magnitude)
    pipeline = SentinelPipeline(provider="anthropic", stats_only=stats_only)

    t0 = time.time()
    report = pipeline.run(
        reference_data=pre, current_data=post,
        schema_context=SCHEMA_CONTEXTS[scenario],
        simulate_features=SIMULATE_FEATURES[scenario],
    )
    runtime = time.time() - t0

    return ScenarioResult(
        scenario=scenario, magnitude=magnitude,
        drift=score_drift(report, gt),
        causal=score_causal(report, scenario),
        simulation=score_simulation(report, gt, scenario),
        runtime_seconds=round(runtime, 1),
        llm_enabled=not stats_only,
    )


def run_clean_scenario(stats_only: bool) -> Tuple[CleanMetrics, float]:
    np.random.seed(99)
    n = 2000
    cols = {"feature_a": (0,1), "feature_b": (5,2), "feature_c": (-1,0.5), "feature_d": (3,1.5)}
    ref = pd.DataFrame({k: np.random.normal(mu,sd,n) for k,(mu,sd) in cols.items()})
    cur = pd.DataFrame({k: np.random.normal(mu,sd,n) for k,(mu,sd) in cols.items()})
    schema = {k: f"Feature {k[-1].upper()}" for k in cols}

    print("\n[CLEAN] Running false-positive scenario (reference vs reference)...")
    pipeline = SentinelPipeline(provider="anthropic", stats_only=stats_only)
    t0 = time.time()
    report = pipeline.run(reference_data=ref, current_data=cur,
                          schema_context=schema, simulate_features=[])
    runtime = round(time.time() - t0, 1)
    return score_clean(report, n_features=len(ref.columns)), runtime


# ── Display ────────────────────────────────────────────────────────────────────
def print_table(results: List[ScenarioResult], clean: Optional[Tuple] = None):
    W = 108
    print("\n" + "="*W)
    print("  SENTINEL EVALUATION RESULTS  —  Table 1")
    print("="*W)

    hdr = (f"{'Scenario':<14} {'Mag':>4}  "
           f"{'Prec':>7} {'Rec':>7} {'F1':>7}  "
           f"{'CDir%':>6} {'CCov':>6} {'SHD':>4}  "
           f"{'SimCov':>7} {'SimDir%':>8}  "
           f"{'Time':>6}  LLM")
    print(f"\n{hdr}")
    print("-"*W)

    for r in results:
        sim_dir = f"{r.simulation.direction_accuracy:.0%}" if r.simulation.direction_accuracy is not None else "   N/A"
        llm_ic  = "✅" if r.llm_enabled else "—"
        print(
            f"{r.scenario:<14} {r.magnitude:>4.2f}  "
            f"{r.drift.precision:>7.2%} {r.drift.recall:>7.2%} {r.drift.f1:>7.2%}  "
            f"{r.causal.direction_accuracy:>6.2%} {r.causal.coverage:>6.2%} {r.causal.shd:>4d}  "
            f"{r.simulation.coverage:>7.2%} {sim_dir:>8}  "
            f"{r.runtime_seconds:>6.1f}  {llm_ic}"
        )

    print("-"*W)
    avg_p   = np.mean([r.drift.precision for r in results])
    avg_r   = np.mean([r.drift.recall    for r in results])
    avg_f   = np.mean([r.drift.f1        for r in results])
    avg_cd  = np.mean([r.causal.direction_accuracy for r in results])
    avg_cc  = np.mean([r.causal.coverage for r in results])
    avg_shd = np.mean([r.causal.shd      for r in results])
    avg_sc  = np.mean([r.simulation.coverage for r in results])
    dirs    = [r.simulation.direction_accuracy for r in results if r.simulation.direction_accuracy is not None]
    avg_sd  = f"{np.mean(dirs):.0%}" if dirs else "   N/A"
    avg_t   = np.mean([r.runtime_seconds for r in results])

    print(
        f"{'AVERAGE':<14} {'':>4}  "
        f"{avg_p:>7.2%} {avg_r:>7.2%} {avg_f:>7.2%}  "
        f"{avg_cd:>6.2%} {avg_cc:>6.2%} {avg_shd:>4.1f}  "
        f"{avg_sc:>7.2%} {avg_sd:>8}  "
        f"{avg_t:>6.1f}"
    )
    print("="*W)

    if clean:
        cm, ct = clean
        print(f"\n── Clean (No-Drift) Scenario ──────────────────────────────────────────────────────")
        print(f"  Falsely flagged: {cm.n_falsely_flagged}/{cm.n_features}   "
              f"FP Rate: {cm.false_positive_rate:.1%}   "
              f"Specificity: {cm.specificity:.1%}   Runtime: {ct}s")

    print("\n── Causal Graph: SHD Detail ────────────────────────────────────────────────────────")
    print(f"  {'Scenario':<14} {'GT':>4} {'Inferred':>9} {'Correct':>8} "
          f"{'WrongDir':>9} {'Missing':>8} {'Extra':>6} {'SHD':>5}")
    # Group by scenario (average over magnitudes shown separately)
    seen = set()
    for r in results:
        if r.scenario not in seen:
            seen.add(r.scenario)
            c = r.causal
            print(f"  {r.scenario:<14} {c.edges_total_gt:>4} {c.edges_total_inferred:>9} "
                  f"{c.edges_correct:>8} {c.edges_wrong:>9} {c.edges_missing:>8} "
                  f"{c.edges_extra:>6} {c.shd:>5}")

    print("\n── Simulation Detail ───────────────────────────────────────────────────────────────")
    for r in results:
        da = f"{r.simulation.direction_accuracy:.0%}" if r.simulation.direction_accuracy is not None else "N/A"
        print(f"  {r.scenario} mag={r.magnitude}: "
              f"{r.simulation.features_simulated}/{r.simulation.features_expected} "
              f"downstream simulated, dir_acc={da} "
              f"(✓{r.simulation.direction_correct} ✗{r.simulation.direction_wrong})")
    print()


# ── Figure 2 ──────────────────────────────────────────────────────────────────
def generate_plot(results_by_mag: Dict[float, List[ScenarioResult]],
                  clean_fpr: Optional[float],
                  output_path: str = "sentinel_figure2.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("⚠️  pip install matplotlib"); return None

    mags      = sorted(results_by_mag.keys())
    scenarios = list(GROUND_TRUTH_EDGES.keys())
    colors = {"scenario_a":"#E74C3C","scenario_b":"#3498DB",
               "scenario_c":"#2ECC71","scenario_d":"#9B59B6"}
    labels = {"scenario_a":"A: Revenue Chain","scenario_b":"B: Price/Demand",
               "scenario_c":"C: Concept Drift","scenario_d":"D: B2B Pipeline"}

    def series(key_fn):
        by_s = {s:[] for s in scenarios}
        avgs = []
        for mag in mags:
            rs = results_by_mag[mag]
            vals = []
            for s in scenarios:
                r = next((x for x in rs if x.scenario==s), None)
                v = key_fn(r) if r else 0.0
                by_s[s].append(v if v is not None else 0.0)
                vals.append(v if v is not None else 0.0)
            avgs.append(np.mean(vals))
        return by_s, avgs

    f1_s,  avg_f1  = series(lambda r: r.drift.f1)
    ca_s,  avg_ca  = series(lambda r: r.causal.direction_accuracy)
    sim_s, avg_sim = series(lambda r: r.simulation.coverage)

    fig = plt.figure(figsize=(14,10))
    gs  = gridspec.GridSpec(2,2,figure=fig,hspace=0.45,wspace=0.35)

    def panel(ax, by_s, avgs, title, ylabel):
        for s in scenarios:
            ax.plot(mags, by_s[s], marker="o", lw=2, ms=7,
                    color=colors[s], label=labels[s])
        ax.plot(mags, avgs, marker="s", lw=2.5, ms=8,
                color="black", ls="--", label="Average", zorder=5)
        ax.set_xlabel("Drift Magnitude (Cohen's d)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylim(-0.05, 1.10)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    panel(fig.add_subplot(gs[0,0]), f1_s,  avg_f1,
          "(a) Drift Detection F1 vs Magnitude", "Drift Detection F1")
    panel(fig.add_subplot(gs[0,1]), ca_s,  avg_ca,
          "(b) Causal Direction Accuracy vs Magnitude", "Causal Direction Accuracy")
    panel(fig.add_subplot(gs[1,0]), sim_s, avg_sim,
          "(c) Simulation Coverage vs Magnitude", "Simulation Coverage")

    ax4 = fig.add_subplot(gs[1,1])
    if clean_fpr is not None:
        spec = 1.0 - clean_fpr
        bars = ax4.bar(["SENTINEL\n(KS+PSI)","Ideal\n(α=0.05)"],
                       [spec, 0.95], color=["#3498DB","#BDC3C7"],
                       edgecolor="black", linewidth=0.8, width=0.5)
        for bar, val in zip(bars,[spec,0.95]):
            ax4.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.015,
                     f"{val:.1%}", ha="center", va="bottom",
                     fontsize=13, fontweight="bold")
        ax4.set_ylim(0, 1.18)
        ax4.set_ylabel("Specificity (True Negative Rate)", fontsize=11)
        ax4.set_title("(d) Specificity on Clean Data\n(No-Drift Scenario)",
                      fontsize=12, fontweight="bold")
        ax4.axhline(y=0.95, color="red", ls="--", lw=1.2, alpha=0.7, label="α=0.05 baseline")
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.3, axis="y")
        ax4.spines["top"].set_visible(False)
        ax4.spines["right"].set_visible(False)
    else:
        ax4.text(0.5,0.5,"Run with --clean\nto see specificity",
                 ha="center",va="center",fontsize=13,color="gray",transform=ax4.transAxes)
        ax4.set_title("(d) Specificity on Clean Data",fontsize=12,fontweight="bold")
        ax4.axis("off")

    llm_any  = any(r.llm_enabled for rs in results_by_mag.values() for r in rs)
    mode_str = "LLM Mode" if llm_any else "Stats-Only Mode"
    mag_str  = ", ".join(str(m) for m in mags)
    fig.suptitle(
        f"SENTINEL-Bench Evaluation  |  {mode_str}  |  Magnitudes: {mag_str}σ",
        fontsize=14, fontweight="bold", y=1.01
    )
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"\n📊 Figure 2 saved: {output_path}")
    return output_path


# ── JSON export ────────────────────────────────────────────────────────────────
def save_json(results: List[ScenarioResult], clean: Optional[Tuple], path: str):
    out = {"scenarios": [], "clean": None}
    for r in results:
        out["scenarios"].append({
            "scenario": r.scenario, "magnitude": r.magnitude,
            "llm_enabled": r.llm_enabled, "runtime_seconds": r.runtime_seconds,
            "drift": {
                "precision": r.drift.precision, "recall": r.drift.recall,
                "f1": r.drift.f1,
                "true_positives": r.drift.true_positives,
                "false_positives": r.drift.false_positives,
                "false_negatives": r.drift.false_negatives,
            },
            "causal": {
                "direction_accuracy": r.causal.direction_accuracy,
                "coverage": r.causal.coverage,
                "shd": r.causal.shd,
                "edges_correct": r.causal.edges_correct,
                "edges_wrong": r.causal.edges_wrong,
                "edges_missing": r.causal.edges_missing,
                "edges_extra": r.causal.edges_extra,
                "edges_total_inferred": r.causal.edges_total_inferred,
                "edges_total_gt": r.causal.edges_total_gt,
            },
            "simulation": {
                "coverage": r.simulation.coverage,
                "direction_accuracy": r.simulation.direction_accuracy,
                "direction_correct": r.simulation.direction_correct,
                "direction_wrong": r.simulation.direction_wrong,
                "features_simulated": r.simulation.features_simulated,
                "features_expected": r.simulation.features_expected,
            },
        })
    if clean:
        cm, ct = clean
        out["clean"] = {
            "n_features": cm.n_features,
            "n_falsely_flagged": cm.n_falsely_flagged,
            "false_positive_rate": cm.false_positive_rate,
            "specificity": cm.specificity,
            "runtime_seconds": ct,
        }
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"📄 Results saved: {path}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SENTINEL Evaluation Harness v3")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--magnitudes", nargs="+", type=float, default=[0.5],
                        help="Cohen's d magnitudes. Paper sweep: 0.05 0.1 0.2 0.3 0.5 0.75 1.0")
    parser.add_argument("--scenarios", nargs="+",
                        default=["scenario_a","scenario_b","scenario_c","scenario_d"])
    parser.add_argument("--clean",  action="store_true")
    parser.add_argument("--plot",   action="store_true")
    parser.add_argument("--output", default="eval_results.json")
    parser.add_argument("--plot-output", default="sentinel_figure2.png")
    args = parser.parse_args()

    stats_only = not args.llm
    mode = "LLM" if args.llm else "Stats-Only"

    print(f"\n{'='*60}")
    print(f"  SENTINEL Evaluation Harness  v3")
    print(f"  Mode: {mode}")
    print(f"  Scenarios: {args.scenarios}")
    print(f"  Magnitudes: {args.magnitudes}")
    print(f"  Clean FP test: {args.clean}")
    print(f"  Generate plot: {args.plot}")
    print(f"{'='*60}\n")

    all_results: List[ScenarioResult] = []
    results_by_mag: Dict[float, List[ScenarioResult]] = {}
    total = len(args.scenarios) * len(args.magnitudes)
    idx = 0

    for magnitude in args.magnitudes:
        results_by_mag[magnitude] = []
        for scenario in args.scenarios:
            idx += 1
            print(f"[{idx}/{total}] {scenario}  mag={magnitude}  mode={mode}")
            try:
                r = run_scenario(scenario, magnitude, stats_only)
                all_results.append(r)
                results_by_mag[magnitude].append(r)
                da = f"{r.simulation.direction_accuracy:.0%}" if r.simulation.direction_accuracy is not None else "N/A"
                print(f"      ✅ F1={r.drift.f1:.0%}  "
                      f"CDir={r.causal.direction_accuracy:.0%}  "
                      f"SHD={r.causal.shd}  "
                      f"SimCov={r.simulation.coverage:.0%}  "
                      f"SimDir={da}  "
                      f"t={r.runtime_seconds}s")
            except Exception as e:
                print(f"      ❌ FAILED: {e}")
                import traceback; traceback.print_exc()

    clean_result = None
    if args.clean:
        try:
            clean_result = run_clean_scenario(stats_only)
            cm, ct = clean_result
            print(f"[CLEAN] ✅ Spec={cm.specificity:.0%}  "
                  f"FPR={cm.false_positive_rate:.0%}  "
                  f"Flagged={cm.n_falsely_flagged}/{cm.n_features}  t={ct}s")
        except Exception as e:
            print(f"[CLEAN] ❌ {e}")

    if all_results:
        print_table(all_results, clean_result)
        save_json(all_results, clean_result, args.output)

    if args.plot and all_results:
        clean_fpr = clean_result[0].false_positive_rate if clean_result else None
        generate_plot(results_by_mag, clean_fpr, args.plot_output)