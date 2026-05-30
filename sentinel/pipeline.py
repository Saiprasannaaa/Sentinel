"""
SENTINEL Pipeline — End-to-end runner.

This is the main entry point. Given reference data and current data,
runs all three modules and produces a full report.

Usage:
    python -m sentinel.pipeline \
        --reference data/sample/reference.csv \
        --current   data/sample/current.csv \
        --provider  anthropic

Or in Python:
    from sentinel.pipeline import SentinelPipeline
    pipeline = SentinelPipeline(provider="anthropic")
    report = pipeline.run(reference_df, current_df, schema_context)
    print(report.summary())
"""

import pandas as pd
import json
from typing import Optional
from dataclasses import dataclass

from sentinel.drift.detector import DriftScope
from sentinel.causal.graph_inference import CausalGraphInference
from sentinel.causal.simulator import CausalSim
from sentinel.action.recommender import ActionBridge
from sentinel.utils.helpers import (
    get_llm_client, print_banner, format_drift_summary, format_simulation_summary
)


@dataclass
class SentinelReport:
    drift_result: dict
    graph_edges: list
    simulation_results: list
    recommendations: list
    schema_context: dict

    def summary(self) -> str:
        """Full human-readable report."""
        lines = []
        lines.append("=" * 65)
        lines.append("SENTINEL REPORT")
        lines.append("=" * 65)

        # Section 1: Drift
        lines.append("\n📡 SECTION 1: DRIFT DETECTION\n")
        lines.append(format_drift_summary(self.drift_result))

        # Section 2: Causal Graph
        lines.append("\n\n🔗 SECTION 2: INFERRED CAUSAL GRAPH\n")
        if self.graph_edges:
            for edge in self.graph_edges:
                conf_icon = {"high": "✅", "medium": "⚠️", "low": "❓"}.get(edge.confidence, "")
                lines.append(
                    f"  {edge.cause} → {edge.effect}  "
                    f"[strength={edge.strength:.3f}, {conf_icon} {edge.confidence}]"
                )
        else:
            lines.append("  No causal graph inferred.")

        # Section 3: Simulations
        lines.append("\n\n🔬 SECTION 3: COUNTERFACTUAL SIMULATIONS\n")
        if self.simulation_results:
            for sim in self.simulation_results:
                lines.append(format_simulation_summary(sim))
                lines.append("")
        else:
            lines.append("  No simulations run.")

        # Section 4: Recommendations
        lines.append("\n\n💡 SECTION 4: RECOMMENDATIONS\n")
        if self.recommendations:
            from sentinel.action.recommender import ActionBridge
            ab = ActionBridge()
            lines.append(ab.to_report(self.recommendations))
        else:
            lines.append("  No recommendations generated.")

        lines.append("=" * 65)
        return "\n".join(lines)

    def to_json(self) -> str:
        """Export full report as JSON."""
        return json.dumps({
            "drift": {
                "detected": self.drift_result["drift_detected"],
                "drifted_features": self.drift_result["drifted_features"],
                "severity": self.drift_result.get("severity", "NONE"),
                "narrative": self.drift_result["narrative"],
            },
            "causal_graph": [e.to_dict() for e in self.graph_edges],
            "simulations": [s.to_dict() for s in self.simulation_results],
            "recommendations": [r.to_dict() for r in self.recommendations],
        }, indent=2)


class SentinelPipeline:
    """
    The main SENTINEL pipeline. Orchestrates all three modules.

    Usage:
        pipeline = SentinelPipeline(provider="anthropic")
        report = pipeline.run(reference_df, current_df, schema_context={...})
        print(report.summary())
    """

    def __init__(
        self,
        provider: str = "anthropic",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        stats_only: bool = False,
    ):
        """
        Args:
            provider: "anthropic" or "openai"
            api_key: Optional API key (else reads from environment)
            model: Override default model
            stats_only: If True, skip LLM calls (useful for testing/debugging)
        """
        self.stats_only = stats_only

        if stats_only:
            self.llm_client = None
            self.model = None
            print("[SENTINEL] Running in stats-only mode (no LLM calls).")
        else:
            self.llm_client = get_llm_client(provider, api_key)
            self.model = model or (
                "claude-sonnet-4-20250514" if provider == "anthropic" else "gpt-4o"
            )

    def run(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        schema_context: Optional[dict] = None,
        simulate_features: Optional[list[dict]] = None,
        max_recommendations: int = 5,
    ) -> SentinelReport:
        """
        Full pipeline execution.

        Args:
            reference_data: Baseline / reference DataFrame
            current_data: Current / production DataFrame
            schema_context: Dict mapping column names to descriptions
                Example: {"revenue": "Monthly revenue in USD"}
            simulate_features: List of intervention specs:
                [{"feature": "revenue", "delta": -10, "type": "percentage"}]
            max_recommendations: How many recommendations to return

        Returns:
            SentinelReport with all results
        """
        schema_context = schema_context or {}
        simulate_features = simulate_features or []

        print_banner()

        # ── Module 1: Drift Detection ──────────────────────────────
        print("🔍 Module 1: Detecting distribution drift...")
        drift_scope = DriftScope(self.llm_client, self.model or "")
        drift_scope.fit(reference_data, schema_context)
        drift_result = drift_scope.detect_and_narrate(current_data)

        status = "⚠️  DRIFT DETECTED" if drift_result["drift_detected"] else "✅ No drift"
        print(f"   {status} — {len(drift_result['drifted_features'])} feature(s) affected")

        # ── Module 2: Causal Graph + Simulation ───────────────────
        print("\n🔗 Module 2: Inferring causal graph...")
        graph = CausalGraphInference(self.llm_client, self.model or "")
        graph_edges = graph.infer(reference_data, schema_context)
        print(f"   {len(graph_edges)} causal edges inferred")

        simulation_results = []
        if simulate_features:
            causal_sim = CausalSim(self.llm_client, self.model or "")
            causal_sim.fit(reference_data, graph, schema_context)

            for spec in simulate_features:
                feat = spec.get("feature")
                delta = spec.get("delta", 0)
                int_type = spec.get("type", "absolute")
                print(f"\n🔬 Simulating: '{feat}' changes by {delta:+} ({int_type})...")
                sim_result = causal_sim.simulate(feat, delta, int_type)
                simulation_results.append(sim_result)
                print(f"   {len(sim_result.effects)} downstream effects estimated")
        else:
            # Auto-simulate: top drifted feature if drift was detected
            if drift_result["drift_detected"] and graph_edges:
                top_feature = drift_result["drifted_features"][0]
                top_stats = drift_result["statistical_signal"]["all_features"][top_feature]
                auto_delta = top_stats["mean_shift"]

                print(f"\n🔬 Auto-simulation: '{top_feature}' by {auto_delta:+.3f} (observed shift)...")
                causal_sim = CausalSim(self.llm_client, self.model or "")
                causal_sim.fit(reference_data, graph, schema_context)
                sim_result = causal_sim.simulate(top_feature, auto_delta, "absolute")
                simulation_results.append(sim_result)

        # ── Module 3: Recommendations ──────────────────────────────
        print("\n💡 Module 3: Generating recommendations...")
        action_bridge = ActionBridge(self.llm_client, self.model or "")
        recommendations = action_bridge.recommend(
            drift_result,
            simulation_results,
            schema_context,
            max_recommendations,
        )
        print(f"   {len(recommendations)} recommendations generated")
        print("\n✅ SENTINEL pipeline complete.\n")

        return SentinelReport(
            drift_result=drift_result,
            graph_edges=graph_edges,
            simulation_results=simulation_results,
            recommendations=recommendations,
            schema_context=schema_context,
        )


# ── CLI entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SENTINEL Pipeline")
    parser.add_argument("--reference", required=True, help="Path to reference CSV")
    parser.add_argument("--current", required=True, help="Path to current CSV")
    parser.add_argument("--schema", default=None, help="Path to schema JSON file")
    parser.add_argument("--provider", default="anthropic", help="LLM provider (anthropic/openai)")
    parser.add_argument("--output", default=None, help="Save report JSON to this path")
    parser.add_argument("--stats-only", action="store_true", help="Skip LLM, stats only")
    args = parser.parse_args()

    ref_df = pd.read_csv(args.reference)
    cur_df = pd.read_csv(args.current)

    schema = {}
    if args.schema:
        with open(args.schema) as f:
            schema = json.load(f)

    pipeline = SentinelPipeline(
        provider=args.provider,
        stats_only=args.stats_only,
    )
    report = pipeline.run(ref_df, cur_df, schema_context=schema)

    print(report.summary())

    if args.output:
        with open(args.output, "w") as f:
            f.write(report.to_json())
        print(f"\nReport saved to: {args.output}")
