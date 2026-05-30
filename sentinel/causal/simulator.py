"""
Module 2: CausalSim — Counterfactual Simulation Engine

Given:
  - An inferred causal graph
  - A user query: "What if feature X changes by delta?"

Produces:
  - Estimated downstream effects on all descendant features
  - Uncertainty-aware narration (confidence levels per edge)
  - Plain-language explanation of simulation results
"""

import numpy as np
import pandas as pd
from typing import Optional
from sentinel.causal.graph_inference import CausalGraphInference, CausalEdgeCandidate


class SimulationResult:
    def __init__(self):
        self.intervention_feature: str = ""
        self.intervention_delta: float = 0.0
        self.intervention_type: str = ""  # absolute | percentage
        self.effects: dict = {}     # {feature: {estimated_delta, confidence, path}}
        self.narrative: str = ""
        self.warning: str = ""

    def to_dict(self):
        return {
            "intervention": {
                "feature": self.intervention_feature,
                "delta": self.intervention_delta,
                "type": self.intervention_type,
            },
            "effects": self.effects,
            "narrative": self.narrative,
            "warning": self.warning,
        }


class CausalSim:
    """
    Counterfactual simulator using the inferred causal graph.

    The uncertainty model:
      - High-confidence edges: effect propagated at full strength
      - Medium-confidence edges: effect propagated at 70% strength
      - Low-confidence edges: effect propagated at 40% strength
      - Confidence tag is propagated: a chain through a "low" edge = "low" overall
    """

    CONFIDENCE_MULTIPLIER = {"high": 1.0, "medium": 0.7, "low": 0.4}

    def __init__(self, llm_client=None, model: str = "claude-sonnet-4-20250514"):
        self.llm_client = llm_client
        self.model = model
        self.graph: Optional[CausalGraphInference] = None
        self.reference_stats: dict = {}

    def fit(
        self,
        reference_data: pd.DataFrame,
        graph: Optional[CausalGraphInference] = None,
        schema_context: Optional[dict] = None,
    ) -> "CausalSim":
        """
        Fit the simulator.

        Args:
            reference_data: Baseline data to compute reference statistics
            graph: Pre-built CausalGraphInference, or we'll infer one
            schema_context: Column descriptions for better narration
        """
        numeric = reference_data.select_dtypes(include=[np.number])
        for col in numeric.columns:
            self.reference_stats[col] = {
                "mean": float(numeric[col].mean()),
                "std": float(numeric[col].std()),
                "min": float(numeric[col].min()),
                "max": float(numeric[col].max()),
            }

        if graph is not None:
            self.graph = graph
        else:
            self.graph = CausalGraphInference(self.llm_client, self.model)
            self.graph.infer(reference_data, schema_context)

        self.schema_context = schema_context or {}
        return self

    def simulate(
        self,
        feature: str,
        delta: float,
        intervention_type: str = "absolute",
    ) -> SimulationResult:
        """
        Simulate: "What happens if `feature` changes by `delta`?"

        Args:
            feature: Which feature to intervene on
            delta: How much it changes
            intervention_type: "absolute" (raw units) or "percentage" (% change)

        Returns:
            SimulationResult with downstream effects + narrative
        """
        if self.graph is None:
            raise RuntimeError("Call .fit() first.")

        result = SimulationResult()
        result.intervention_feature = feature
        result.intervention_delta = delta
        result.intervention_type = intervention_type

        # Convert percentage to absolute
        if intervention_type == "percentage" and feature in self.reference_stats:
            ref_mean = self.reference_stats[feature]["mean"]
            abs_delta = ref_mean * (delta / 100.0)
        else:
            abs_delta = delta

        # Check if the feature is in the graph
        if feature not in self.graph.adjacency and feature not in {
            e.cause for e in self.graph.inferred_edges
        }:
            result.warning = (
                f"Feature '{feature}' has no outgoing causal edges in the inferred graph. "
                f"Either it's a terminal node or the graph couldn't identify its causal role. "
                f"Simulation cannot propagate effects."
            )
            if self.llm_client:
                result.narrative = self._narrate_no_path(feature, delta, result.warning)
            return result

        # BFS through the causal graph, propagating the delta
        effects = {}
        queue = [(feature, abs_delta, "high", [feature])]
        visited = set()

        while queue:
            current_node, current_delta, current_confidence, path = queue.pop(0)

            for neighbor_info in self.graph.adjacency.get(current_node, []):
                neighbor = neighbor_info["node"]
                edge_strength = neighbor_info["strength"]

                if neighbor in visited:
                    continue
                visited.add(neighbor)

                # Find edge confidence
                edge_conf = self._get_edge_confidence(current_node, neighbor)
                propagated_delta = current_delta * edge_strength * self.CONFIDENCE_MULTIPLIER[edge_conf]

                # Overall path confidence is the minimum confidence in the chain
                path_confidence = self._min_confidence(current_confidence, edge_conf)

                effects[neighbor] = {
                    "estimated_delta": round(float(propagated_delta), 4),
                    "direction": "increase" if propagated_delta > 0 else "decrease",
                    "confidence": path_confidence,
                    "causal_path": " → ".join(path + [neighbor]),
                    "edge_strength": round(float(edge_strength), 4),
                    "pct_change_from_mean": self._pct_from_mean(neighbor, propagated_delta),
                }

                queue.append((neighbor, propagated_delta, path_confidence, path + [neighbor]))

        result.effects = effects

        if self.llm_client:
            result.narrative = self._narrate_simulation(feature, delta, intervention_type, effects)
        else:
            result.narrative = self._fallback_narrative(feature, delta, intervention_type, effects)

        return result

    def _get_edge_confidence(self, cause: str, effect: str) -> str:
        for edge in self.graph.inferred_edges:
            if edge.cause == cause and edge.effect == effect:
                return edge.confidence
        return "low"

    def _min_confidence(self, c1: str, c2: str) -> str:
        order = {"high": 2, "medium": 1, "low": 0}
        return c1 if order[c1] < order[c2] else c2

    def _pct_from_mean(self, feature: str, delta: float) -> str:
        if feature in self.reference_stats:
            mean = self.reference_stats[feature]["mean"]
            if abs(mean) > 1e-8:
                return f"{(delta / mean) * 100:+.1f}%"
        return "unknown"

    def _narrate_simulation(self, feature, delta, int_type, effects) -> str:
        """LLM narration of simulation results."""
        effect_lines = []
        for feat, info in effects.items():
            ctx = self.schema_context.get(feat, feat)
            effect_lines.append(
                f"  - {feat} ({ctx}): estimated {info['direction']} of "
                f"{abs(info['estimated_delta']):.3f} ({info['pct_change_from_mean']} vs baseline). "
                f"Confidence: {info['confidence']}. Path: {info['causal_path']}."
            )

        effects_block = "\n".join(effect_lines) if effect_lines else "  No downstream effects identified."
        ref_ctx = self.schema_context.get(feature, feature)

        prompt = f"""You are explaining a causal simulation result to a business analyst.

INTERVENTION:
  Feature: {feature} ({ref_ctx})
  Change: {delta:+.2f} ({int_type})

ESTIMATED DOWNSTREAM EFFECTS (from causal graph simulation):
{effects_block}

Write 3-4 sentences explaining:
1. What the intervention means in practice
2. What the most significant downstream effects are
3. Where confidence is high vs. uncertain
4. One concrete business implication

Be direct and avoid jargon. Do NOT overstate certainty for low-confidence effects."""

        try:
            import anthropic
            message = self.llm_client.messages.create(
                model=self.model,
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            return message.content[0].text.strip()
        except Exception as e:
            return self._fallback_narrative(feature, delta, int_type, effects) + f"\n[LLM error: {e}]"

    def _fallback_narrative(self, feature, delta, int_type, effects) -> str:
        high_conf = [(f, info) for f, info in effects.items() if info["confidence"] == "high"]
        low_conf = [(f, info) for f, info in effects.items() if info["confidence"] == "low"]

        lines = [
            f"Simulating a {delta:+.2f} ({int_type}) change to '{feature}'."
        ]
        if high_conf:
            parts = [f"{f} ({info['pct_change_from_mean']})" for f, info in high_conf]
            lines.append(f"High-confidence effects: {', '.join(parts)}.")
        if low_conf:
            parts = [f for f, _ in low_conf]
            lines.append(f"Low-confidence effects (uncertain): {', '.join(parts)}.")
        if not effects:
            lines.append("No downstream effects could be identified from the causal graph.")
        return " ".join(lines)

    def _narrate_no_path(self, feature, delta, warning) -> str:
        if self.llm_client:
            try:
                import anthropic
                message = self.llm_client.messages.create(
                    model=self.model,
                    max_tokens=200,
                    messages=[{"role": "user", "content": (
                        f"A user asked to simulate what happens if '{feature}' changes by {delta}. "
                        f"However, the causal graph has no outgoing edges from this feature. "
                        f"Explain in 2 sentences why we can't simulate this and what the user should do."
                    )}],
                )
                return message.content[0].text.strip()
            except Exception:
                pass
        return warning

    def summary_table(self, result: SimulationResult) -> pd.DataFrame:
        """Clean DataFrame of simulation results."""
        rows = []
        for feat, info in result.effects.items():
            rows.append({
                "feature": feat,
                "estimated_delta": info["estimated_delta"],
                "direction": info["direction"],
                "pct_change": info["pct_change_from_mean"],
                "confidence": info["confidence"],
                "causal_path": info["causal_path"],
            })
        return pd.DataFrame(rows).sort_values("confidence", ascending=True)
