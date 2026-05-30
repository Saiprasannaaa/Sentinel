"""
Module 3: ActionBridge — Decision Recommender

Takes outputs from DriftScope (what changed) and CausalSim (what happens if...)
and produces ranked, actionable recommendations with confidence levels.

This closes the "actionability gap": the difference between
knowing something is wrong and knowing what to DO about it.
"""

import pandas as pd
import numpy as np
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class Recommendation:
    rank: int
    action: str                    # What to do
    expected_outcome: str          # What will happen if you do it
    confidence: str                # high / medium / low
    reasoning: str                 # Why this recommendation
    affected_features: list[str]   # Which features this targets
    urgency: str                   # immediate / soon / monitor
    effort: str                    # low / medium / high

    def to_dict(self):
        return {
            "rank": self.rank,
            "action": self.action,
            "expected_outcome": self.expected_outcome,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "affected_features": self.affected_features,
            "urgency": self.urgency,
            "effort": self.effort,
        }


class ActionBridge:
    """
    Synthesizes drift signals and simulation results into ranked recommendations.

    Ranking criteria:
      1. Severity of drift (HIGH > MEDIUM > LOW)
      2. Confidence of causal path (high confidence = ranked higher)
      3. Effort required (lower effort = ranked higher at equal impact)
    """

    def __init__(self, llm_client=None, model: str = "claude-sonnet-4-20250514"):
        self.llm_client = llm_client
        self.model = model

    def recommend(
        self,
        drift_result: dict,
        simulation_results: Optional[list] = None,
        schema_context: Optional[dict] = None,
        max_recommendations: int = 5,
    ) -> list[Recommendation]:
        """
        Generate ranked recommendations.

        Args:
            drift_result: Output from DriftScope.detect_and_narrate()
            simulation_results: List of SimulationResult from CausalSim.simulate()
            schema_context: Column descriptions
            max_recommendations: How many recommendations to return

        Returns:
            Ranked list of Recommendation objects
        """
        schema_context = schema_context or {}

        if not drift_result.get("drift_detected"):
            return [Recommendation(
                rank=1,
                action="Continue monitoring — no action required",
                expected_outcome="All features remain within expected distribution",
                confidence="high",
                reasoning="No statistically significant drift was detected",
                affected_features=[],
                urgency="monitor",
                effort="low",
            )]

        if self.llm_client:
            recommendations = self._llm_recommendations(
                drift_result, simulation_results, schema_context, max_recommendations
            )
        else:
            recommendations = self._rule_based_recommendations(
                drift_result, simulation_results, schema_context, max_recommendations
            )

        return recommendations

    def _llm_recommendations(
        self, drift_result, simulation_results, schema_context, max_n
    ) -> list[Recommendation]:
        """LLM-generated recommendations grounded in drift + simulation signals."""

        # Build drift context block
        drift_block = []
        for feat in drift_result["drifted_features"]:
            stats = drift_result["statistical_signal"]["all_features"][feat]
            ctx = schema_context.get(feat, feat)
            drift_block.append(
                f"  - {feat} ({ctx}): {stats['direction']} {abs(stats['pct_change']):.1f}%, "
                f"severity={stats['severity']}"
            )

        drift_text = "\n".join(drift_block)

        # Build simulation context block
        sim_text = ""
        if simulation_results:
            sim_lines = []
            for sim in simulation_results:
                sim_lines.append(f"  Intervention on '{sim.intervention_feature}': {sim.narrative[:200]}...")
            sim_text = "\nSIMULATION RESULTS:\n" + "\n".join(sim_lines)

        prompt = f"""You are a senior data scientist advising a team on production ML model health.

DETECTED DRIFT:
{drift_text}

NARRATIVE:
{drift_result['narrative']}
{sim_text}

Generate {max_n} ranked, concrete recommendations.

Return ONLY a JSON array (no other text):
[
  {{
    "action": "Specific action to take",
    "expected_outcome": "What will happen if this action is taken",
    "confidence": "high|medium|low",
    "reasoning": "Why this recommendation",
    "affected_features": ["feature1", "feature2"],
    "urgency": "immediate|soon|monitor",
    "effort": "low|medium|high"
  }},
  ...
]

Rules:
- Actions must be specific and executable (not vague like "investigate")
- Rank by: urgency first, then confidence, then effort (prefer low effort)
- Only reference features that appeared in the drift data above
- Be realistic — don't recommend things that require months of work as "immediate" """

        try:
            import anthropic
            import json, re
            message = self.llm_client.messages.create(
                model=self.model,
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = message.content[0].text.strip()
            json_match = re.search(r'\[.*\]', raw, re.DOTALL)
            if json_match:
                recs_data = json.loads(json_match.group())
            else:
                recs_data = json.loads(raw)

            recommendations = []
            for i, rec in enumerate(recs_data[:max_n]):
                recommendations.append(Recommendation(
                    rank=i + 1,
                    action=rec.get("action", ""),
                    expected_outcome=rec.get("expected_outcome", ""),
                    confidence=rec.get("confidence", "medium"),
                    reasoning=rec.get("reasoning", ""),
                    affected_features=rec.get("affected_features", []),
                    urgency=rec.get("urgency", "soon"),
                    effort=rec.get("effort", "medium"),
                ))
            return recommendations

        except Exception as e:
            print(f"[ActionBridge] LLM failed: {e}. Falling back to rule-based.")
            return self._rule_based_recommendations(
                drift_result, None, schema_context, max_n
            )

    def _rule_based_recommendations(
        self, drift_result, simulation_results, schema_context, max_n
    ) -> list[Recommendation]:
        """Rule-based fallback when no LLM available."""
        recommendations = []
        drifted = drift_result["drifted_features"]
        signal = drift_result["statistical_signal"]

        # High-severity features first
        high_severity = [
            f for f in drifted
            if signal["all_features"][f]["severity"] == "HIGH"
        ]
        medium_severity = [
            f for f in drifted
            if signal["all_features"][f]["severity"] == "MEDIUM"
        ]

        rank = 1

        if high_severity:
            recommendations.append(Recommendation(
                rank=rank,
                action=f"Retrain or recalibrate any models using {', '.join(high_severity)} as input features",
                expected_outcome="Model predictions should return to baseline accuracy",
                confidence="high",
                reasoning=f"HIGH severity drift detected in {high_severity}. "
                          "Models trained on old distribution will produce unreliable predictions.",
                affected_features=high_severity,
                urgency="immediate",
                effort="medium",
            ))
            rank += 1

            recommendations.append(Recommendation(
                rank=rank,
                action=f"Alert stakeholders that {', '.join(high_severity)} has shifted significantly",
                expected_outcome="Stakeholders can adjust decisions based on current data reality",
                confidence="high",
                reasoning="HIGH severity drift may affect business metrics that stakeholders rely on",
                affected_features=high_severity,
                urgency="immediate",
                effort="low",
            ))
            rank += 1

        if medium_severity:
            recommendations.append(Recommendation(
                rank=rank,
                action=f"Schedule data quality review for {', '.join(medium_severity)}",
                expected_outcome="Root cause of drift identified; prevent further degradation",
                confidence="medium",
                reasoning="MEDIUM severity drift often signals upstream data pipeline changes",
                affected_features=medium_severity,
                urgency="soon",
                effort="low",
            ))
            rank += 1

        # Always add a monitoring recommendation
        recommendations.append(Recommendation(
            rank=rank,
            action="Set up automated drift monitoring alerts with tighter thresholds",
            expected_outcome="Future drift events caught earlier, reducing reaction time",
            confidence="high",
            reasoning="This drift was silent — an automated alert system prevents future surprises",
            affected_features=drifted,
            urgency="soon",
            effort="low",
        ))
        rank += 1

        recommendations.append(Recommendation(
            rank=rank,
            action="Capture current distribution as new reference baseline after investigation",
            expected_outcome="Drift detection system recalibrated to new normal",
            confidence="medium",
            reasoning="If drift is permanent (not a data error), updating the baseline prevents false alarms",
            affected_features=drifted,
            urgency="monitor",
            effort="low",
        ))

        return recommendations[:max_n]

    def to_dataframe(self, recommendations: list[Recommendation]) -> pd.DataFrame:
        """Return recommendations as a clean DataFrame."""
        return pd.DataFrame([r.to_dict() for r in recommendations])

    def to_report(self, recommendations: list[Recommendation]) -> str:
        """Return formatted text report of recommendations."""
        lines = ["=" * 60, "SENTINEL — ACTION RECOMMENDATIONS", "=" * 60, ""]
        for rec in recommendations:
            urgency_icon = {"immediate": "🔴", "soon": "🟡", "monitor": "🟢"}.get(rec.urgency, "⚪")
            conf_icon = {"high": "✅", "medium": "⚠️", "low": "❓"}.get(rec.confidence, "")
            lines += [
                f"#{rec.rank} {urgency_icon} [{rec.urgency.upper()}] {conf_icon} {rec.confidence.upper()} CONFIDENCE",
                f"ACTION:   {rec.action}",
                f"OUTCOME:  {rec.expected_outcome}",
                f"WHY:      {rec.reasoning}",
                f"EFFORT:   {rec.effort}",
                f"FEATURES: {', '.join(rec.affected_features) if rec.affected_features else 'N/A'}",
                "",
            ]
        return "\n".join(lines)
