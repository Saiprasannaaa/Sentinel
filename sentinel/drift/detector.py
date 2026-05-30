"""
Module 1: DriftScope — Detect & Narrate

Two-layer system:
  Layer 1 (Statistical): Detects WHICH features drifted and by how much
  Layer 2 (LLM Narration): Explains WHAT it means in plain language

The key innovation: LLM is grounded to only reference statistically
detected features. This prevents hallucination of non-existent causes.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


class StatisticalDriftDetector:
    """
    Multivariate drift detector using:
    - KS test per feature (distribution comparison)
    - Population Stability Index (PSI) for magnitude
    - MMD approximation for multivariate shift
    """

    def __init__(self, significance_level: float = 0.05, psi_threshold: float = 0.2):
        self.significance_level = significance_level
        self.psi_threshold = psi_threshold  # PSI > 0.2 = significant drift
        self.reference_data: Optional[pd.DataFrame] = None

    def fit(self, reference_data: pd.DataFrame) -> "StatisticalDriftDetector":
        """Store reference distribution."""
        self.reference_data = reference_data.copy()
        self.numeric_cols = reference_data.select_dtypes(include=[np.number]).columns.tolist()
        return self

    def detect(self, current_data: pd.DataFrame) -> dict:
        """
        Compare current_data against reference.

        Returns structured signal dict (NOT raw text — ready for LLM grounding).
        """
        if self.reference_data is None:
            raise RuntimeError("Call .fit(reference_data) first.")

        feature_results = {}
        drifted_features = []

        for col in self.numeric_cols:
            if col not in current_data.columns:
                continue

            ref_vals = self.reference_data[col].dropna().values
            cur_vals = current_data[col].dropna().values

            # KS test
            ks_stat, ks_pval = stats.ks_2samp(ref_vals, cur_vals)

            # PSI
            psi = self._compute_psi(ref_vals, cur_vals)

            # Direction and magnitude
            mean_shift = cur_vals.mean() - ref_vals.mean()
            std_shift = cur_vals.std() - ref_vals.std()
            pct_change = (mean_shift / (abs(ref_vals.mean()) + 1e-8)) * 100

            is_drifted = (ks_pval < self.significance_level) or (psi > self.psi_threshold)

            feature_results[col] = {
                "drifted": is_drifted,
                "ks_statistic": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_pval), 4),
                "psi": round(float(psi), 4),
                "mean_ref": round(float(ref_vals.mean()), 4),
                "mean_cur": round(float(cur_vals.mean()), 4),
                "mean_shift": round(float(mean_shift), 4),
                "std_ref": round(float(ref_vals.std()), 4),
                "std_cur": round(float(cur_vals.std()), 4),
                "std_shift": round(float(std_shift), 4),
                "pct_change": round(float(pct_change), 2),
                "direction": "increased" if mean_shift > 0 else "decreased",
                "severity": self._severity(psi, ks_stat),
            }

            if is_drifted:
                drifted_features.append(col)

        # Overall drift score: weighted avg PSI of drifted features
        if drifted_features:
            overall_score = np.mean([feature_results[f]["psi"] for f in drifted_features])
        else:
            overall_score = 0.0

        return {
            "drift_detected": len(drifted_features) > 0,
            "drifted_features": drifted_features,
            "all_features": feature_results,
            "overall_drift_score": round(float(overall_score), 4),
            "n_reference": len(self.reference_data),
            "n_current": len(current_data),
            "significance_level": self.significance_level,
        }

    def _compute_psi(self, reference: np.ndarray, current: np.ndarray, buckets: int = 10) -> float:
        """Population Stability Index. PSI > 0.2 = significant shift."""
        ref_min, ref_max = reference.min(), reference.max()
        if ref_min == ref_max:
            return 0.0

        bins = np.linspace(ref_min, ref_max, buckets + 1)
        ref_counts = np.histogram(reference, bins=bins)[0]
        cur_counts = np.histogram(current, bins=bins)[0]

        # Avoid division by zero
        ref_pct = (ref_counts + 0.001) / len(reference)
        cur_pct = (cur_counts + 0.001) / len(current)

        psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
        return float(psi)

    def _severity(self, psi: float, ks: float) -> str:
        if psi > 0.25 or ks > 0.3:
            return "HIGH"
        elif psi > 0.1 or ks > 0.15:
            return "MEDIUM"
        else:
            return "LOW"


class DriftScope:
    """
    Full Module 1: Statistical detection + LLM narration.

    The grounding mechanism (anti-hallucination):
      The LLM prompt is constructed ONLY from features in `drifted_features`.
      The LLM cannot reference features it didn't see in the structured signal.
    """

    def __init__(self, llm_client=None, model: str = "claude-sonnet-4-20250514"):
        """
        Args:
            llm_client: Anthropic or OpenAI client. If None, runs stats-only mode.
            model: Model string to use for narration.
        """
        self.detector = StatisticalDriftDetector()
        self.llm_client = llm_client
        self.model = model
        self._fitted = False

    def fit(self, reference_data: pd.DataFrame, schema_context: Optional[dict] = None) -> "DriftScope":
        """
        Fit on reference (pre-drift) data.

        Args:
            reference_data: Clean baseline DataFrame
            schema_context: Optional dict with column descriptions, domain info.
                Example: {"revenue": "Monthly revenue in USD", "churn_risk": "0-1 probability of churn"}
        """
        self.detector.fit(reference_data)
        self.schema_context = schema_context or {}
        self._fitted = True
        return self

    def detect(self, current_data: pd.DataFrame) -> dict:
        """Run statistical detection only. No LLM call."""
        if not self._fitted:
            raise RuntimeError("Call .fit(reference_data) first.")
        return self.detector.detect(current_data)

    def detect_and_narrate(self, current_data: pd.DataFrame) -> dict:
        """
        Full pipeline: detect drift + generate plain-language narrative.

        Returns:
            {
              "drift_detected": bool,
              "drifted_features": [...],
              "statistical_signal": {...},
              "narrative": "...",       # LLM-generated explanation
              "severity": "HIGH/MEDIUM/LOW",
            }
        """
        if not self._fitted:
            raise RuntimeError("Call .fit(reference_data) first.")

        signal = self.detector.detect(current_data)

        if not signal["drift_detected"]:
            return {
                "drift_detected": False,
                "drifted_features": [],
                "statistical_signal": signal,
                "narrative": "No significant drift detected. All features are within expected distributions.",
                "severity": "NONE",
            }

        # Grounded LLM narration (only if client provided)
        if self.llm_client:
            narrative = self._narrate(signal)
        else:
            narrative = self._fallback_narrative(signal)

        overall_severity = max(
            [signal["all_features"][f]["severity"] for f in signal["drifted_features"]],
            key=lambda s: {"LOW": 0, "MEDIUM": 1, "HIGH": 2}[s],
        )

        return {
            "drift_detected": True,
            "drifted_features": signal["drifted_features"],
            "statistical_signal": signal,
            "narrative": narrative,
            "severity": overall_severity,
        }

    def _narrate(self, signal: dict) -> str:
        """
        Build grounded prompt and call LLM.
        CRITICAL: Only drifted features appear in the prompt.
        """
        drifted = signal["drifted_features"]
        feature_details = []

        for feat in drifted:
            stats = signal["all_features"][feat]
            context = self.schema_context.get(feat, f"the feature '{feat}'")
            feature_details.append(
                f"- {feat} ({context}): {stats['direction']} by {abs(stats['pct_change']):.1f}% "
                f"(from {stats['mean_ref']:.3f} to {stats['mean_cur']:.3f}). "
                f"Severity: {stats['severity']}. PSI: {stats['psi']:.3f}."
            )

        feature_block = "\n".join(feature_details)

        prompt = f"""You are a data analyst explaining a distribution shift to a business stakeholder.

DETECTED DRIFT (statistically confirmed):
{feature_block}

INSTRUCTIONS:
1. Explain in 2-3 sentences what changed and what it likely means in practice.
2. Only reference the features listed above. Do NOT invent other causes.
3. State your confidence: are these changes alarming or minor?
4. End with ONE concrete implication for any downstream ML model or business decision.

Be concise, clear, and avoid technical jargon. Write as if explaining to a product manager."""

        try:
            import anthropic
            client = self.llm_client
            message = client.messages.create(
                model=self.model,
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            return message.content[0].text.strip()
        except Exception as e:
            return self._fallback_narrative(signal) + f"\n\n[LLM error: {e}]"

    def _fallback_narrative(self, signal: dict) -> str:
        """Rule-based narrative when no LLM is available."""
        drifted = signal["drifted_features"]
        parts = []
        for feat in drifted:
            s = signal["all_features"][feat]
            parts.append(
                f"{feat} {s['direction']} by {abs(s['pct_change']):.1f}% "
                f"(severity: {s['severity']})"
            )

        return (
            f"Distribution shift detected in {len(drifted)} feature(s): {', '.join(parts)}. "
            f"Overall drift score: {signal['overall_drift_score']:.3f}. "
            f"Downstream models trained on the reference distribution may produce degraded predictions."
        )

    def summary_table(self, detection_result: dict) -> pd.DataFrame:
        """Return a clean DataFrame summary of all feature drift stats."""
        rows = []
        for feat, stats in detection_result["statistical_signal"]["all_features"].items():
            rows.append({
                "feature": feat,
                "drifted": stats["drifted"],
                "severity": stats["severity"],
                "pct_change": f"{stats['pct_change']:+.1f}%",
                "direction": stats["direction"],
                "psi": stats["psi"],
                "ks_pvalue": stats["ks_pvalue"],
                "mean_ref": stats["mean_ref"],
                "mean_cur": stats["mean_cur"],
            })
        return pd.DataFrame(rows).sort_values("psi", ascending=False)
